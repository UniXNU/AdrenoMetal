// SPDX-License-Identifier: MIT
// Deterministic host unit tests for m2v-surface-use-cmdbuf=1 (in-flight command-buffer IOSurface
// use-count tracking in NativeBridgeMetalFrontend.mm) + legacy =0 parity + cpu-prof completion smoke.
//
// Build as an executable named `WindowServer` so NativeRenderServer.h enables gCountsSurfaceUse
// without modifying NativeBridgeMetalFrontend.mm, and link against the mock nmb_* runtime below.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurfaceRef.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>
#include <unistd.h>
#include "../NativeBridgeMetalFrontend.h"
#include "NativeMetalObjects.h"

struct NmbDevice { int dummy; };
struct NmbBuffer {
    void *ptr = nullptr;
    uint64_t len = 0;
    void (*release)(void *, void *, uint64_t) = nullptr;
    void *ctx = nullptr;
};
struct NmbTexture {
    NmbTextureDescriptor desc = {};
    uint64_t size = 4096;
};
struct NmbQueue { int dummy; };
struct NmbEncoder {
    NmbCommandBuffer *cb = nullptr;
};
struct NmbCommandBuffer {
    uint64_t status = MTLCommandBufferStatusNotEnqueued;
    void (*on_sched)(void *) = nullptr;
    void *on_sched_ctx = nullptr;
    void (*on_comp)(void *) = nullptr;
    void *on_comp_ctx = nullptr;
    uint64_t error_code = 0;
};

static std::mutex gMockLock;
static std::deque<NmbCommandBuffer *> gPendingCommits;
static std::atomic<bool> gFailNextCommit{false};
static std::atomic<uint64_t> gCpuProfQueried{0};
static std::atomic<uint64_t> gSeedUpdateCount{0};
static std::atomic<uint32_t> gLastSeedSeen{0};
static std::atomic<uint64_t> gSetBytesChecks{0};
static std::atomic<uint64_t> gSetBytesBad{0};
static std::atomic<uint32_t> gLastTagByTid[2]{{0}, {0}};
static const char *gLastErr = "mock error";

static bool completePendingAt(size_t idx) {
    NmbCommandBuffer *cb = nullptr;
    {
        std::lock_guard<std::mutex> lock(gMockLock);
        if (idx >= gPendingCommits.size()) return false;
        cb = gPendingCommits[idx];
        gPendingCommits.erase(gPendingCommits.begin() + (ptrdiff_t)idx);
    }
    cb->status = MTLCommandBufferStatusCompleted;
    if (cb->on_comp) cb->on_comp(cb->on_comp_ctx);
    return true;
}

extern "C" {
const char *nmb_last_error(void) { return gLastErr; }
const char *nmb_runtime_build(void) { return "mock-surface-use-host"; }
NmbDevice *nmb_device_open(const char *, const char *) { return new NmbDevice{1}; }
void nmb_device_release(NmbDevice *d) { delete d; }
size_t nmb_device_name(const NmbDevice *, char *out, size_t size) {
    const char *n = "MockAdreno740";
    if (out && size) strlcpy(out, n, size);
    return strlen(n);
}
uint64_t nmb_device_max_buffer_length(const NmbDevice *) { return 1ull << 30; }
bool nmb_device_work_stats(const NmbDevice *, uint64_t out[10]) { memset(out, 0, 10 * sizeof(uint64_t)); return true; }
bool nmb_device_shader_cache_detail(const NmbDevice *, uint64_t out[24]) { memset(out, 0, 24 * sizeof(uint64_t)); return true; }
bool nmb_device_texture_counts(const NmbDevice *, uint64_t out[8]) { memset(out, 0, 8 * sizeof(uint64_t)); return true; }
bool nmb_device_flow_counts(const NmbDevice *, uint64_t out[8]) { memset(out, 0, 8 * sizeof(uint64_t)); return true; }
bool nmb_device_runtime_metrics(const NmbDevice *, uint64_t *) { return false; }
bool nmb_device_runtime_metrics_v3(const NmbDevice *, uint64_t *, uint32_t, uint32_t *w) { if (w) *w = 0; return false; }
bool nmb_device_phase1_report(const NmbDevice *, uint64_t *, uint32_t, uint32_t *w) { if (w) *w = 0; return false; }
bool nmb_device_phase1_pf_report(const NmbDevice *, uint64_t *, uint32_t, uint32_t *w) { if (w) *w = 0; return false; }
bool nmb_device_phase1_pf_exec_report(const NmbDevice *, uint64_t *, uint32_t, uint32_t *w) { if (w) *w = 0; return false; }
bool nmb_device_phase1_im_report(const NmbDevice *, uint64_t *, uint32_t, uint32_t *w) { if (w) *w = 0; return false; }
bool nmb_device_phase1_im_top16(const NmbDevice *, uint64_t *, uint32_t, uint32_t *w) { if (w) *w = 0; return false; }
bool nmb_device_phase1_ic3_detail(const NmbDevice *, uint64_t *, uint32_t, uint32_t *w) { if (w) *w = 0; return false; }
bool nmb_device_set_phase1_turnip_hooks(const NmbDevice *, void (*)(const void *), void (*)(uint64_t)) { return true; }
bool nmb_device_set_turnip_store_dontcare_hook(const NmbDevice *, void (*)(void *, uint32_t, bool, bool)) { return true; }
bool nmb_device_set_turnip_surface_gen_hook(const NmbDevice *, uint64_t (*)(uint64_t)) { return true; }
bool nmb_buffer_set_surface_seed_source(NmbBuffer *, NmbSurfaceSeedFn, const void *) { return true; }
bool nmb_device_phase1_m47_stats(const NmbDevice *, uint64_t *out, uint32_t cap, uint32_t *w) {
    if (out && cap >= 6) memset(out, 0, 6 * sizeof(uint64_t));
    if (w) *w = (out && cap >= 6) ? 6 : 0;
    return out && cap >= 6;
}
bool nmb_device_set_darwin_submit_manifest(const NmbDevice *, bool) { return true; }
uint64_t nmb_device_purge(const NmbDevice *, uint32_t, uint64_t) { return 0; }
uint64_t nmb_device_purge_pending(const NmbDevice *) { return 0; }
bool nmb_device_purge_counts(const NmbDevice *, uint64_t out[16]) { memset(out, 0, 16 * sizeof(uint64_t)); return true; }
bool nmb_device_trim_kept_memory(const NmbDevice *) { return true; }
void nmb_gpu_diagnostic_hook(void (*)(uint32_t, uint64_t, uint64_t, uint64_t)) {}
void nmb_command_buffer_set_obs5_context(const NmbCommandBuffer *, uint32_t, uint32_t) {}
size_t nmb_allocation_sites(uint64_t *, size_t) { return 0; }
uint64_t nmb_purge_age_ms(void) { return 5000; }
bool nmb_device_shader_cache_stats(const NmbDevice *, struct NmbShaderCacheStats *out) { if (out) memset(out, 0, sizeof(*out)); return true; }
bool nmb_command_buffer_enqueue(NmbCommandBuffer *) { return true; }
bool nmb_command_buffer_wait_scheduled(NmbCommandBuffer *) { return true; }
int nmb_command_buffer_wait(NmbCommandBuffer *, uint64_t) { return 0; }
bool nmb_command_buffer_native_presentation(const NmbCommandBuffer *) { return true; }

NmbBuffer *nmb_buffer_new(NmbDevice *, uint64_t length, uint64_t, const void *) {
    auto *b = new NmbBuffer();
    b->ptr = calloc(1, (size_t)(length ? length : 16));
    b->len = length;
    return b;
}
NmbBuffer *nmb_buffer_new_no_copy(NmbDevice *, void *ptr, uint64_t length, uint64_t) {
    auto *b = new NmbBuffer();
    b->ptr = ptr;
    b->len = length;
    return b;
}
NmbBuffer *nmb_buffer_new_no_copy_releasing(NmbDevice *, void *ptr, uint64_t length, uint64_t,
                                            void (*release)(void *, void *, uint64_t), void *ctx) {
    auto *b = new NmbBuffer();
    b->ptr = ptr;
    b->len = length;
    b->release = release;
    b->ctx = ctx;
    return b;
}
void nmb_buffer_release(NmbBuffer *b) {
    if (!b) return;
    if (b->release) b->release(b->ctx, b->ptr, b->len);
    delete b;
}
void *nmb_buffer_contents(const NmbBuffer *b) { return b ? b->ptr : nullptr; }
uint64_t nmb_buffer_length(const NmbBuffer *b) { return b ? b->len : 0; }
uint64_t nmb_buffer_allocated_size(const NmbBuffer *b) { return b ? b->len : 0; }

NmbTexture *nmb_texture_new(NmbDevice *, const struct NmbTextureDescriptor *d) {
    auto *t = new NmbTexture();
    if (d) t->desc = *d;
    return t;
}
NmbTexture *nmb_texture_new_on_buffer(NmbBuffer *, const struct NmbTextureDescriptor *d, uint64_t, uint64_t, bool) {
    auto *t = new NmbTexture();
    if (d) t->desc = *d;
    return t;
}
NmbTexture *nmb_texture_new_view(NmbTexture *base, uint64_t format, uint64_t kind, const uint64_t levels[2],
                                 const uint64_t slices[2], bool) {
    auto *t = new NmbTexture();
    if (base) t->desc = base->desc;
    t->desc.format = format;
    if (kind) t->desc.type = kind;
    (void)levels; (void)slices;
    return t;
}
void nmb_texture_release(NmbTexture *t) { delete t; }
void nmb_texture_set_surface_seed(const NmbTexture *, uint32_t seed) {
    gSeedUpdateCount.fetch_add(1, std::memory_order_relaxed);
    gLastSeedSeen.store(seed, std::memory_order_relaxed);
}
void nmb_texture_describe(const NmbTexture *t, struct NmbTextureDescriptor *out) {
    if (t && out) *out = t->desc;
}
uint64_t nmb_texture_allocated_size(const NmbTexture *t) { return t ? t->size : 0; }

NmbQueue *nmb_queue_new(NmbDevice *) { return new NmbQueue{1}; }
NmbQueue *nmb_queue_new_with_max_command_buffer_count(NmbDevice *, size_t) { return new NmbQueue{1}; }
void nmb_queue_release(NmbQueue *q) { delete q; }

NmbCommandBuffer *nmb_command_buffer_new(NmbQueue *) { return new NmbCommandBuffer(); }
void nmb_command_buffer_release(NmbCommandBuffer *cb) { delete cb; }
bool nmb_command_buffer_keep(const NmbCommandBuffer *, const void *, uint32_t) { return true; }
bool nmb_command_buffer_on_scheduled(NmbCommandBuffer *cb, void (*h)(void *), void *ctx) {
    cb->on_sched = h; cb->on_sched_ctx = ctx; return true;
}
bool nmb_command_buffer_on_completed(NmbCommandBuffer *cb, void (*h)(void *), void *ctx) {
    cb->on_comp = h; cb->on_comp_ctx = ctx; return true;
}
bool nmb_command_buffer_commit(NmbCommandBuffer *cb) {
    if (gFailNextCommit.exchange(false)) {
        gLastErr = "mock commit failure";
        cb->status = MTLCommandBufferStatusError;
        cb->error_code = 1;
        return false;
    }
    cb->status = MTLCommandBufferStatusScheduled;
    if (cb->on_sched) cb->on_sched(cb->on_sched_ctx);
    std::lock_guard<std::mutex> lock(gMockLock);
    gPendingCommits.push_back(cb);
    return true;
}
uint64_t nmb_command_buffer_status(const NmbCommandBuffer *cb) { return cb ? cb->status : MTLCommandBufferStatusError; }
size_t nmb_command_buffer_error(const NmbCommandBuffer *, char *out, size_t size) {
    if (out && size) strlcpy(out, gLastErr, size);
    return strlen(gLastErr);
}
uint64_t nmb_command_buffer_metal_error_code(const NmbCommandBuffer *cb) { return cb ? cb->error_code : 0; }
double nmb_command_buffer_gpu_time(const NmbCommandBuffer *, bool) { return 0.0; }
uint64_t nmb_command_buffer_diagnostic_id(const NmbCommandBuffer *) { return 1; }
bool nmb_command_buffer_cpu_prof(const NmbCommandBuffer *, uint64_t *out24) {
    gCpuProfQueried.fetch_add(1);
    memset(out24, 0, 24 * sizeof(uint64_t));
    out24[0] = 2; out24[1] = 2; out24[2] = 4; out24[23] = 1;
    return true;
}

NmbEncoder *nmb_blit_encoder_new(NmbCommandBuffer *cb) { return new NmbEncoder{cb}; }
NmbEncoder *nmb_render_encoder_new(NmbCommandBuffer *cb, const struct NmbRenderPassDescriptor *) { return new NmbEncoder{cb}; }
bool nmb_encoder_end(NmbEncoder *e) { delete e; return true; }
void nmb_encoder_discard(NmbEncoder *e) { delete e; }
bool nmb_encoder_set_texture(NmbEncoder *, uint32_t, NmbTexture *, uint32_t) { return true; }
bool nmb_blit_copy_texture(NmbEncoder *, NmbTexture *, uint64_t, uint64_t, const uint64_t[3],
                           const uint64_t[3], NmbTexture *, uint64_t, uint64_t, const uint64_t[3]) { return true; }

// Auto-generated fallback stubs for unused nmb_* symbols so host test links without a Vulkan driver.
const void *nmb_fixture_air(size_t *length) { return nullptr; }
const void *nmb_scanout_convert_air(size_t *length) { return nullptr; }
const void *nmb_function_constant_air(size_t *length) { return nullptr; }
bool nmb_system_cache_open(const char *root, const uint32_t *owners, size_t count) { return true; }
void nmb_cache_readable_by_all(bool on) {}
bool nmb_system_cache_counts(uint64_t out[4]) { return true; }
uint8_t *nmb_system_cache_read(const char *relative, uint64_t limit, size_t *length) { return nullptr; }
void nmb_system_cache_verdict(bool accepted, uint64_t bytes) {}
bool nmb_device_fast_path_counts(const NmbDevice *, uint64_t out[15]) { return true; }
bool nmb_device_pass_counts(const NmbDevice *, uint64_t out[10]) { return true; }
bool nmb_device_memory_counts(const NmbDevice *, uint64_t out[10]) { return true; }
bool nmb_device_runtime_memory(const NmbDevice *, NmbRuntimeMemory *out) { return true; }
bool nmb_device_memory_kinds(const NmbDevice *, uint64_t out[48]) { return true; }
bool nmb_device_pipeline_counts(const NmbDevice *, uint64_t out[8]) { return true; }
size_t nmb_stage_ring_read(uint64_t from, void *out, size_t max, uint64_t *next) { return 0; }
size_t nmb_device_release_kept_memory(const NmbDevice *) { return 0; }
bool nmb_no_copy_remaps(uint64_t out[2]) { return true; }
size_t nmb_last_warning(char *out, size_t size) { return 0; }
bool nmb_device_max_threads_per_threadgroup(const NmbDevice *, uint64_t out[3]) { return true; }
const char *nmb_device_answer_selector(size_t index, uint32_t *kind ) { return nullptr; }
bool nmb_device_answer(const NmbDevice *, const char *selector, uint64_t arg, uint64_t *out) { return true; }
size_t nmb_device_vendor_name(const NmbDevice *, char *out, size_t size) { return 0; }
size_t nmb_device_family_waivers(const NmbDevice *, char *out, size_t size) { return 0; }
uint64_t nmb_device_linear_bytes_per_row(const NmbDevice *, uint64_t format, uint64_t width) { return 0; }
NmbBinaryArchive *nmb_binary_archive_new(NmbDevice *, const char *path ) { return nullptr; }
void nmb_binary_archive_release(NmbBinaryArchive *) {}
bool nmb_binary_archive_serialize(NmbBinaryArchive *, const char *path) { return true; }
uint64_t nmb_buffer_gpu_address(const NmbBuffer *) { return 0; }
bool nmb_buffer_hold(const NmbBuffer *) { return true; }
void nmb_buffer_unhold(const NmbBuffer *) {}
NmbHeap *nmb_heap_new(NmbDevice *, uint64_t type, uint64_t size, uint64_t options) { return nullptr; }
void nmb_heap_release(NmbHeap *) {}
uint64_t nmb_heap_size(const NmbHeap *) { return 0; }
uint64_t nmb_heap_used_size(const NmbHeap *) { return 0; }
uint64_t nmb_heap_allocated_size(const NmbHeap *) { return 0; }
uint64_t nmb_heap_max_available_size(const NmbHeap *, uint64_t alignment) { return 0; }
uint64_t nmb_heap_set_purgeable_state(const NmbHeap *, uint64_t state) { return 0; }
NmbBuffer *nmb_heap_new_buffer(const NmbHeap *, uint64_t length, uint64_t options, uint64_t offset) { return nullptr; }
NmbTexture *nmb_heap_new_texture(const NmbHeap *, const struct NmbTextureDescriptor *, uint64_t offset) { return nullptr; }
bool nmb_device_heap_texture_size_and_align(const NmbDevice *, const struct NmbTextureDescriptor *, uint64_t out[2]) { return true; }
bool nmb_device_heap_buffer_size_and_align(const NmbDevice *, uint64_t length, uint64_t options, uint64_t out[2]) { return true; }
NmbTexture *nmb_texture_new_on_surface(NmbDevice *, NmbBuffer *, const struct NmbTextureDescriptor *, uint64_t offset, uint64_t bytes_per_row, uint32_t pixel_format, uint64_t plane, uint64_t width, uint64_t height, uint64_t chroma_offset, uint64_t chroma_bytes_per_row, uint32_t ycbcr_matrix, NmbSurfaceSeedFn surface_seed, const void *surface_context) { return nullptr; }
bool nmb_ycbcr_surface_counts(const NmbDevice *, uint64_t out[14]) { return true; }
NmbTexture *nmb_texture_new_linear(NmbBuffer *, const struct NmbTextureDescriptor *, uint64_t offset, uint64_t bytes_per_row, uint64_t bytes_per_image) { return nullptr; }
uint64_t nmb_texture_set_purgeable_state(const NmbTexture *, uint64_t state) { return 0; }
uint64_t nmb_buffer_set_purgeable_state(const NmbBuffer *, uint64_t state) { return 0; }
bool nmb_texture_hold(const NmbTexture *) { return true; }
void nmb_texture_unhold(const NmbTexture *) {}
uint64_t nmb_device_current_allocated_size(const NmbDevice *) { return 0; }
bool nmb_texture_make_aliasable(const NmbTexture *) { return true; }
bool nmb_texture_is_aliasable(const NmbTexture *) { return true; }
bool nmb_buffer_make_aliasable(const NmbBuffer *) { return true; }
bool nmb_buffer_is_aliasable(const NmbBuffer *) { return true; }
NmbTexture *nmb_texture_new_view_swizzle(NmbTexture *, uint64_t format, uint64_t kind, const uint64_t levels[2], const uint64_t slices[2], uint64_t swizzle) { return nullptr; }
uint32_t nmb_function_constant_count(const NmbFunction *) { return 0; }
size_t nmb_function_constant_name_size(const NmbFunction *, uint32_t at) { return 0; }
bool nmb_function_constant_at(const NmbFunction *, uint32_t at, char *name, size_t capacity, uint64_t *index, uint64_t *data_type, bool *required) { return true; }
int32_t nmb_function_attribute_count(const NmbFunction *) { return 0; }
size_t nmb_function_attribute_at(const NmbFunction *, uint32_t at, char *name, size_t capacity, uint64_t facts[5]) { return 0; }
bool nmb_render_set_viewports(NmbEncoder *, const double *values, size_t count) { return true; }
bool nmb_render_set_scissors(NmbEncoder *, const uint64_t *values, size_t count) { return true; }
bool nmb_texture_replace(NmbTexture *, const uint64_t region[6], uint64_t level, uint64_t slice, const void *bytes, uint64_t bytes_per_row, uint64_t bytes_per_image, uint64_t length) { return true; }
bool nmb_texture_get_bytes(const NmbTexture *, void *bytes, uint64_t bytes_per_row, uint64_t bytes_per_image, uint64_t length, const uint64_t region[6], uint64_t level, uint64_t slice) { return true; }
NmbLibrary *nmb_library_new(NmbDevice *, const void *bytes, size_t length, bool air) { return nullptr; }
void nmb_library_release(NmbLibrary *) {}
uint32_t nmb_library_function_count(const NmbLibrary *) { return 0; }
size_t nmb_library_function_name(const NmbLibrary *, uint32_t index, char *out, size_t size) { return 0; }
NmbFunction *nmb_function_new(NmbLibrary *, const char *name) { return nullptr; }
NmbFunction *nmb_function_new_specialized(NmbLibrary *, const char *name, const struct NmbConstant *constants, uint32_t count) { return nullptr; }
NmbFunction *nmb_function_new_zero_constants(NmbLibrary *, const char *name) { return nullptr; }
NmbFunction *nmb_function_new_required_constants(NmbLibrary *, const char *name, uint32_t one_index) { return nullptr; }
NmbFunction *nmb_function_new_specialized_zero_rest(NmbLibrary *, const char *name, const struct NmbConstant *constants, uint32_t count) { return nullptr; }
void nmb_function_release(NmbFunction *) {}
bool nmb_function_set_specialized_name(NmbFunction *, const char *) { return true; }
uint64_t nmb_function_type(const NmbFunction *) { return 0; }
uint64_t nmb_function_patch_type(const NmbFunction *) { return 0; }
int64_t nmb_function_patch_control_point_count(const NmbFunction *) { return 0; }
NmbComputePipeline *nmb_compute_pipeline_new(NmbDevice *, NmbFunction *) { return nullptr; }
void nmb_compute_pipeline_release(NmbComputePipeline *) {}
uint64_t nmb_compute_pipeline_max_threads(const NmbComputePipeline *) { return 0; }
uint64_t nmb_compute_pipeline_execution_width(const NmbComputePipeline *) { return 0; }
NmbRenderPipeline *nmb_render_pipeline_new(NmbDevice *, const struct NmbRenderPipelineDescriptor *) { return nullptr; }
NmbComputePipeline *nmb_compute_pipeline_new_with_options(NmbDevice *, NmbFunction *, const struct NmbPipelineOptions *) { return nullptr; }
NmbComputePipeline *nmb_compute_pipeline_new_with_descriptor(NmbDevice *, const struct NmbComputePipelineDescriptor *, const struct NmbPipelineOptions *) { return nullptr; }
NmbRenderPipeline *nmb_render_pipeline_new_with_options(NmbDevice *, const struct NmbRenderPipelineDescriptor *, const struct NmbPipelineOptions *) { return nullptr; }
bool nmb_binary_archive_add_render(NmbBinaryArchive *, const struct NmbRenderPipelineDescriptor *) { return true; }
bool nmb_binary_archive_add_compute(NmbBinaryArchive *, NmbFunction *) { return true; }
bool nmb_binary_archive_add_compute_descriptor(NmbBinaryArchive *, const struct NmbComputePipelineDescriptor *) { return true; }
void nmb_render_pipeline_release(NmbRenderPipeline *) {}
NmbReflection *nmb_render_pipeline_reflection(const struct NmbRenderPipelineDescriptor *) { return nullptr; }
NmbReflection *nmb_compute_pipeline_reflection(const struct NmbComputePipelineDescriptor *) { return nullptr; }
const char *nmb_reflection_json(const NmbReflection *) { return nullptr; }
void nmb_reflection_release(NmbReflection *) {}
NmbSampler *nmb_sampler_new(NmbDevice *, const struct NmbSamplerDescriptor *) { return nullptr; }
void nmb_sampler_release(NmbSampler *) {}
NmbDepthStencil *nmb_depth_stencil_new(NmbDevice *, const struct NmbDepthStencilDescriptor *) { return nullptr; }
void nmb_depth_stencil_release(NmbDepthStencil *) {}
int nmb_command_buffer_uses_buffer(const NmbCommandBuffer *, const NmbBuffer *) { return 0; }
int nmb_command_buffer_uses_texture(const NmbCommandBuffer *, const NmbTexture *) { return 0; }
NmbEvent *nmb_event_new(NmbDevice *, bool shared) { return nullptr; }
void nmb_event_release(NmbEvent *) {}
uint64_t nmb_shared_event_value(const NmbEvent *) { return 0; }
bool nmb_shared_event_set_value(NmbEvent *, uint64_t value) { return true; }
bool nmb_shared_event_wait(NmbEvent *, uint64_t value, uint64_t timeout_ms) { return true; }
bool nmb_shared_event_notify(NmbEvent *, uint64_t value, void (*handler)(void *context, uint64_t value), void *context) { return true; }
bool nmb_command_buffer_signal_event(NmbCommandBuffer *, NmbEvent *, uint64_t value) { return true; }
bool nmb_command_buffer_wait_event(NmbCommandBuffer *, NmbEvent *, uint64_t value) { return true; }
NmbFence *nmb_fence_new(NmbDevice *) { return nullptr; }
void nmb_fence_release(NmbFence *) {}
bool nmb_encoder_update_fence(NmbEncoder *, NmbFence *, uint64_t stages) { return true; }
bool nmb_encoder_wait_fence(NmbEncoder *, NmbFence *, uint64_t stages) { return true; }
NmbEncoder *nmb_compute_encoder_new(NmbCommandBuffer *) { return nullptr; }
NmbEncoder *nmb_compute_encoder_with_dispatch(NmbCommandBuffer *, uint64_t dispatch_type) { return nullptr; }
bool nmb_encoder_use_resource(NmbEncoder *, const NmbBuffer *, const NmbTexture *, uint64_t usage, uint64_t stages) { return true; }
bool nmb_encoder_use_heap(NmbEncoder *, const NmbCommandBuffer *, const NmbHeap *, uint64_t stages) { return true; }
bool nmb_heap_hold(const NmbHeap *) { return true; }
void nmb_heap_unhold(const NmbHeap *) {}
bool nmb_encoder_memory_barrier(NmbEncoder *, uint64_t after_stages, uint64_t before_stages) { return true; }
bool nmb_encoder_set_buffer(NmbEncoder *, uint32_t stage, NmbBuffer *, uint64_t offset, uint32_t index) { return true; }
bool nmb_encoder_set_buffer_offset(NmbEncoder *, uint32_t stage, uint64_t offset, uint32_t index) { return true; }
bool nmb_encoder_set_bytes(NmbEncoder *, uint32_t stage, const void *bytes, size_t length, uint32_t index) {
    (void)stage; (void)index;
    if (bytes && length >= 16) {
        const uint8_t *b = (const uint8_t *)bytes;
        const uint8_t tag = b[0];
        for (size_t i = 0; i < length; ++i) {
            if (b[i] != (uint8_t)(tag + i)) {
                gSetBytesBad.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
        }
        if (length == 64 && index == 3) {
            const uint32_t tid = (tag >= 100) ? 1u : 0u;
            gLastTagByTid[tid].store(tag, std::memory_order_release);
        }
        gSetBytesChecks.fetch_add(1, std::memory_order_release);
    }
    return true;
}
bool nmb_encoder_set_sampler(NmbEncoder *, uint32_t stage, NmbSampler *, uint32_t index) { return true; }
NmbRenderPipeline *nmb_tile_pipeline_new(NmbDevice *, const NmbTilePipelineDescriptor *, const struct NmbPipelineOptions *options) { return nullptr; }
bool nmb_render_tile_size(NmbEncoder *, uint64_t *size) { return true; }
bool nmb_render_dispatch_threads_per_tile(NmbEncoder *, const uint64_t *threads) { return true; }
bool nmb_render_dispatch_threads_per_tile_in_region(NmbEncoder *, const uint64_t *threads, const uint64_t *region) { return true; }
bool nmb_render_set_threadgroup_memory_length(NmbEncoder *, uint64_t length, uint64_t offset, uint32_t index) { return true; }
bool nmb_compute_set_pipeline(NmbEncoder *, NmbComputePipeline *) { return true; }
bool nmb_compute_set_threadgroup_memory(NmbEncoder *, uint32_t length, uint32_t index) { return true; }
bool nmb_compute_dispatch(NmbEncoder *, const uint64_t size[3], const uint64_t per_group[3], bool threads) { return true; }
bool nmb_compute_dispatch_indirect(NmbEncoder *, NmbBuffer *, uint64_t offset, const uint64_t per_group[3]) { return true; }
bool nmb_render_set_pipeline(NmbEncoder *, NmbRenderPipeline *) { return true; }
bool nmb_render_set_depth_stencil(NmbEncoder *, NmbDepthStencil *) { return true; }
bool nmb_render_set_viewport(NmbEncoder *, const double viewport[6]) { return true; }
bool nmb_render_set_scissor(NmbEncoder *, const uint64_t rect[4]) { return true; }
bool nmb_render_set_raster(NmbEncoder *, uint64_t cull_mode, uint64_t winding, uint64_t fill_mode) { return true; }
bool nmb_render_set_stencil_reference(NmbEncoder *, uint32_t front, uint32_t back) { return true; }
bool nmb_render_set_blend_color(NmbEncoder *, const float color[4]) { return true; }
bool nmb_render_set_depth_bias(NmbEncoder *, float bias, float slope_scale, float clamp) { return true; }
bool nmb_render_set_line_width(NmbEncoder *, float width) { return true; }
bool nmb_render_set_visibility_mode(NmbEncoder *, uint64_t mode, uint64_t offset) { return true; }
bool nmb_render_set_depth_clip_mode(NmbEncoder *, uint64_t mode) { (void)mode; return true; }
bool nmb_render_set_color_store_action(NmbEncoder *, uint64_t action, uint32_t index) { (void)action; (void)index; return true; }
bool nmb_render_set_depth_store_action(NmbEncoder *, uint64_t action) { (void)action; return true; }
bool nmb_render_set_stencil_store_action(NmbEncoder *, uint64_t action) { (void)action; return true; }
bool nmb_render_draw(NmbEncoder *, uint64_t primitive, uint32_t start, uint32_t count, uint32_t instances, uint32_t base_instance) { return true; }
bool nmb_render_draw_indexed(NmbEncoder *, uint64_t primitive, uint32_t count, uint64_t index_type, NmbBuffer *indices, uint64_t offset, uint32_t instances, int32_t base_vertex, uint32_t base_instance) { return true; }
bool nmb_render_set_tessellation_factor_buffer(NmbEncoder *, NmbBuffer *, uint64_t offset, uint64_t instance_stride) { return true; }
bool nmb_render_set_tessellation_factor_scale(NmbEncoder *, float scale) { return true; }
bool nmb_render_draw_patches(NmbEncoder *, uint32_t control_points, uint32_t patch_start, uint32_t patch_count, NmbBuffer *patch_index, uint64_t patch_index_offset, NmbBuffer *control_point_index, uint64_t control_point_index_offset, uint32_t instances, uint32_t base_instance, NmbBuffer *indirect, uint64_t indirect_offset) { return true; }
bool nmb_blit_copy_buffer(NmbEncoder *, NmbBuffer *source, uint64_t source_offset, NmbBuffer *destination, uint64_t destination_offset, uint64_t size) { return true; }
bool nmb_blit_fill_buffer(NmbEncoder *, NmbBuffer *, uint64_t start, uint64_t end, uint8_t value) { return true; }
bool nmb_blit_buffer_to_texture(NmbEncoder *, NmbBuffer *source, uint64_t offset, uint64_t bytes_per_row, uint64_t bytes_per_image, const uint64_t size[3], NmbTexture *destination, uint64_t slice, uint64_t level, const uint64_t origin[3]) { return true; }
bool nmb_blit_texture_to_buffer(NmbEncoder *, NmbTexture *source, uint64_t slice, uint64_t level, const uint64_t origin[3], const uint64_t size[3], NmbBuffer *destination, uint64_t offset, uint64_t bytes_per_row, uint64_t bytes_per_image) { return true; }
bool nmb_render_draw_indirect(NmbEncoder *, uint64_t, NmbBuffer *, uint64_t) { return true; }
bool nmb_render_draw_indexed_indirect(NmbEncoder *, uint64_t, uint64_t, NmbBuffer *, uint64_t, NmbBuffer *, uint64_t) { return true; }
bool nmb_blit_buffer_to_texture_options(NmbEncoder *, NmbBuffer *, uint64_t, uint64_t, uint64_t, const uint64_t[3], NmbTexture *, uint64_t, uint64_t, const uint64_t[3], uint64_t) { return true; }
bool nmb_blit_texture_to_buffer_options(NmbEncoder *, NmbTexture *, uint64_t, uint64_t, const uint64_t[3], const uint64_t[3], NmbBuffer *, uint64_t, uint64_t, uint64_t, uint64_t) { return true; }
bool nmb_blit_generate_mipmaps(NmbEncoder *, NmbTexture *) { return true; }
} // extern "C"

@interface NSObject (NBProtectedTest)
- (void)setProtectionOptions:(uint64_t)options;
@end

static IOSurfaceRef makeSurface() {
    IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth: @64,
        (id)kIOSurfaceHeight: @16,
        (id)kIOSurfaceBytesPerElement: @4,
        (id)kIOSurfaceBytesPerRow: @256,
        (id)kIOSurfacePixelFormat: @((uint32_t)0x52474241),
    });
    return s;
}

static MTLTextureDescriptor *makeDesc() {
    auto *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                 width:64 height:16 mipmapped:NO];
    d.storageMode = MTLStorageModeShared;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget | MTLTextureUsagePixelFormatView;
    return d;
}

static void encodeUse(id<MTLCommandBuffer> cb, id<MTLTexture> tex) {
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = tex;
    rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    [enc setFragmentTexture:tex atIndex:0];
    [enc endEncoding];
}

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        return 1; \
    } \
} while (0)

static bool waitForPending(size_t expected) {
    for (int i = 0; i < 400; ++i) {
        {
            std::lock_guard<std::mutex> lock(gMockLock);
            if (gPendingCommits.size() >= expected) return true;
        }
        usleep(1000);
    }
    return false;
}

int main() {
    @autoreleasepool {
        // Ensure we are running under WindowServer progname so gCountsSurfaceUse == true.
        if (strcmp(getprogname(), "WindowServer") != 0) {
            std::fprintf(stderr, "FAIL: progname is '%s', expected 'WindowServer'\n", getprogname());
            return 1;
        }
        const char *env = getenv("METAL2VULKAN_SURFACE_USE_CMDBUF");
        const bool cmdbufMode = !(env && strcmp(env, "0") == 0);

        id<MTLDevice> dev = native_bridge_metal_open("/mock/loader", "/tmp", 1, nullptr);
        CHECK(dev != nil, "native_bridge_metal_open returned nil");
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil, "newCommandQueue returned nil");

        if (!cmdbufMode) {
            // Legacy =0 mode parity: NBTexture itself increments use count on creation and decrements on dealloc.
            IOSurfaceRef s = makeSurface();
            CHECK(s != nullptr, "makeSurface failed");
            CHECK(!IOSurfaceIsInUse(s), "fresh surface must not be in use");
            @autoreleasepool {
                id<MTLTexture> tex = [dev newTextureWithDescriptor:makeDesc() iosurface:s plane:0];
                CHECK(tex != nil, "newTextureWithDescriptor failed");
                CHECK(IOSurfaceIsInUse(s), "legacy mode (=0) must mark surface in use while NBTexture lives");
                (void)tex;
            }
            CHECK(!IOSurfaceIsInUse(s), "legacy mode (=0) must release use count when NBTexture deallocs");
            CFRelease(s);
            std::printf("PASS: legacy METAL2VULKAN_SURFACE_USE_CMDBUF=0 parity\n");
            return 0;
        }

        // =====================================================================
        // Edge Test 1: Overlapping command buffers on the same IOSurface S
        //              (both FIFO CB1->CB2 and out-of-order CB2->CB1 completion)
        // =====================================================================
        {
            IOSurfaceRef s = makeSurface();
            CHECK(s != nullptr, "T1 makeSurface");
            id<MTLTexture> tex = [dev newTextureWithDescriptor:makeDesc() iosurface:s plane:0];
            CHECK(tex != nil, "T1 newTexture");
            // In cmdbuf mode, creating NBTexture alone must NOT mark the surface in use!
            CHECK(!IOSurfaceIsInUse(s), "T1 texture creation alone must leave IOSurfaceIsInUse == false");

            // 1a. FIFO completion (CB1 completes before CB2)
            id<MTLCommandBuffer> cb1 = [q commandBuffer];
            id<MTLCommandBuffer> cb2 = [q commandBuffer];
            encodeUse(cb1, tex);
            CHECK(IOSurfaceIsInUse(s), "T1a CB1 own: must mark surface in use");
            encodeUse(cb2, tex);
            CHECK(IOSurfaceIsInUse(s), "T1a CB2 own: must keep surface in use");
            [cb1 commit];
            [cb2 commit];
            CHECK(waitForPending(2), "T1a both CBs submitted");
            CHECK(completePendingAt(0), "T1a complete CB1");
            [cb1 waitUntilCompleted];
            CHECK(IOSurfaceIsInUse(s), "T1a surface MUST remain in use while CB2 is still in flight");
            CHECK(completePendingAt(0), "T1a complete CB2");
            [cb2 waitUntilCompleted];
            CHECK(!IOSurfaceIsInUse(s), "T1a surface must drop to not-in-use once CB2 completes");

            // 1b. Out-of-order completion (CB2 completes before CB1)
            id<MTLCommandBuffer> cb3 = [q commandBuffer];
            id<MTLCommandBuffer> cb4 = [q commandBuffer];
            encodeUse(cb3, tex);
            encodeUse(cb4, tex);
            [cb3 commit];
            [cb4 commit];
            CHECK(waitForPending(2), "T1b both CBs submitted");
            CHECK(completePendingAt(1), "T1b complete CB4 first");
            [cb4 waitUntilCompleted];
            CHECK(IOSurfaceIsInUse(s), "T1b surface MUST remain in use while CB3 is still in flight");
            CHECK(completePendingAt(0), "T1b complete CB3 second");
            [cb3 waitUntilCompleted];
            CHECK(!IOSurfaceIsInUse(s), "T1b surface must drop to not-in-use once CB3 completes");

            CFRelease(s);
            std::printf("PASS: Edge Test 1 (overlapping CBs FIFO + out-of-order on same IOSurface)\n");
        }

        // =====================================================================
        // Edge Test 2: Multi-view (newTextureViewWithPixelFormat:) sharing same S
        //              on same CB AND across overlapping CBs (even after views drop)
        // =====================================================================
        {
            IOSurfaceRef s = makeSurface();
            CHECK(s != nullptr, "T2 makeSurface");
            id<MTLCommandBuffer> cb1 = [q commandBuffer];
            id<MTLCommandBuffer> cb2 = [q commandBuffer];
            @autoreleasepool {
                id<MTLTexture> base = [dev newTextureWithDescriptor:makeDesc() iosurface:s plane:0];
                id<MTLTexture> view1 = [base newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB];
                id<MTLTexture> view2 = [view1 newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm];
                CHECK(base && view1 && view2, "T2 views created");
                CHECK(!IOSurfaceIsInUse(s), "T2 base+views alone must not mark surface in use");

                // Use base + view1 + view2 all inside CB1 (3 distinct NBTexture objects sharing IOSurface S)
                MTLRenderPassDescriptor *rp1 = [MTLRenderPassDescriptor renderPassDescriptor];
                rp1.colorAttachments[0].texture = base;
                rp1.colorAttachments[0].loadAction = MTLLoadActionLoad;
                rp1.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> e1 = [cb1 renderCommandEncoderWithDescriptor:rp1];
                [e1 setFragmentTexture:view1 atIndex:0];
                [e1 setFragmentTexture:view2 atIndex:1];
                [e1 endEncoding];
                CHECK(IOSurfaceIsInUse(s), "T2 CB1 with base+view1+view2 must mark surface in use");

                // Use view2 in overlapping CB2
                encodeUse(cb2, view2);
                [cb1 commit];
                [cb2 commit];
                // Drop caller refs to base/view1/view2 while CB1 & CB2 are still in flight!
            }
            CHECK(waitForPending(2), "T2 both multi-view CBs submitted");
            CHECK(IOSurfaceIsInUse(s), "T2 surface must stay in use after caller drops texture views");
            CHECK(completePendingAt(0), "T2 complete CB1");
            [cb1 waitUntilCompleted];
            CHECK(IOSurfaceIsInUse(s), "T2 surface must stay in use while CB2 (view2) is still in flight");
            CHECK(completePendingAt(0), "T2 complete CB2");
            [cb2 waitUntilCompleted];
            CHECK(!IOSurfaceIsInUse(s), "T2 surface must return cleanly to not-in-use (balanced across all views)");
            CFRelease(s);
            std::printf("PASS: Edge Test 2 (multi-view newTextureViewWithPixelFormat sharing IOSurface)\n");
        }

        // =====================================================================
        // Edge Test 3: Refused commit (setProtectionOptions:1 & commit error)
        //              + Uncommitted CB dropped in @autoreleasepool
        // =====================================================================
        {
            IOSurfaceRef s = makeSurface();
            CHECK(s != nullptr, "T3 makeSurface");
            id<MTLTexture> tex = [dev newTextureWithDescriptor:makeDesc() iosurface:s plane:0];
            CHECK(tex != nil, "T3 newTexture");

            // 3a. Uncommitted CB dropped in @autoreleasepool -> dealloc must disown once pending batch flushes!
            @autoreleasepool {
                id<MTLCommandBuffer> uncommitted = [q commandBuffer];
                encodeUse(uncommitted, tex);
                CHECK(IOSurfaceIsInUse(s), "T3a uncommitted CB own: marks surface in use");
            }
            // M4.7: endEncoding no longer flushes per-pass; flush via an empty CB commit (like next frame) to drain tBatch.
            @autoreleasepool {
                id<MTLCommandBuffer> fl = [q commandBuffer];
                [fl commit];
                CHECK(waitForPending(1), "T3a flush CB submitted");
                CHECK(completePendingAt(0), "T3a complete flush CB");
                [fl waitUntilCompleted];
            }
            for (int w = 0; w < 200 && IOSurfaceIsInUse(s); ++w) usleep(1000);
            CHECK(!IOSurfaceIsInUse(s), "T3a uncommitted CB dealloc MUST decrement surface use count");

            // 3b. Locally refused CB (setProtectionOptions:1) -> commit fails locally, disown runs immediately,
            //     AND subsequent dealloc must not double-decrement!
            @autoreleasepool {
                id<MTLCommandBuffer> refused = [q commandBuffer];
                encodeUse(refused, tex);
                CHECK(IOSurfaceIsInUse(s), "T3b refused CB own: marks surface in use");
                [(id)refused setProtectionOptions:1];
                [refused commit];
                [refused waitUntilCompleted];
                CHECK(refused.status == MTLCommandBufferStatusError, "T3b refused CB status must be Error");
                CHECK(!IOSurfaceIsInUse(s), "T3b refused CB must release surface use count upon completion (before dealloc)");
            }
            CHECK(!IOSurfaceIsInUse(s), "T3b surface stays clean after refused CB dealloc");

            // 3c. Backend commit failure (nmb_command_buffer_commit returns false) -> disown on failure
            @autoreleasepool {
                id<MTLCommandBuffer> failed = [q commandBuffer];
                encodeUse(failed, tex);
                CHECK(IOSurfaceIsInUse(s), "T3c failed-commit CB own: marks surface in use");
                gFailNextCommit.store(true);
                [failed commit];
                [failed waitUntilCompleted];
                CHECK(failed.status == MTLCommandBufferStatusError, "T3c failed-commit CB status must be Error");
                CHECK(!IOSurfaceIsInUse(s), "T3c failed-commit CB must release surface use count immediately");
            }
            CHECK(!IOSurfaceIsInUse(s), "T3c surface stays clean after failed-commit CB dealloc");

            CFRelease(s);
            std::printf("PASS: Edge Test 3 (uncommitted CB dealloc + locally refused CB + failed commit)\n");
        }

        // =====================================================================
        // M4.7 Test 5: Switch S1-S5 (HandoffQueue/OwnedWord + OwnMemo + Inline setBytes
        //              + NBRenderEncoder object_pool reuse + PassCache nil-skip + IOSurfaceGetSeed)
        // =====================================================================
        {
            IOSurfaceRef s = makeSurface();
            CHECK(s != nullptr, "T5 makeSurface");
            gSeedUpdateCount.store(0);
            id<MTLTexture> tex = [dev newTextureWithDescriptor:makeDesc() iosurface:s plane:0];
            CHECK(tex != nil, "T5 newTexture");
            CHECK(gSeedUpdateCount.load() == 1, "T5 initial IOSurfaceGetSeed must be forwarded on texture creation");
            const uint32_t seed0 = gLastSeedSeen.load();

            std::vector<uintptr_t> uniqueEncoders;
            gSetBytesChecks.store(0);
            gSetBytesBad.store(0);
            for (int iter = 0; iter < 100; ++iter) {
                if (iter == 50) {
                    IOSurfaceLock(s, 0, nullptr);
                    *(uint32_t *)IOSurfaceGetBaseAddress(s) = 0x12345678u;
                    IOSurfaceUnlock(s, 0, nullptr);
                }
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                    rp.colorAttachments[0].texture = tex;
                    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
                    CHECK(enc != nil, "T5 renderCommandEncoder");
                    uintptr_t addr = (uintptr_t)(__bridge void *)enc;
                    if (std::find(uniqueEncoders.begin(), uniqueEncoders.end(), addr) == uniqueEncoders.end())
                        uniqueEncoders.push_back(addr);

                    uint8_t vbytes[128], fbytes[256];
                    for (size_t k = 0; k < sizeof vbytes; ++k) vbytes[k] = (uint8_t)((iter & 0xff) + k);
                    for (size_t k = 0; k < sizeof fbytes; ++k) fbytes[k] = (uint8_t)(((iter + 7) & 0xff) + k);
                    [enc setVertexBytes:vbytes length:sizeof vbytes atIndex:0];
                    [enc setFragmentBytes:fbytes length:sizeof fbytes atIndex:0];
                    [enc setFragmentTexture:tex atIndex:0];
                    [enc setFragmentTexture:tex atIndex:1];
                    [enc setViewport:(MTLViewport){0, 0, 64, 64, 0, 1}];
                    [enc setScissorRect:(MTLScissorRect){0, 0, 64, 64}];
                    [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
                    [enc endEncoding];
                    [cb commit];
                    CHECK(waitForPending(1), "T5 CB submitted");
                    CHECK(completePendingAt(0), "T5 CB completed");
                    [cb waitUntilCompleted];
                }
            }
            CHECK(gSetBytesBad.load() == 0, "T5 inline setBytes payload must be 100% bit-exact");
            CHECK(gSetBytesChecks.load() == 200, "T5 expected 200 inline setBytes calls verified");
            CHECK(uniqueEncoders.size() <= 4, "T5 NBRenderEncoder Switch object_pool must recycle instances (<=4 unique across 100 passes)");
            CHECK(gSeedUpdateCount.load() == 2 && gLastSeedSeen.load() != seed0,
                  "T5 IOSurfaceGetSeed must forward on creation + 1 CPU bump only (skip 99 unchanged binds)");
            CHECK(!IOSurfaceIsInUse(s), "T5 surface cleanly released after 100 passes");
            CFRelease(s);
            std::printf("PASS: M4.7 Test 5 (pool unique=%zu/100, inline setBytes=%llu/200 ok, seedUpdates=%llu)\n",
                        uniqueEncoders.size(), (unsigned long long)gSetBytesChecks.load(),
                        (unsigned long long)gSeedUpdateCount.load());
        }

        // =====================================================================
        // M4.7 Test 6: Audit Fixes #1/#2/#4 — 2-producer concurrent MPSC encodeDrain ordering
        //              + Blit & useResource: IOSurfaceGetSeed refresh
        // =====================================================================
        {
            // 6a. Blit copyFromTexture: and useResource: MUST forward bumped IOSurfaceGetSeed
            IOSurfaceRef s1 = makeSurface(), s2 = makeSurface();
            CHECK(s1 && s2, "T6a makeSurfaces");
            gSeedUpdateCount.store(0);
            id<MTLTexture> t1 = [dev newTextureWithDescriptor:makeDesc() iosurface:s1 plane:0];
            id<MTLTexture> t2 = [dev newTextureWithDescriptor:makeDesc() iosurface:s2 plane:0];
            CHECK(t1 && t2 && gSeedUpdateCount.load() == 2, "T6a initial 2 surface seeds");

            // Bump s1 -> blit copyFromTexture: must sync seed
            IOSurfaceLock(s1, 0, nullptr);
            *(uint32_t *)IOSurfaceGetBaseAddress(s1) = 0xAA55AA55u;
            IOSurfaceUnlock(s1, 0, nullptr);
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromTexture:t1 sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                           sourceSize:MTLSizeMake(64,64,1) toTexture:t2 destinationSlice:0 destinationLevel:0
                    destinationOrigin:MTLOriginMake(0,0,0)];
                [blit endEncoding];
                [cb commit];
                CHECK(waitForPending(1), "T6a blit CB submitted");
                CHECK(completePendingAt(0), "T6a blit CB completed");
                [cb waitUntilCompleted];
            }
            CHECK(gSeedUpdateCount.load() == 3, "T6a BlitEncoder must sync bumped IOSurfaceGetSeed");

            // Bump s2 -> useResource: must sync seed
            IOSurfaceLock(s2, 0, nullptr);
            *(uint32_t *)IOSurfaceGetBaseAddress(s2) = 0x55AA55AAu;
            IOSurfaceUnlock(s2, 0, nullptr);
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                rp.colorAttachments[0].texture = t1;
                rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
                [enc useResource:t2 usage:MTLResourceUsageRead];
                [enc endEncoding];
                [cb commit];
                CHECK(waitForPending(1), "T6a useResource CB submitted");
                CHECK(completePendingAt(0), "T6a useResource CB completed");
                [cb waitUntilCompleted];
            }
            CHECK(gSeedUpdateCount.load() == 4, "T6a useResource: must sync bumped IOSurfaceGetSeed");

            // 6b. Concurrent 2-producer MPSC encodeDrain ordering stress test (via enqueue -> encodeDrain)
            std::atomic<uint64_t> totalDrains{0};
            std::atomic<bool> failed{false};
            gSetBytesChecks.store(0);
            gSetBytesBad.store(0);
            auto worker = [&](int tid) {
                for (int i = 0; i < 60; ++i) {
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                        rp.colorAttachments[0].texture = (tid == 0) ? t1 : t2;
                        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
                        uint8_t payload[64];
                        const uint8_t tag = (uint8_t)(tid * 100 + i + 1);
                        for (size_t k = 0; k < sizeof payload; ++k) payload[k] = (uint8_t)(tag + k);
                        [enc setFragmentBytes:payload length:sizeof payload atIndex:3];
                        [enc endEncoding];
                        // enqueue() calls encodeDrain(): MUST NOT return until THIS thread's exact tag ran!
                        [cb enqueue];
                        if (gLastTagByTid[tid].load(std::memory_order_acquire) != tag) {
                            failed.store(true);
                            return;
                        }
                        totalDrains.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            };
            std::thread th0(worker, 0), th1(worker, 1);
            th0.join(); th1.join();
            CHECK(!failed.load(), "T6b MPSC encodeDrain returned prematurely before producer batch ran");
            CHECK(gSetBytesBad.load() == 0, "T6b MPSC setBytes payload corruption");
            CHECK(gSetBytesChecks.load() == 120 && totalDrains.load() == 120, "T6b expected all 120 MPSC drains");
            // Flush any lingering uncommitted CBs from T6b
            @autoreleasepool {
                id<MTLCommandBuffer> fl = [q commandBuffer];
                [fl commit];
                CHECK(waitForPending(1), "T6b flush submitted");
                CHECK(completePendingAt(0), "T6b flush completed");
                [fl waitUntilCompleted];
            }
            for (int w = 0; w < 200 && (IOSurfaceIsInUse(s1) || IOSurfaceIsInUse(s2)); ++w) usleep(1000);
            CHECK(!IOSurfaceIsInUse(s1) && !IOSurfaceIsInUse(s2), "T6 surfaces cleanly released");
            CFRelease(s1); CFRelease(s2);
            std::printf("PASS: M4.7 Test 6 (MPSC 2-producer 120/120 ordered drains + Blit/useResource seed sync)\n");
        }

        if (getenv("METAL2VULKAN_CPU_PROF") && strcmp(getenv("METAL2VULKAN_CPU_PROF"), "1") == 0) {
            CHECK(gCpuProfQueried.load() >= 6, "cpu_prof snapshot should have been queried for completed CBs");
            std::printf("PASS: Bonus Test 4 (m2v-cpu-prof=1 queried %llu completed CBs cleanly)\n",
                        (unsigned long long)gCpuProfQueried.load());
        }
    }
    return 0;
}
