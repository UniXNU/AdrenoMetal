// SPDX-License-Identifier: MIT
// Deterministic ASan+UBSan host unit tests for M4.8 3D & M7 Wave 1 in NativeBridgeMetalFrontend.mm:
//   - 3D-1: setDepthClipMode: forwarding + feDedup + invalid enum refusal
//   - 3D-2 (GAP-2): setColorStoreAction:atIndex: / setDepthStoreAction: / setStencilStoreAction:
//     + MTLStoreActionUnknown deferred SingleSampleCopy + S5 slot-index fix (slot 1 with slot 0 nil)
//   - 3D-3 (GAP-3 + GAP-1): supportsFeatureSet:10000..10005 + honestSamplesEnabled override
//   - 3D-5 (GAP-5): waitUntilScheduled GPU completion wait for non-WS IOSurface CBs without blocking on _handlers
//   - GAP-4 Tier 4A: intra-process MTLSharedEventHandle export/import + dealloc weak invalidation
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurfaceRef.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>
#include <unistd.h>
#include "../NativeBridgeMetalFrontend.h"
#include "NativeMetalObjects.h"

struct NmbDevice { int dummy; };
struct NmbBuffer { void *ptr = nullptr; uint64_t len = 0; void (*release)(void *, void *, uint64_t) = nullptr; void *ctx = nullptr; };
struct NmbTexture { NmbTextureDescriptor desc = {}; uint64_t size = 4096; };
struct NmbQueue { int dummy; };
struct NmbEncoder { NmbCommandBuffer *cb = nullptr; bool is_blit = false; };
struct NmbEvent { std::atomic<uint64_t> val{0}; };
struct NmbCommandBuffer {
    uint64_t status = MTLCommandBufferStatusNotEnqueued;
    bool native_pres = false;
    void (*on_sched)(void *) = nullptr; void *on_sched_ctx = nullptr;
    void (*on_comp)(void *) = nullptr; void *on_comp_ctx = nullptr;
};

static std::mutex gRecLock;
static std::vector<uint64_t> gDepthClipModes;
static std::vector<std::pair<uint32_t, uint64_t>> gColorStoreActions;
static std::vector<uint64_t> gDepthStoreActions;
static std::vector<uint64_t> gStencilStoreActions;
static std::atomic<uint32_t> gBlitEncoders{0};
static std::atomic<uint32_t> gBlitCopies{0};
static std::atomic<uint32_t> gWaitCalls{0};
static std::atomic<uint32_t> gWaitScheduledCalls{0};
static std::atomic<uint32_t> gPassResolveTexNonNull{0};
static std::atomic<uint32_t> gMissingCalls{0};
static std::atomic<uint32_t> gSeedSourceRegistrations{0};
static NmbSurfaceSeedFn gLastSeedFn = nullptr;
static const void *gLastSeedCtx = nullptr;
static std::atomic<uint32_t> gReplaceCalls{0};
static std::atomic<uint32_t> gSeedDuringReplace{0};
static const char *gLastErr = "mock error";

static void onMissing(const char *cls, const char *sel) {
    (void)cls; (void)sel;
    gMissingCalls.fetch_add(1, std::memory_order_relaxed);
}

static bool mockMacFamily() {
    const char *v = getenv("METAL2VULKAN_MAC_FAMILY");
    return !v || strcmp(v, "0") != 0;
}

extern "C" {
const char *nmb_last_error(void) { return gLastErr; }
const char *nmb_runtime_build(void) { return "mock-m48-wave1"; }
NmbDevice *nmb_device_open(const char *, const char *) { return new NmbDevice{1}; }
void nmb_device_release(NmbDevice *d) { delete d; }
size_t nmb_device_name(const NmbDevice *, char *out, size_t size) {
    if (out && size) strlcpy(out, "MockAdreno740", size);
    return strlen("MockAdreno740");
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
bool nmb_buffer_set_surface_seed_source(NmbBuffer *, NmbSurfaceSeedFn fn, const void *ctx) {
    gSeedSourceRegistrations.fetch_add(1);
    gLastSeedFn = fn;
    gLastSeedCtx = ctx;
    return true;
}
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
bool nmb_command_buffer_wait_scheduled(NmbCommandBuffer *) { gWaitScheduledCalls.fetch_add(1); return true; }
int nmb_command_buffer_wait(NmbCommandBuffer *, uint64_t) { gWaitCalls.fetch_add(1); return 0; }
bool nmb_command_buffer_native_presentation(const NmbCommandBuffer *cb) {
    if (cb) const_cast<NmbCommandBuffer *>(cb)->native_pres = true;
    return true;
}

static const struct { const char *name; uint32_t kind; } kSelectors[] = {
    {"readWriteTextureSupport", NMB_ANSWER_COUNT},
    {"supportsTexture2DMultisampleArray", NMB_ANSWER_FLAG},
    {"supportsTextureSampleCount:", NMB_ANSWER_FLAG_ARG},
    {"supportsFamily:", NMB_ANSWER_FLAG_SIGNED_ARG},
};
const char *nmb_device_answer_selector(size_t index, uint32_t *kind) {
    if (index >= sizeof(kSelectors) / sizeof(kSelectors[0])) return nullptr;
    if (kind) *kind = kSelectors[index].kind;
    return kSelectors[index].name;
}
bool nmb_device_answer(const NmbDevice *, const char *selector, uint64_t arg, uint64_t *out) {
    if (!selector || !out) return false;
    if (!strcmp(selector, "readWriteTextureSupport")) { *out = MTLReadWriteTextureTier2; return true; }
    if (!strcmp(selector, "supportsTexture2DMultisampleArray")) { *out = 1; return true; }
    if (!strcmp(selector, "supportsTextureSampleCount:")) { *out = (arg == 1 || arg == 2 || arg == 4) ? 1 : 0; return true; }
    if (!strcmp(selector, "supportsFamily:")) {
        bool ok = (arg == 1001 || arg == 1002 || arg == 1003 || arg == 3001 || arg == 3002);
        if (mockMacFamily() && (arg == 2001 || arg == 2002 || arg == 3003)) ok = true;
        *out = ok ? 1 : 0;
        return true;
    }
    return false;
}

NmbBuffer *nmb_buffer_new(NmbDevice *, uint64_t length, uint64_t, const void *) {
    auto *b = new NmbBuffer(); b->ptr = calloc(1, (size_t)(length ? length : 16)); b->len = length; return b;
}
NmbBuffer *nmb_buffer_new_no_copy(NmbDevice *, void *ptr, uint64_t length, uint64_t) {
    auto *b = new NmbBuffer(); b->ptr = ptr; b->len = length; return b;
}
NmbBuffer *nmb_buffer_new_no_copy_releasing(NmbDevice *, void *ptr, uint64_t length, uint64_t,
                                            void (*release)(void *, void *, uint64_t), void *ctx) {
    auto *b = new NmbBuffer(); b->ptr = ptr; b->len = length; b->release = release; b->ctx = ctx; return b;
}
void nmb_buffer_release(NmbBuffer *b) { if (!b) return; if (b->release) b->release(b->ctx, b->ptr, b->len); delete b; }
void *nmb_buffer_contents(const NmbBuffer *b) { return b ? b->ptr : nullptr; }
uint64_t nmb_buffer_length(const NmbBuffer *b) { return b ? b->len : 0; }
uint64_t nmb_buffer_allocated_size(const NmbBuffer *b) { return b ? b->len : 0; }
NmbTexture *nmb_texture_new(NmbDevice *, const struct NmbTextureDescriptor *d) { auto *t = new NmbTexture(); if (d) t->desc = *d; return t; }
NmbTexture *nmb_texture_new_on_buffer(NmbBuffer *, const struct NmbTextureDescriptor *d, uint64_t, uint64_t, bool) {
    auto *t = new NmbTexture(); if (d) t->desc = *d; return t;
}
NmbTexture *nmb_texture_new_view(NmbTexture *base, uint64_t format, uint64_t kind, const uint64_t[2], const uint64_t[2], bool) {
    auto *t = new NmbTexture(); if (base) t->desc = base->desc; t->desc.format = format; if (kind) t->desc.type = kind; return t;
}
void nmb_texture_release(NmbTexture *t) { delete t; }
void nmb_texture_set_surface_seed(const NmbTexture *, uint32_t) {}
void nmb_texture_describe(const NmbTexture *t, struct NmbTextureDescriptor *out) { if (t && out) *out = t->desc; }
uint64_t nmb_texture_allocated_size(const NmbTexture *t) { return t ? t->size : 0; }
NmbQueue *nmb_queue_new(NmbDevice *) { return new NmbQueue{1}; }
NmbQueue *nmb_queue_new_with_max_command_buffer_count(NmbDevice *, size_t) { return new NmbQueue{1}; }
void nmb_queue_release(NmbQueue *q) { delete q; }
NmbCommandBuffer *nmb_command_buffer_new(NmbQueue *) { return new NmbCommandBuffer(); }
void nmb_command_buffer_release(NmbCommandBuffer *cb) { delete cb; }
bool nmb_command_buffer_keep(const NmbCommandBuffer *, const void *, uint32_t) { return true; }
bool nmb_command_buffer_on_scheduled(NmbCommandBuffer *cb, void (*h)(void *), void *ctx) { cb->on_sched = h; cb->on_sched_ctx = ctx; return true; }
bool nmb_command_buffer_on_completed(NmbCommandBuffer *cb, void (*h)(void *), void *ctx) { cb->on_comp = h; cb->on_comp_ctx = ctx; return true; }
bool nmb_command_buffer_commit(NmbCommandBuffer *cb) {
    cb->status = MTLCommandBufferStatusScheduled;
    if (cb->on_sched) cb->on_sched(cb->on_sched_ctx);
    if (cb->on_comp) {
        auto comp = cb->on_comp;
        void *ctx = cb->on_comp_ctx;
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            cb->status = MTLCommandBufferStatusCompleted;
            comp(ctx);
        });
    } else {
        cb->status = MTLCommandBufferStatusCompleted;
    }
    return true;
}
uint64_t nmb_command_buffer_status(const NmbCommandBuffer *cb) { return cb ? cb->status : MTLCommandBufferStatusError; }
size_t nmb_command_buffer_error(const NmbCommandBuffer *, char *out, size_t size) { if (out && size) strlcpy(out, gLastErr, size); return strlen(gLastErr); }
uint64_t nmb_command_buffer_metal_error_code(const NmbCommandBuffer *) { return 0; }
double nmb_command_buffer_gpu_time(const NmbCommandBuffer *, bool) { return 0.0; }
uint64_t nmb_command_buffer_diagnostic_id(const NmbCommandBuffer *) { return 1; }
bool nmb_command_buffer_cpu_prof(const NmbCommandBuffer *, uint64_t *out24) { if (out24) memset(out24, 0, 24 * sizeof(uint64_t)); return true; }

NmbEncoder *nmb_blit_encoder_new(NmbCommandBuffer *cb) { gBlitEncoders.fetch_add(1); return new NmbEncoder{cb, true}; }
NmbEncoder *nmb_render_encoder_new(NmbCommandBuffer *cb, const struct NmbRenderPassDescriptor *d) {
    if (d) {
        for (int i = 0; i < 8; ++i)
            if (d->colors[i].resolve_texture) gPassResolveTexNonNull.fetch_add(1);
    }
    return new NmbEncoder{cb, false};
}
bool nmb_encoder_end(NmbEncoder *e) { delete e; return true; }
void nmb_encoder_discard(NmbEncoder *e) { delete e; }
bool nmb_encoder_set_texture(NmbEncoder *, uint32_t, NmbTexture *, uint32_t) { return true; }
bool nmb_blit_copy_texture(NmbEncoder *, NmbTexture *, uint64_t, uint64_t, const uint64_t[3],
                           const uint64_t[3], NmbTexture *, uint64_t, uint64_t, const uint64_t[3]) {
    gBlitCopies.fetch_add(1);
    return true;
}
bool nmb_render_set_depth_clip_mode(NmbEncoder *, uint64_t mode) {
    std::lock_guard<std::mutex> lock(gRecLock);
    gDepthClipModes.push_back(mode);
    if (mode > 1) { gLastErr = "invalid depth clip mode"; return false; }
    return true;
}
bool nmb_render_set_color_store_action(NmbEncoder *, uint64_t action, uint32_t index) {
    std::lock_guard<std::mutex> lock(gRecLock);
    gColorStoreActions.push_back({index, action});
    return true;
}
bool nmb_render_set_depth_store_action(NmbEncoder *, uint64_t action) {
    std::lock_guard<std::mutex> lock(gRecLock);
    gDepthStoreActions.push_back(action);
    return true;
}
bool nmb_render_set_stencil_store_action(NmbEncoder *, uint64_t action) {
    std::lock_guard<std::mutex> lock(gRecLock);
    gStencilStoreActions.push_back(action);
    return true;
}

NmbEvent *nmb_event_new(NmbDevice *, bool shared) { (void)shared; return new NmbEvent(); }
void nmb_event_release(NmbEvent *e) { delete e; }
uint64_t nmb_shared_event_value(const NmbEvent *e) { return e ? e->val.load() : 0; }
bool nmb_shared_event_set_value(NmbEvent *e, uint64_t v) { if (e) e->val.store(v); return true; }
bool nmb_shared_event_wait(NmbEvent *, uint64_t, uint64_t) { return true; }
bool nmb_shared_event_notify(NmbEvent *, uint64_t, void (*)(void *, uint64_t), void *) { return true; }

// Remaining unused stubs
const void *nmb_fixture_air(size_t *) { return nullptr; }
const void *nmb_scanout_convert_air(size_t *) { return nullptr; }
const void *nmb_function_constant_air(size_t *) { return nullptr; }
bool nmb_system_cache_open(const char *, const uint32_t *, size_t) { return true; }
void nmb_cache_readable_by_all(bool) {}
bool nmb_system_cache_counts(uint64_t[4]) { return true; }
uint8_t *nmb_system_cache_read(const char *, uint64_t, size_t *) { return nullptr; }
void nmb_system_cache_verdict(bool, uint64_t) {}
bool nmb_device_fast_path_counts(const NmbDevice *, uint64_t[15]) { return true; }
bool nmb_device_pass_counts(const NmbDevice *, uint64_t[10]) { return true; }
bool nmb_device_memory_counts(const NmbDevice *, uint64_t[10]) { return true; }
bool nmb_device_runtime_memory(const NmbDevice *, NmbRuntimeMemory *) { return true; }
bool nmb_device_memory_kinds(const NmbDevice *, uint64_t[48]) { return true; }
bool nmb_device_pipeline_counts(const NmbDevice *, uint64_t[8]) { return true; }
size_t nmb_stage_ring_read(uint64_t, void *, size_t, uint64_t *) { return 0; }
size_t nmb_device_release_kept_memory(const NmbDevice *) { return 0; }
bool nmb_no_copy_remaps(uint64_t[2]) { return true; }
size_t nmb_last_warning(char *, size_t) { return 0; }
bool nmb_device_max_threads_per_threadgroup(const NmbDevice *, uint64_t[3]) { return true; }
size_t nmb_device_vendor_name(const NmbDevice *, char *, size_t) { return 0; }
size_t nmb_device_family_waivers(const NmbDevice *, char *, size_t) { return 0; }
uint64_t nmb_device_linear_bytes_per_row(const NmbDevice *, uint64_t, uint64_t) { return 0; }
NmbBinaryArchive *nmb_binary_archive_new(NmbDevice *, const char *) { return nullptr; }
void nmb_binary_archive_release(NmbBinaryArchive *) {}
bool nmb_binary_archive_serialize(NmbBinaryArchive *, const char *) { return true; }
uint64_t nmb_buffer_gpu_address(const NmbBuffer *) { return 0; }
bool nmb_buffer_hold(const NmbBuffer *) { return true; }
void nmb_buffer_unhold(const NmbBuffer *) {}
NmbHeap *nmb_heap_new(NmbDevice *, uint64_t, uint64_t, uint64_t) { return nullptr; }
void nmb_heap_release(NmbHeap *) {}
uint64_t nmb_heap_size(const NmbHeap *) { return 0; }
uint64_t nmb_heap_used_size(const NmbHeap *) { return 0; }
uint64_t nmb_heap_allocated_size(const NmbHeap *) { return 0; }
uint64_t nmb_heap_max_available_size(const NmbHeap *, uint64_t) { return 0; }
uint64_t nmb_heap_set_purgeable_state(const NmbHeap *, uint64_t) { return 0; }
NmbBuffer *nmb_heap_new_buffer(const NmbHeap *, uint64_t, uint64_t, uint64_t) { return nullptr; }
NmbTexture *nmb_heap_new_texture(const NmbHeap *, const struct NmbTextureDescriptor *, uint64_t) { return nullptr; }
bool nmb_device_heap_texture_size_and_align(const NmbDevice *, const struct NmbTextureDescriptor *, uint64_t[2]) { return true; }
bool nmb_device_heap_buffer_size_and_align(const NmbDevice *, uint64_t, uint64_t, uint64_t[2]) { return true; }
NmbTexture *nmb_texture_new_on_surface(NmbDevice *, NmbBuffer *, const struct NmbTextureDescriptor *, uint64_t, uint64_t, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint32_t, NmbSurfaceSeedFn, const void *) { return nullptr; }
bool nmb_ycbcr_surface_counts(const NmbDevice *, uint64_t[14]) { return true; }
NmbTexture *nmb_texture_new_linear(NmbBuffer *, const struct NmbTextureDescriptor *, uint64_t, uint64_t, uint64_t) { return nullptr; }
uint64_t nmb_texture_set_purgeable_state(const NmbTexture *, uint64_t) { return 0; }
uint64_t nmb_buffer_set_purgeable_state(const NmbBuffer *, uint64_t) { return 0; }
bool nmb_texture_hold(const NmbTexture *) { return true; }
void nmb_texture_unhold(const NmbTexture *) {}
uint64_t nmb_device_current_allocated_size(const NmbDevice *) { return 0; }
bool nmb_texture_make_aliasable(const NmbTexture *) { return true; }
bool nmb_texture_is_aliasable(const NmbTexture *) { return true; }
bool nmb_buffer_make_aliasable(const NmbBuffer *) { return true; }
bool nmb_buffer_is_aliasable(const NmbBuffer *) { return true; }
NmbTexture *nmb_texture_new_view_swizzle(NmbTexture *, uint64_t, uint64_t, const uint64_t[2], const uint64_t[2], uint64_t) { return nullptr; }
uint32_t nmb_function_constant_count(const NmbFunction *) { return 0; }
size_t nmb_function_constant_name_size(const NmbFunction *, uint32_t) { return 0; }
bool nmb_function_constant_at(const NmbFunction *, uint32_t, char *, size_t, uint64_t *, uint64_t *, bool *) { return true; }
int32_t nmb_function_attribute_count(const NmbFunction *) { return 0; }
size_t nmb_function_attribute_at(const NmbFunction *, uint32_t, char *, size_t, uint64_t[5]) { return 0; }
bool nmb_render_set_viewports(NmbEncoder *, const double *, size_t) { return true; }
bool nmb_render_set_scissors(NmbEncoder *, const uint64_t *, size_t) { return true; }
bool nmb_texture_replace(NmbTexture *, const uint64_t[6], uint64_t, uint64_t, const void *, uint64_t, uint64_t, uint64_t) {
    gReplaceCalls.fetch_add(1);
    if (gLastSeedFn && gLastSeedCtx) gSeedDuringReplace.store(gLastSeedFn(gLastSeedCtx));
    return true;
}
bool nmb_texture_get_bytes(const NmbTexture *, void *, uint64_t, uint64_t, uint64_t, const uint64_t[6], uint64_t, uint64_t) { return true; }
NmbLibrary *nmb_library_new(NmbDevice *, const void *, size_t, bool) { return nullptr; }
void nmb_library_release(NmbLibrary *) {}
uint32_t nmb_library_function_count(const NmbLibrary *) { return 0; }
size_t nmb_library_function_name(const NmbLibrary *, uint32_t, char *, size_t) { return 0; }
NmbFunction *nmb_function_new(NmbLibrary *, const char *) { return nullptr; }
NmbFunction *nmb_function_new_specialized(NmbLibrary *, const char *, const struct NmbConstant *, uint32_t) { return nullptr; }
NmbFunction *nmb_function_new_zero_constants(NmbLibrary *, const char *) { return nullptr; }
NmbFunction *nmb_function_new_required_constants(NmbLibrary *, const char *, uint32_t) { return nullptr; }
NmbFunction *nmb_function_new_specialized_zero_rest(NmbLibrary *, const char *, const struct NmbConstant *, uint32_t) { return nullptr; }
void nmb_function_release(NmbFunction *) {}
uint64_t nmb_function_type(const NmbFunction *) { return 0; }
uint64_t nmb_function_patch_type(const NmbFunction *) { return 0; }
int64_t nmb_function_patch_control_point_count(const NmbFunction *) { return 0; }
bool nmb_function_set_specialized_name(NmbFunction *, const char *) { return true; }
NmbComputePipeline *nmb_compute_pipeline_new(NmbDevice *, NmbFunction *) { return nullptr; }
NmbComputePipeline *nmb_compute_pipeline_new_with_descriptor(NmbDevice *, const struct NmbComputePipelineDescriptor *, const struct NmbPipelineOptions *) { return nullptr; }
void nmb_compute_pipeline_release(NmbComputePipeline *) {}
uint64_t nmb_compute_pipeline_max_threads(const NmbComputePipeline *) { return 0; }
uint64_t nmb_compute_pipeline_execution_width(const NmbComputePipeline *) { return 0; }
NmbRenderPipeline *nmb_render_pipeline_new(NmbDevice *, const struct NmbRenderPipelineDescriptor *) { return nullptr; }
NmbComputePipeline *nmb_compute_pipeline_new_with_options(NmbDevice *, NmbFunction *, const struct NmbPipelineOptions *) { return nullptr; }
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
bool nmb_command_buffer_signal_event(NmbCommandBuffer *, NmbEvent *, uint64_t) { return true; }
bool nmb_command_buffer_wait_event(NmbCommandBuffer *, NmbEvent *, uint64_t) { return true; }
NmbFence *nmb_fence_new(NmbDevice *) { return nullptr; }
void nmb_fence_release(NmbFence *) {}
bool nmb_encoder_update_fence(NmbEncoder *, NmbFence *, uint64_t) { return true; }
bool nmb_encoder_wait_fence(NmbEncoder *, NmbFence *, uint64_t) { return true; }
NmbEncoder *nmb_compute_encoder_new(NmbCommandBuffer *) { return nullptr; }
NmbEncoder *nmb_compute_encoder_with_dispatch(NmbCommandBuffer *, uint64_t) { return nullptr; }
bool nmb_encoder_use_resource(NmbEncoder *, const NmbBuffer *, const NmbTexture *, uint64_t, uint64_t) { return true; }
bool nmb_encoder_use_heap(NmbEncoder *, const NmbCommandBuffer *, const NmbHeap *, uint64_t) { return true; }
bool nmb_heap_hold(const NmbHeap *) { return true; }
void nmb_heap_unhold(const NmbHeap *) {}
bool nmb_encoder_memory_barrier(NmbEncoder *, uint64_t, uint64_t) { return true; }
bool nmb_encoder_set_buffer(NmbEncoder *, uint32_t, NmbBuffer *, uint64_t, uint32_t) { return true; }
bool nmb_encoder_set_buffer_offset(NmbEncoder *, uint32_t, uint64_t, uint32_t) { return true; }
bool nmb_encoder_set_bytes(NmbEncoder *, uint32_t, const void *, size_t, uint32_t) { return true; }
bool nmb_encoder_set_sampler(NmbEncoder *, uint32_t, NmbSampler *, uint32_t) { return true; }
NmbRenderPipeline *nmb_tile_pipeline_new(NmbDevice *, const NmbTilePipelineDescriptor *, const struct NmbPipelineOptions *) { return nullptr; }
bool nmb_render_tile_size(NmbEncoder *, uint64_t *) { return true; }
bool nmb_render_dispatch_threads_per_tile(NmbEncoder *, const uint64_t *) { return true; }
bool nmb_render_dispatch_threads_per_tile_in_region(NmbEncoder *, const uint64_t *, const uint64_t *) { return true; }
bool nmb_render_set_threadgroup_memory_length(NmbEncoder *, uint64_t, uint64_t, uint32_t) { return true; }
bool nmb_compute_set_pipeline(NmbEncoder *, NmbComputePipeline *) { return true; }
bool nmb_compute_set_threadgroup_memory(NmbEncoder *, uint32_t, uint32_t) { return true; }
bool nmb_compute_dispatch(NmbEncoder *, const uint64_t[3], const uint64_t[3], bool) { return true; }
bool nmb_compute_dispatch_indirect(NmbEncoder *, NmbBuffer *, uint64_t, const uint64_t[3]) { return true; }
bool nmb_render_set_pipeline(NmbEncoder *, NmbRenderPipeline *) { return true; }
bool nmb_render_set_depth_stencil(NmbEncoder *, NmbDepthStencil *) { return true; }
bool nmb_render_set_viewport(NmbEncoder *, const double[6]) { return true; }
bool nmb_render_set_scissor(NmbEncoder *, const uint64_t[4]) { return true; }
bool nmb_render_set_raster(NmbEncoder *, uint64_t, uint64_t, uint64_t) { return true; }
bool nmb_render_set_stencil_reference(NmbEncoder *, uint32_t, uint32_t) { return true; }
bool nmb_render_set_blend_color(NmbEncoder *, const float[4]) { return true; }
bool nmb_render_set_depth_bias(NmbEncoder *, float, float, float) { return true; }
bool nmb_render_set_line_width(NmbEncoder *, float) { return true; }
bool nmb_render_set_visibility_mode(NmbEncoder *, uint64_t, uint64_t) { return true; }
bool nmb_render_draw(NmbEncoder *, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t) { return true; }
bool nmb_render_draw_indexed(NmbEncoder *, uint64_t, uint32_t, uint64_t, NmbBuffer *, uint64_t, uint32_t, int32_t, uint32_t) { return true; }
bool nmb_render_set_tessellation_factor_buffer(NmbEncoder *, NmbBuffer *, uint64_t, uint64_t) { return true; }
bool nmb_render_set_tessellation_factor_scale(NmbEncoder *, float) { return true; }
bool nmb_render_draw_patches(NmbEncoder *, uint32_t, uint32_t, uint32_t, NmbBuffer *, uint64_t, NmbBuffer *, uint64_t, uint32_t, uint32_t, NmbBuffer *, uint64_t) { return true; }
bool nmb_blit_copy_buffer(NmbEncoder *, NmbBuffer *, uint64_t, NmbBuffer *, uint64_t, uint64_t) { return true; }
bool nmb_blit_fill_buffer(NmbEncoder *, NmbBuffer *, uint64_t, uint64_t, uint8_t) { return true; }
bool nmb_blit_buffer_to_texture(NmbEncoder *, NmbBuffer *, uint64_t, uint64_t, uint64_t, const uint64_t[3], NmbTexture *, uint64_t, uint64_t, const uint64_t[3]) { return true; }
bool nmb_blit_texture_to_buffer(NmbEncoder *, NmbTexture *, uint64_t, uint64_t, const uint64_t[3], const uint64_t[3], NmbBuffer *, uint64_t, uint64_t, uint64_t) { return true; }
bool nmb_render_draw_indirect(NmbEncoder *, uint64_t, NmbBuffer *, uint64_t) { return true; }
bool nmb_render_draw_indexed_indirect(NmbEncoder *, uint64_t, uint64_t, NmbBuffer *, uint64_t, NmbBuffer *, uint64_t) { return true; }
bool nmb_blit_buffer_to_texture_options(NmbEncoder *, NmbBuffer *, uint64_t, uint64_t, uint64_t, const uint64_t[3], NmbTexture *, uint64_t, uint64_t, const uint64_t[3], uint64_t) { return true; }
bool nmb_blit_texture_to_buffer_options(NmbEncoder *, NmbTexture *, uint64_t, uint64_t, const uint64_t[3], const uint64_t[3], NmbBuffer *, uint64_t, uint64_t, uint64_t, uint64_t) { return true; }
bool nmb_blit_generate_mipmaps(NmbEncoder *, NmbTexture *) { return true; }
} // extern "C"

@interface NSObject (NBWave1PrivateQueries)
- (BOOL)supportsTexture2DMultisampleArray;
@end

#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); return 1; } } while (0)

static id<MTLTexture> makeTex(id<MTLDevice> dev, NSUInteger samples) {
    auto *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    d.sampleCount = samples;
    if (samples > 1) d.textureType = MTLTextureType2DMultisample;
    return [dev newTextureWithDescriptor:d];
}

int main() {
    @autoreleasepool {
        const bool single = !getenv("NATIVE_METAL_SINGLE_SAMPLE") || strcmp(getenv("NATIVE_METAL_SINGLE_SAMPLE"), "0") != 0;
        const bool honest = getenv("METAL2VULKAN_HONEST_SAMPLES") && strcmp(getenv("METAL2VULKAN_HONEST_SAMPLES"), "0") != 0;
        const bool macOn = mockMacFamily();
        const bool waitSurf = !getenv("METAL2VULKAN_WAIT_SCHED_SURFACE") || strcmp(getenv("METAL2VULKAN_WAIT_SCHED_SURFACE"), "0") != 0;

        id<MTLDevice> dev = native_bridge_metal_open("mock", "/tmp", 0x4d3438, onMissing);
        CHECK(dev != nil, "device open");
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil, "queue open");

        // 1. 3D-3 (GAP-3 + GAP-1): family, featureSet, honest-samples
        CHECK([dev supportsFamily:(MTLGPUFamily)2001] == macOn, "Mac1 family");
        CHECK([dev supportsFamily:(MTLGPUFamily)2002] == macOn, "Mac2 family");
        CHECK([dev supportsFamily:(MTLGPUFamily)3003] == macOn, "Common3 family");
        CHECK(![dev supportsFamily:(MTLGPUFamily)1004], "Apple4 withheld");
        for (NSUInteger fs : {10000u, 10001u, 10003u, 10004u, 10005u})
            CHECK([dev supportsFeatureSet:(MTLFeatureSet)fs] == macOn, "macOS feature set");
        CHECK([dev supportsFeatureSet:(MTLFeatureSet)10002] == YES, "ReadWriteTextureTier2 feature set");

        CHECK([dev supportsTextureSampleCount:1] == YES, "1x sample count");
        const bool expect4x = !(single && honest);
        CHECK([dev supportsTextureSampleCount:4] == expect4x, "4x sample count honesty");
        CHECK([(id)dev supportsTexture2DMultisampleArray] == expect4x, "2DMultisampleArray honesty");

        // 2. 3D-1: setDepthClipMode: forwarding + dedup + invalid refusal
        {
            id<MTLTexture> t = makeTex(dev, 1);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            auto *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = t;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            gDepthClipModes.clear();
            [enc setDepthClipMode:MTLDepthClipModeClip];   // deduped against zero-init Clip
            [enc setDepthClipMode:MTLDepthClipModeClamp];  // forwarded: 1
            [enc setDepthClipMode:MTLDepthClipModeClamp];  // deduped
            [enc setDepthClipMode:MTLDepthClipModeClip];   // forwarded: 0
            [enc endEncoding];
            [cb commit]; [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted, "depth clip CB completed");
            CHECK(gDepthClipModes.size() == 2 && gDepthClipModes[0] == 1 && gDepthClipModes[1] == 0,
                  "depth clip mode dedup + forwarding");
        }
        {
            id<MTLTexture> t = makeTex(dev, 1);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            auto *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = t;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            gDepthClipModes.clear();
            [enc setDepthClipMode:(MTLDepthClipMode)99]; // invalid: bypasses dedup, fails CB
            [enc endEncoding];
            [cb commit]; [cb waitUntilCompleted];
            CHECK(gDepthClipModes.size() == 1 && gDepthClipModes[0] == 99, "invalid depth clip forwarded");
            CHECK(cb.status == MTLCommandBufferStatusError, "invalid depth clip fails CB");
        }

        // 3. 3D-2 (GAP-2): StoreActionUnknown + setColorStoreAction:atIndex: (slot 0 + slot 1 with slot 0 nil!)
        {
            id<MTLTexture> src = makeTex(dev, 4), dst = makeTex(dev, 1);
            CHECK(src.sampleCount == (single ? 1u : 4u), "sampleCount matches single/msaa mode");

            // Case A: slot 1 (slot 0 nil!) + StoreActionUnknown -> setColorStoreAction:MultisampleResolve atIndex:1
            gColorStoreActions.clear(); gDepthStoreActions.clear(); gStencilStoreActions.clear();
            gBlitEncoders.store(0); gBlitCopies.store(0); gPassResolveTexNonNull.store(0);
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                auto *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                rp.colorAttachments[1].texture = src;
                rp.colorAttachments[1].resolveTexture = dst;
                rp.colorAttachments[1].loadAction = MTLLoadActionClear;
                rp.colorAttachments[1].storeAction = MTLStoreActionUnknown;
                id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
                [enc setColorStoreAction:MTLStoreActionMultisampleResolve atIndex:1];
                [enc setDepthStoreAction:MTLStoreActionDontCare];
                [enc setStencilStoreAction:MTLStoreActionDontCare];
                [enc setColorStoreActionOptions:MTLStoreActionOptionNone atIndex:1];
                [enc setDepthStoreActionOptions:MTLStoreActionOptionNone];
                [enc setStencilStoreActionOptions:MTLStoreActionOptionNone];
                [enc endEncoding];
                [cb commit]; [cb waitUntilCompleted];
                CHECK(cb.status == MTLCommandBufferStatusCompleted, "slot1 Unknown->Resolve completed");
            }
            CHECK(gColorStoreActions.size() == 1 && gColorStoreActions[0].first == 1, "slot1 store action index");
            CHECK(gDepthStoreActions.size() == 1 && gDepthStoreActions[0] == MTLStoreActionDontCare, "depth store action");
            CHECK(gStencilStoreActions.size() == 1 && gStencilStoreActions[0] == MTLStoreActionDontCare, "stencil store action");
            if (single) {
                CHECK(gColorStoreActions[0].second == MTLStoreActionStore, "single-sample translates resolve to Store");
                CHECK(gBlitEncoders.load() == 1 && gBlitCopies.load() == 1, "single-sample slot1 blit emitted");
                CHECK(gPassResolveTexNonNull.load() == 0, "single-sample pass has no Vulkan resolve_texture");
            } else {
                CHECK(gColorStoreActions[0].second == MTLStoreActionMultisampleResolve, "MSAA forwards raw MultisampleResolve");
                CHECK(gBlitEncoders.load() == 0 && gBlitCopies.load() == 0, "MSAA uses hardware resolve, 0 blits");
                CHECK(gPassResolveTexNonNull.load() == 1, "MSAA pass passes resolve_texture");
            }

            // Case B: slot 1 + StoreActionUnknown -> setColorStoreAction:DontCare atIndex:1 (cancels blit under single-sample!)
            gColorStoreActions.clear(); gBlitEncoders.store(0); gBlitCopies.store(0);
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                auto *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                rp.colorAttachments[1].texture = src;
                rp.colorAttachments[1].resolveTexture = dst;
                rp.colorAttachments[1].loadAction = MTLLoadActionClear;
                rp.colorAttachments[1].storeAction = MTLStoreActionUnknown;
                id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
                [enc setColorStoreAction:MTLStoreActionDontCare atIndex:1];
                [enc endEncoding];
                [cb commit]; [cb waitUntilCompleted];
            }
            CHECK(gColorStoreActions.size() == 1 && gColorStoreActions[0].first == 1 &&
                  gColorStoreActions[0].second == MTLStoreActionDontCare, "DontCare forwarded");
            CHECK(gBlitEncoders.load() == 0 && gBlitCopies.load() == 0, "DontCare suppresses blit encoder");
        }

        // 4. 3D-5 (GAP-5): waitUntilScheduled surface wait (non-WS, without deadlocking on blocked completedHandler)
        {
            IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)@{
                (id)kIOSurfaceWidth: @16, (id)kIOSurfaceHeight: @16,
                (id)kIOSurfaceBytesPerElement: @4, (id)kIOSurfaceBytesPerRow: @64,
                (id)kIOSurfacePixelFormat: @((uint32_t)0x42475241),
            });
            auto *sd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:16 height:16 mipmapped:NO];
            sd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            id<MTLTexture> surfTex = [dev newTextureWithDescriptor:sd iosurface:surf plane:0];
            CHECK(surfTex != nil, "IOSurface texture");

            auto entered = dispatch_semaphore_create(0), release = dispatch_semaphore_create(0);
            auto returned = dispatch_semaphore_create(0);
            gWaitCalls.store(0); gWaitScheduledCalls.store(0);

            id<MTLCommandBuffer> cb = [q commandBuffer];
            [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
                dispatch_semaphore_signal(entered);
                dispatch_semaphore_wait(release, dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC));
            }];
            auto *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = surfTex;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            [enc endEncoding];
            [cb commit];
            CHECK(dispatch_semaphore_wait(entered, dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC)) == 0, "completedHandler entered");
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
                [cb waitUntilScheduled];
                dispatch_semaphore_signal(returned);
            });
            const bool noDeadlock = dispatch_semaphore_wait(returned, dispatch_time(DISPATCH_TIME_NOW, 500 * NSEC_PER_MSEC)) == 0;
            dispatch_semaphore_signal(release);
            CHECK(noDeadlock, "waitUntilScheduled must NOT deadlock on blocked completedHandler");
            CHECK(gWaitScheduledCalls.load() == 1, "wait_scheduled called");
            const bool isWS = strcmp(getprogname(), "WindowServer") == 0;
            CHECK(gWaitCalls.load() == ((waitSurf && !isWS) ? 1u : 0u), "waitUntilScheduled surface GPU wait matches toggle + non-WS guard");
            [cb waitUntilCompleted];
            CFRelease(surf);
        }

        // 5. GAP-4 Tier 4A: intra-process MTLSharedEventHandle round-trip + dealloc weak invalidation
        CHECK(gMissingCalls.load() == 0, "zero missing calls before shared-event stale check");
        MTLSharedEventHandle *staleHandle = nil;
        @autoreleasepool {
            id<MTLSharedEvent> ev = [dev newSharedEvent];
            CHECK(ev != nil, "newSharedEvent");
            ev.label = @"m48-tier4a";
            ev.signaledValue = 42;
            MTLSharedEventHandle *h = [ev newSharedEventHandle];
            CHECK(h != nil, "newSharedEventHandle non-nil");
            CHECK([h.label isEqualToString:@"m48-tier4a"], "handle copied label");
            id<MTLSharedEvent> imp = [dev newSharedEventWithHandle:h];
            CHECK(imp == ev, "intra-process import returns exact NBSharedEvent");
            CHECK(imp.signaledValue == 42, "shared signaledValue matches");
            imp.signaledValue = 99;
            CHECK(ev.signaledValue == 99, "signaledValue mutation shared");
            CHECK(gMissingCalls.load() == 0, "intra-process handle has zero gMissing");
            staleHandle = h;
        }
        // Original event is now deallocated; stale handle must safely miss without UAF and log gMissing once.
        id<MTLSharedEvent> afterDealloc = [dev newSharedEventWithHandle:staleHandle];
        CHECK(afterDealloc == nil, "stale handle returns nil after owner dealloc");
        CHECK(gMissingCalls.load() == 1, "stale/foreign handle logs gMissing once");
        staleHandle = nil;

        // 6. P0-B1: surfaceBuffer registers live IOSurfaceGetSeed callback (raw no-copy does NOT),
        // and [NBTexture replaceRegion:] bumps kernel-global IOSurfaceGetSeed() strictly AFTER nmb_texture_replace().
        {
            const uint32_t regsBefore = gSeedSourceRegistrations.load();
            void *rawPages = nullptr;
            CHECK(posix_memalign(&rawPages, 4096, 4096) == 0 && rawPages != nullptr, "alloc raw pages");
            id<MTLBuffer> rawBuf = [dev newBufferWithBytesNoCopy:rawPages length:4096 options:MTLResourceStorageModeShared deallocator:^(void *p, NSUInteger){ free(p); }];
            CHECK(rawBuf != nil, "raw no-copy buffer");
            CHECK(gSeedSourceRegistrations.load() == regsBefore, "non-IOSurface no-copy buffer must NOT register seed source");

            IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)@{
                (id)kIOSurfaceWidth: @16, (id)kIOSurfaceHeight: @16,
                (id)kIOSurfaceBytesPerElement: @4, (id)kIOSurfaceBytesPerRow: @64,
                (id)kIOSurfacePixelFormat: @((uint32_t)0x42475241),
            });
            auto *sd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:16 height:16 mipmapped:NO];
            sd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
            id<MTLTexture> surfTex = [dev newTextureWithDescriptor:sd iosurface:surf plane:0];
            CHECK(surfTex != nil, "P0-B1 IOSurface texture");
            CHECK(gSeedSourceRegistrations.load() == regsBefore + 1 && gLastSeedFn != nullptr && gLastSeedCtx != nullptr,
                  "IOSurface buffer registered live seed callback");
            const uint32_t seedBefore = IOSurfaceGetSeed(surf);
            CHECK(gLastSeedFn(gLastSeedCtx) == seedBefore, "live seed callback returns exact IOSurfaceGetSeed");

            uint32_t px[16 * 16] = {};
            gReplaceCalls.store(0);
            gSeedDuringReplace.store(UINT32_MAX);
            [surfTex replaceRegion:MTLRegionMake2D(0, 0, 16, 16) mipmapLevel:0 withBytes:px bytesPerRow:64];
            const uint32_t seedAfter = IOSurfaceGetSeed(surf);
            CHECK(gReplaceCalls.load() == 1, "nmb_texture_replace called");
            CHECK(gSeedDuringReplace.load() == seedBefore, "IOSurface seed must NOT be bumped before copy completes");
            CHECK(seedAfter != seedBefore, "replaceRegion on IOSurface bumps kernel-global IOSurfaceGetSeed post-copy");
            CHECK(gLastSeedFn(gLastSeedCtx) == seedAfter, "live seed callback reflects post-replaceRegion seed");
            surfTex = nil;
            rawBuf = nil;
            CFRelease(surf);
        }

        std::printf("PASS: m48_wave1_host (single=%d honest=%d mac=%d waitSurf=%d)\n",
                    single, honest, macOn, waitSurf);
    }
    return 0;
}
