// SPDX-License-Identifier: MIT
// Deterministic ASan+UBSan host unit tests for M52 Chrome 158 Dawn Metal selectors in NativeBridgeMetalFrontend.mm:
//   - 3D-1: setDepthClipMode: forwarding + feDedup + invalid enum refusal
//   - 3D-2 (GAP-2): setColorStoreAction:atIndex: / setDepthStoreAction: / setStencilStoreAction:
//     + MTLStoreActionUnknown deferred SingleSampleCopy + S5 slot-index fix (slot 1 with slot 0 nil)
//   - 3D-3 (GAP-3 + GAP-1): supportsFeatureSet:10000..10005 + honestSamplesEnabled override
//   - 3D-5 (GAP-5): waitUntilScheduled GPU completion wait for non-WS IOSurface CBs without blocking on _handlers
//   - GAP-4 Tier 4A: intra-process MTLSharedEventHandle export/import + dealloc weak invalidation
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurfaceRef.h>
#import <objc/message.h>
#import <objc/runtime.h>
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
struct NmbFence { int dummy; };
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

struct BlitOptCall { bool b2t; uint64_t offset, row, img, slice, level, opt; uint64_t w, h, d; };
static std::vector<BlitOptCall> gBlitOptCalls;
struct IndirectCall { bool indexed; uint64_t prim, idxType, idxOff, indOff; };
static std::vector<IndirectCall> gIndirectCalls;
struct BarrierCall { uint64_t after, before; };
static std::vector<BarrierCall> gBarrierCalls;
struct TexBindCall { uint32_t stage, idx; bool nonNull; };
static std::vector<TexBindCall> gTexBinds;
static std::vector<uint64_t> gComputeDispatchTypes;
static std::vector<uint64_t> gQueueMaxCounts;
static std::atomic<uint32_t> gQueueDefaultCount{0};
static std::atomic<uint32_t> gFenceUpdates{0}, gFenceWaits{0}, gMissingSelectors{0};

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
    gMissingSelectors.fetch_add(1);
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
NmbDevice *nmb_device_open_with_worker_start(const char *loader, const char *cache, void (*)(void)) {
    return nmb_device_open(loader, cache);
}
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
NmbQueue *nmb_queue_new(NmbDevice *) { gQueueDefaultCount.fetch_add(1); return new NmbQueue{1}; }
NmbQueue *nmb_queue_new_with_max_command_buffer_count(NmbDevice *, size_t count) { std::lock_guard<std::mutex> lock(gRecLock); gQueueMaxCounts.push_back(count); return new NmbQueue{1}; }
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
bool nmb_encoder_set_texture(NmbEncoder *, uint32_t stage, NmbTexture *t, uint32_t idx) { std::lock_guard<std::mutex> lock(gRecLock); gTexBinds.push_back({stage, idx, t != nullptr}); return true; }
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
NmbFence *nmb_fence_new(NmbDevice *) { return new NmbFence{1}; }
void nmb_fence_release(NmbFence *f) { delete f; }
bool nmb_encoder_update_fence(NmbEncoder *, NmbFence *, uint64_t) { gFenceUpdates.fetch_add(1); return true; }
bool nmb_encoder_wait_fence(NmbEncoder *, NmbFence *, uint64_t) { gFenceWaits.fetch_add(1); return true; }
NmbEncoder *nmb_compute_encoder_new(NmbCommandBuffer *) { return nullptr; }
NmbEncoder *nmb_compute_encoder_with_dispatch(NmbCommandBuffer *cb, uint64_t dt) { std::lock_guard<std::mutex> lock(gRecLock); gComputeDispatchTypes.push_back(dt); return new NmbEncoder{cb, false}; }
bool nmb_encoder_use_resource(NmbEncoder *, const NmbBuffer *, const NmbTexture *, uint64_t, uint64_t) { return true; }
bool nmb_encoder_use_heap(NmbEncoder *, const NmbCommandBuffer *, const NmbHeap *, uint64_t) { return true; }
bool nmb_heap_hold(const NmbHeap *) { return true; }
void nmb_heap_unhold(const NmbHeap *) {}
bool nmb_encoder_memory_barrier(NmbEncoder *, uint64_t after, uint64_t before) { std::lock_guard<std::mutex> lock(gRecLock); gBarrierCalls.push_back({after, before}); return true; }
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
bool nmb_render_draw_indirect(NmbEncoder *, uint64_t prim, NmbBuffer *, uint64_t indOff) { std::lock_guard<std::mutex> lock(gRecLock); gIndirectCalls.push_back({false, prim, 0, 0, indOff}); return true; }
bool nmb_render_draw_indexed_indirect(NmbEncoder *, uint64_t prim, uint64_t idxType, NmbBuffer *, uint64_t idxOff, NmbBuffer *, uint64_t indOff) { std::lock_guard<std::mutex> lock(gRecLock); gIndirectCalls.push_back({true, prim, idxType, idxOff, indOff}); return true; }
bool nmb_blit_buffer_to_texture_options(NmbEncoder *, NmbBuffer *, uint64_t off, uint64_t row, uint64_t img, const uint64_t sz[3], NmbTexture *, uint64_t sl, uint64_t lv, const uint64_t[3], uint64_t opt) { if (opt > 2) { gLastErr = "unsupported blit option"; return false; } std::lock_guard<std::mutex> lock(gRecLock); gBlitOptCalls.push_back({true, off, row, img, sl, lv, opt, sz[0], sz[1], sz[2]}); return true; }
bool nmb_blit_texture_to_buffer_options(NmbEncoder *, NmbTexture *, uint64_t sl, uint64_t lv, const uint64_t[3], const uint64_t sz[3], NmbBuffer *, uint64_t off, uint64_t row, uint64_t img, uint64_t opt) { if (opt > 2) { gLastErr = "unsupported blit option"; return false; } std::lock_guard<std::mutex> lock(gRecLock); gBlitOptCalls.push_back({false, off, row, img, sl, lv, opt, sz[0], sz[1], sz[2]}); return true; }
bool nmb_blit_generate_mipmaps(NmbEncoder *, NmbTexture *) { return true; }
} // extern "C"


#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); return 1; } } while (0)


int main() {
    @autoreleasepool {
        setenv("NATIVE_METAL_INLINE", "1", 1);
        id<MTLDevice> dev = native_bridge_metal_open("fake-vulkan", "/tmp", 0x5143, onMissing);
        CHECK(dev != nil, "device opened");

        SEL sparse = sel_registerName("supportsPlacementSparse");
        CHECK([dev respondsToSelector:sparse], "placement sparse query exists");
        CHECK(!((BOOL (*)(id, SEL))objc_msgSend)(dev, sparse), "placement sparse is unsupported");
        for (NSUInteger point = 0; point != 5; ++point)
            CHECK(![dev supportsCounterSampling:(MTLCounterSamplingPoint)point], "counter sampling is unsupported");
        Method family = class_getInstanceMethod(object_getClass(dev), @selector(supportsFamily:));
        CHECK(family && strcmp(method_getTypeEncoding(family), "B24@0:8q16") == 0, "family argument uses signed encoding");

        // 1. NBDevice: newCommandQueueWithDescriptor:
        CHECK([dev respondsToSelector:@selector(newCommandQueueWithDescriptor:)], "respondsTo newCommandQueueWithDescriptor:");
        MTLCommandQueueDescriptor *qd = [MTLCommandQueueDescriptor new];
        qd.maxCommandBufferCount = 32;
        id<MTLCommandQueue> q1 = [dev newCommandQueueWithDescriptor:qd];
        CHECK(q1 != nil, "queue with descriptor maxCommandBufferCount=32");
        CHECK(gQueueMaxCounts.size() == 1 && gQueueMaxCounts[0] == 32, "forwarded maxCommandBufferCount=32");
        qd.maxCommandBufferCount = 0;
        const uint32_t defBefore = gQueueDefaultCount.load();
        id<MTLCommandQueue> q2 = [dev newCommandQueueWithDescriptor:qd];
        MTLCommandQueueDescriptor *nilQd = nil;
        id<MTLCommandQueue> q3 = [dev newCommandQueueWithDescriptor:nilQd];
        CHECK(q2 != nil && q3 != nil && gQueueDefaultCount.load() == defBefore + 2, "0/nil descriptor falls back to default queue");

        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
        id<MTLTexture> tex2 = [dev newTextureWithDescriptor:td];
        id<MTLBuffer> buf = [dev newBufferWithLength:65536 options:MTLResourceStorageModeShared];
        id<MTLBuffer> idxBuf = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        id<MTLBuffer> indBuf = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        id<MTLFence> fence = [dev newFence];
        CHECK(tex && tex2 && buf && idxBuf && indBuf && fence, "resources created");

        // 2. NBCommandBuffer: blitCommandEncoderWithDescriptor: & computeCommandEncoderWithDescriptor:
        id<MTLCommandBuffer> cb = [q1 commandBuffer];
        CHECK([cb respondsToSelector:@selector(blitCommandEncoderWithDescriptor:)], "respondsTo blitCommandEncoderWithDescriptor:");
        CHECK([cb respondsToSelector:@selector(computeCommandEncoderWithDescriptor:)], "respondsTo computeCommandEncoderWithDescriptor:");

        MTLBlitPassDescriptor *bpd = [MTLBlitPassDescriptor blitPassDescriptor];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoderWithDescriptor:bpd];
        CHECK(blit != nil, "blitCommandEncoderWithDescriptor: returned encoder");

        // 3. NBBlitEncoder: 10-arg options: overloads, 9-arg delegation, fences, UMA no-ops
        CHECK([blit respondsToSelector:@selector(copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:options:)], "respondsTo copyFromBuffer:...options:");
        CHECK([blit respondsToSelector:@selector(copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:options:)], "respondsTo copyFromTexture:...options:");
        CHECK([blit respondsToSelector:@selector(updateFence:)], "NBBlitEncoder respondsTo updateFence:");
        CHECK([blit respondsToSelector:@selector(waitForFence:)], "NBBlitEncoder respondsTo waitForFence:");
        CHECK([blit respondsToSelector:@selector(synchronizeTexture:slice:level:)], "respondsTo synchronizeTexture:slice:level:");
        CHECK([blit respondsToSelector:@selector(optimizeContentsForGPUAccess:)], "respondsTo optimizeContentsForGPUAccess:");
        CHECK([blit respondsToSelector:@selector(optimizeContentsForCPUAccess:slice:level:)], "respondsTo optimizeContentsForCPUAccess:slice:level:");

        [blit copyFromBuffer:buf sourceOffset:16 sourceBytesPerRow:256 sourceBytesPerImage:16384
                  sourceSize:MTLSizeMake(64, 64, 1) toTexture:tex destinationSlice:0 destinationLevel:0
           destinationOrigin:MTLOriginMake(0, 0, 0) options:MTLBlitOptionNone];
        [blit copyFromBuffer:buf sourceOffset:32 sourceBytesPerRow:256 sourceBytesPerImage:16384
                  sourceSize:MTLSizeMake(32, 32, 1) toTexture:tex destinationSlice:0 destinationLevel:0
           destinationOrigin:MTLOriginMake(0, 0, 0) options:MTLBlitOptionDepthFromDepthStencil];
        [blit copyFromBuffer:buf sourceOffset:48 sourceBytesPerRow:64 sourceBytesPerImage:2048
                  sourceSize:MTLSizeMake(16, 16, 1) toTexture:tex destinationSlice:0 destinationLevel:0
           destinationOrigin:MTLOriginMake(0, 0, 0) options:MTLBlitOptionStencilFromDepthStencil];
        [blit copyFromBuffer:buf sourceOffset:64 sourceBytesPerRow:256 sourceBytesPerImage:16384
                  sourceSize:MTLSizeMake(8, 8, 1) toTexture:tex destinationSlice:0 destinationLevel:0
           destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit copyFromTexture:tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(16, 16, 1) toBuffer:buf destinationOffset:128
         destinationBytesPerRow:64 destinationBytesPerImage:1024 options:MTLBlitOptionDepthFromDepthStencil];
        [blit copyFromTexture:tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(8, 8, 1) toBuffer:buf destinationOffset:256
         destinationBytesPerRow:32 destinationBytesPerImage:256];
        [blit updateFence:fence];
        [blit waitForFence:fence];
        [blit synchronizeTexture:tex slice:0 level:0];
        [blit optimizeContentsForGPUAccess:tex];
        [blit optimizeContentsForGPUAccess:tex slice:0 level:0];
        [blit optimizeContentsForCPUAccess:tex];
        [blit optimizeContentsForCPUAccess:tex slice:0 level:0];
        [blit endEncoding];

        CHECK(gBlitOptCalls.size() == 6, "6 blit option calls recorded");
        CHECK(gBlitOptCalls[0].b2t && gBlitOptCalls[0].opt == 0 && gBlitOptCalls[0].offset == 16 && gBlitOptCalls[0].w == 64, "b2t None");
        CHECK(gBlitOptCalls[1].b2t && gBlitOptCalls[1].opt == 1 && gBlitOptCalls[1].offset == 32, "b2t Depth");
        CHECK(gBlitOptCalls[2].b2t && gBlitOptCalls[2].opt == 2 && gBlitOptCalls[2].offset == 48, "b2t Stencil");
        CHECK(gBlitOptCalls[3].b2t && gBlitOptCalls[3].opt == 0 && gBlitOptCalls[3].offset == 64, "9-arg b2t delegates with None");
        CHECK(!gBlitOptCalls[4].b2t && gBlitOptCalls[4].opt == 1 && gBlitOptCalls[4].offset == 128, "t2b Depth");
        CHECK(!gBlitOptCalls[5].b2t && gBlitOptCalls[5].opt == 0 && gBlitOptCalls[5].offset == 256, "9-arg t2b delegates with None");
        CHECK(gFenceUpdates.load() == 1 && gFenceWaits.load() == 1, "NBBlitEncoder fence update/wait forwarded");

        // Compute pass descriptor (Concurrent & nil -> Serial)
        MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
        cpd.dispatchType = MTLDispatchTypeConcurrent;
        id<MTLComputeCommandEncoder> comp1 = [cb computeCommandEncoderWithDescriptor:cpd];
        CHECK(comp1 != nil, "computeCommandEncoderWithDescriptor: Concurrent");
        [comp1 endEncoding];
        MTLComputePassDescriptor *nilCpd = nil;
        id<MTLComputeCommandEncoder> comp2 = [cb computeCommandEncoderWithDescriptor:nilCpd];
        CHECK(comp2 != nil, "computeCommandEncoderWithDescriptor: nil -> Serial");
        [comp2 endEncoding];
        CHECK(gComputeDispatchTypes.size() == 2 && gComputeDispatchTypes[0] == MTLDispatchTypeConcurrent && gComputeDispatchTypes[1] == MTLDispatchTypeSerial, "compute dispatchType forwarded");

        // 4. NBRenderEncoder: setVertexTextures:withRange:, textureBarrier, drawPrimitives:indirectBuffer:, drawIndexedPrimitives:...indirectBuffer:
        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = tex;
        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> ren = [cb renderCommandEncoderWithDescriptor:rpd];
        CHECK(ren != nil, "render encoder created");
        CHECK([ren respondsToSelector:@selector(setVertexTextures:withRange:)], "respondsTo setVertexTextures:withRange:");
        CHECK([ren respondsToSelector:@selector(textureBarrier)], "respondsTo textureBarrier");
        CHECK([ren respondsToSelector:@selector(drawPrimitives:indirectBuffer:indirectBufferOffset:)], "respondsTo drawPrimitives:indirectBuffer:");
        CHECK([ren respondsToSelector:@selector(drawIndexedPrimitives:indexType:indexBuffer:indexBufferOffset:indirectBuffer:indirectBufferOffset:)], "respondsTo drawIndexedPrimitives:indirectBuffer:");

        id<MTLTexture> vtex[2] = {tex, tex2};
        [ren setVertexTextures:vtex withRange:NSMakeRange(3, 2)];
        [ren textureBarrier];
        [ren drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:indBuf indirectBufferOffset:64];
        [ren drawIndexedPrimitives:MTLPrimitiveTypeTriangleStrip indexType:MTLIndexTypeUInt32
                       indexBuffer:idxBuf indexBufferOffset:128 indirectBuffer:indBuf indirectBufferOffset:256];
        [ren endEncoding];

        CHECK(gTexBinds.size() == 2 && gTexBinds[0].stage == 1 && gTexBinds[0].idx == 3 && gTexBinds[0].nonNull &&
              gTexBinds[1].stage == 1 && gTexBinds[1].idx == 4 && gTexBinds[1].nonNull, "setVertexTextures:withRange: stage=1 indices 3,4");
        CHECK(gBarrierCalls.size() == 1 && gBarrierCalls[0].after == MTLRenderStageFragment && gBarrierCalls[0].before == MTLRenderStageFragment, "textureBarrier -> fragment->fragment barrier");
        CHECK(gIndirectCalls.size() == 2, "2 indirect draws recorded");
        CHECK(!gIndirectCalls[0].indexed && gIndirectCalls[0].prim == MTLPrimitiveTypeTriangle && gIndirectCalls[0].indOff == 64, "drawPrimitives:indirectBuffer:");
        CHECK(gIndirectCalls[1].indexed && gIndirectCalls[1].prim == MTLPrimitiveTypeTriangleStrip && gIndirectCalls[1].idxType == MTLIndexTypeUInt32 &&
              gIndirectCalls[1].idxOff == 128 && gIndirectCalls[1].indOff == 256, "drawIndexedPrimitives:indirectBuffer:");

        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted, "valid CB completed cleanly");

        // 5. Negative refusal checks + QQ ANGLE sync contract (scheduled handlers MUST fire before completed handlers even on error)
        id<MTLCommandBuffer> cbBad1 = [q1 commandBuffer];
        std::atomic<int> badSchedOrder{0}, badCompOrder{0}, badSeq{0};
        auto *pSched = &badSchedOrder;
        auto *pComp = &badCompOrder;
        auto *pSeq = &badSeq;
        [cbBad1 addScheduledHandler:^(id<MTLCommandBuffer> c) {
            (void)c;
            pSched->store(pSeq->fetch_add(1) + 1);
        }];
        [cbBad1 addCompletedHandler:^(id<MTLCommandBuffer> c) {
            (void)c;
            pComp->store(pSeq->fetch_add(1) + 1);
        }];
        id<MTLBlitCommandEncoder> bBad = [cbBad1 blitCommandEncoder];
        [bBad copyFromBuffer:buf sourceOffset:0 sourceBytesPerRow:64 sourceBytesPerImage:64
                  sourceSize:MTLSizeMake(4, 4, 1) toTexture:tex destinationSlice:0 destinationLevel:0
           destinationOrigin:MTLOriginMake(0, 0, 0) options:(MTLBlitOption)3];
        [bBad endEncoding];
        [cbBad1 commit];
        [cbBad1 waitUntilScheduled];
        [cbBad1 waitUntilCompleted];
        CHECK(cbBad1.status == MTLCommandBufferStatusError, "invalid blit option bitmask refused");
        CHECK(badSchedOrder.load() == 1 && badCompOrder.load() == 2, "failed CB delivered scheduled handler strictly before completed handler");

        // Late handlers registered after error completion must also fire without hanging
        dispatch_semaphore_t lateSchedSem = dispatch_semaphore_create(0);
        dispatch_semaphore_t lateCompSem = dispatch_semaphore_create(0);
        [cbBad1 addScheduledHandler:^(id<MTLCommandBuffer> c) { (void)c; dispatch_semaphore_signal(lateSchedSem); }];
        [cbBad1 addCompletedHandler:^(id<MTLCommandBuffer> c) { (void)c; dispatch_semaphore_signal(lateCompSem); }];
        CHECK(dispatch_semaphore_wait(lateSchedSem, dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC)) == 0, "late scheduled handler fired after error CB");
        CHECK(dispatch_semaphore_wait(lateCompSem, dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC)) == 0, "late completed handler fired after error CB");

        // NBTexture parentRelativeLevel / parentRelativeSlice on texture view
        MTLTextureDescriptor *tdMip = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:YES];
        tdMip.textureType = MTLTextureType2DArray;
        tdMip.arrayLength = 4;
        tdMip.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> texArr = [dev newTextureWithDescriptor:tdMip];
        CHECK(texArr != nil, "mip array texture created");
        id<MTLTexture> texView = [texArr newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           textureType:MTLTextureType2D
                                                                levels:NSMakeRange(2, 1)
                                                                slices:NSMakeRange(3, 1)];
        CHECK(texView != nil, "texture view created");
        CHECK(texView.parentRelativeLevel == 2 && texView.parentRelativeSlice == 3, "NBTexture parentRelativeLevel/Slice match view range");

        id<MTLCommandBuffer> cbBad2 = [q1 commandBuffer];
        id<MTLRenderCommandEncoder> rBad = [cbBad2 renderCommandEncoderWithDescriptor:rpd];
        const id<MTLTexture> __unsafe_unretained *nilVtex = nullptr;
        [rBad setVertexTextures:nilVtex withRange:NSMakeRange(0, 1)];
        [rBad drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:(id<MTLBuffer>)[NSObject new] indirectBufferOffset:0];
        [rBad endEncoding];
        [cbBad2 commit];
        [cbBad2 waitUntilCompleted];
        CHECK(cbBad2.status == MTLCommandBufferStatusError, "nil vertex textures / foreign indirect buffer refused");

        CHECK(gMissingSelectors.load() == 0, "ZERO missing selector callbacks across all Dawn Metal selectors!");
        std::printf("PASS: dawn_metal_selectors_host (blit options 6/6, fences, pass/queue descriptors, vertex textures, textureBarrier, indirect draws, refusals, missing=0)\n");
    }
    return 0;
}
