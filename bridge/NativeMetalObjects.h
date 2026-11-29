/* SPDX-License-Identifier: MIT */
/* C ABI of the bridge's Metal objects (NativeMetalObjects.rs): the metal2vulkan runtime's device, resources, states, queues, command buffers
 * and encoders as opaque handles, for the Objective-C frontend (NativeBridgeMetalFrontend.mm). Enumerations and option words are Metal's raw
 * values. A call that fails returns 0/NULL and leaves its reason in nmb_last_error() (per thread). Every handle is released once with its
 * release call; an encoder is released by its end call (or by nmb_encoder_discard when it is never ended). */
#ifndef NATIVE_METAL_OBJECTS_H
#define NATIVE_METAL_OBJECTS_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct NmbDevice NmbDevice;
typedef struct NmbBuffer NmbBuffer;
typedef struct NmbHeap NmbHeap;
typedef struct NmbTexture NmbTexture;
typedef struct NmbLibrary NmbLibrary;
typedef struct NmbFunction NmbFunction;
typedef struct NmbArgumentEncoder NmbArgumentEncoder;
typedef struct NmbComputePipeline NmbComputePipeline;
typedef struct NmbRenderPipeline NmbRenderPipeline;
typedef struct NmbSampler NmbSampler;
typedef struct NmbDepthStencil NmbDepthStencil;
typedef struct NmbQueue NmbQueue;
typedef struct NmbCommandBuffer NmbCommandBuffer;
typedef struct NmbEncoder NmbEncoder;
typedef struct NmbEvent NmbEvent;
typedef struct NmbFence NmbFence;

const char *nmb_last_error(void);
/* The bridge's embedded AIR fixtures: the runtime's own runtime_examples and kernel_function_constant_gate_fold. */
const void *nmb_fixture_air(size_t *length);
// The GPU scanout's half-float conversion kernel as AIR bitcode (GpuScanoutPresenter.h).
const void *nmb_scanout_convert_air(size_t *length);
const void *nmb_function_constant_air(size_t *length);

/* loader: a library exporting vkGetInstanceProcAddr (Turnip on the tablet). cache: a writable directory for translated shaders. */
NmbDevice *nmb_device_open(const char *loader, const char *cache);
void nmb_device_release(NmbDevice *);
size_t nmb_device_name(const NmbDevice *, char *out, size_t size);
uint64_t nmb_device_max_buffer_length(const NmbDevice *);
// Pipeline makings (count, total us, longest us, waited us, failed), sink messages (info, warning+), shader cache hits/misses/writes.
bool nmb_device_work_stats(const NmbDevice *, uint64_t out[10]);
/* The shader cache's full counts in 24 words: hits, misses, function hits and misses, driver data found and unchanged, render pipeline hits and misses,
 * rejected, read failures, writes, writes queued, writes on a calling thread, bytes written, queued hits, write failures, evictions, driver cache loads,
 * driver pipeline hits, driver pipeline misses, driver saves, truncated driver data, mismatched driver data, then one spare zero. */
bool nmb_device_shader_cache_detail(const NmbDevice *, uint64_t out[24]);
/* The read-only system cache layer of the device opened after this call: the directory at root, read only where it, every directory
 * on the way to an entry and the entry are owned by one of the count user ids and not writable by group or others, never through a
 * link. A device asks its own cache directory first and the layer for what that lacks. False with nmb_last_error where the directory
 * fails the test (no layer then); a null root names none. */
bool nmb_system_cache_open(const char *root, const uint32_t *owners, size_t count);
/* The cache directory of the device opened after this call makes its directories and entries readable by everyone (0755, 0644):
 * the process that fills the system layer through its own directory. */
void nmb_cache_readable_by_all(bool on);
/* Entries read from the system layer and accepted, entries whose contents were refused, levels refused for kind, owner or mode,
 * bytes of the accepted entries. False without a layer. */
bool nmb_system_cache_counts(uint64_t out[4]);
/* A file under the system layer by the layer's rules, at most limit bytes: a malloc block the caller frees, or null. The caller
 * checks the contents and reports its verdict. */
uint8_t *nmb_system_cache_read(const char *relative, uint64_t limit, size_t *length);
void nmb_system_cache_verdict(bool accepted, uint64_t bytes);
/* The translator source the runtime was built from, which keys the shader cache (build-native-metal-bridge.py). */
const char *nmb_runtime_build(void);
// Linear images made/refused/refused again, shadowed textures, shadow copies, texels copied back, linear passes in place/through copies.
bool nmb_device_texture_counts(const NmbDevice *, uint64_t out[8]);
// Records warmed, failed and unread, driver bytes the warm pass added; scheduler passes and batches submitted on the committing thread;
// render log waits, and encoder ends the lowering thread lowered.
bool nmb_device_flow_counts(const NmbDevice *, uint64_t out[8]);
// Grouped submissions/batches, command pools made/reused, linear passes in place/through copies, region pipelines evicted;
// commit calls and microseconds in total/lowering/recording/pipeline wait/lock wait/scheduler pass/submission.
bool nmb_device_fast_path_counts(const NmbDevice *, uint64_t out[15]);
// Passes begun as instances, split inline; instance splits for a barrier, tile memory, a memoryless write, a pending pipeline; stand-ins
// made and their bytes; stand-in copies made and those made at draws.
bool nmb_device_pass_counts(const NmbDevice *, uint64_t out[10]);
// Bytes of pooled blocks live and placed in them, empty kept, dedicated, host imports; bytes allocated so far; pooled and dedicated
// blocks live; GPU pool blocks made and released.
bool nmb_device_memory_counts(const NmbDevice *, uint64_t out[10]);
// Runtime v2: overlapping counters, sampled independently; available only with SHENG_DIAG=1.
typedef struct NmbRuntimeMemory {
 uint64_t version;
 uint64_t sample_ns;
 uint64_t shared_allocation_bytes;
 uint64_t private_allocation_bytes;
 uint64_t shared_placed_bytes;
 uint64_t private_placed_bytes;
 uint64_t shared_idle_bytes;
 uint64_t private_idle_bytes;
 uint64_t shared_reserve_bytes;
 uint64_t private_reserve_bytes;
 uint64_t shared_idle_age_ns;
 uint64_t private_idle_age_ns;
 uint64_t import_bytes;
 uint64_t export_bytes;
 uint64_t surface_import_bytes;
 uint64_t imports;
 uint64_t command_buffers;
 uint64_t releases_waiting;
 uint64_t allocations_freed;
 uint64_t texture_block_bytes;
 uint64_t texture_block_held_bytes;
 uint64_t shared_buffer_bytes;
 uint64_t private_buffer_bytes;
} NmbRuntimeMemory;
bool nmb_device_runtime_memory(const NmbDevice *, NmbRuntimeMemory *out);

// Live blocks of the runtime's own device memory: seven size classes each (at most 16, 32, 40, 48, 56, 64 MiB,
// larger) of pooled blocks with a placement [0], pooled blocks kept empty [7], spare image blocks [14], dedicated blocks of an image
// [21] and of a buffer [28]; bytes of the spare blocks [35] and of the dedicated blocks of images [36] and buffers [37]; lazily
// allocated blocks with a placement [38] and kept without one [42], each as blocks, bytes, blocks the driver committed, bytes it
// committed; buffers' own imported pages as blocks and bytes [46].
bool nmb_device_memory_kinds(const NmbDevice *, uint64_t out[48]);
// VkPipelines the pipeline states' variants made, of them made at a state's creation and how many of those a draw or dispatch took,
// those made at a draw or dispatch by a host step; nanoseconds inside the driver's graphics and compute pipeline makings; functions
// translated and shader modules made.
bool nmb_device_pipeline_counts(const NmbDevice *, uint64_t out[8]);
/* The runtime's command buffer stages from sequence from on (bridge patch 0022): 24-byte records {u64 uptime ns, u64 id, u32 sequence,
 * u16 stage, u16 arg}; returns how many, *next the sequence to ask for next. */
size_t nmb_stage_ring_read(uint64_t from, void *out, size_t max, uint64_t *next);
/* Frees the runtime's spare dedicated blocks and kept empty pooled blocks (memory pressure); returns how many went. */
size_t nmb_device_release_kept_memory(const NmbDevice *);
/* Purgeable memory (NativeMetalPurge.rs). A buffer or texture the device made of its own memory, or a heap, whose state is Volatile or
 * Empty is discarded while nothing uses it: no command buffer that named it is recording or in flight (the holds below), nothing made
 * of it lives (a view, a texture over it, a resource placed in it), neither its CPU pointer nor its GPU address was handed out, and no
 * call is inside it. Its handle stays valid: NonVolatile places it again and answers Empty, and any other use of it places it again
 * with zeroed memory. NATIVE_METAL_PURGE=0 in the environment when the device opens discards nothing.
 * nmb_device_purge: cause 0 (memory pressure) discards every such resource, cause 1 (age) those idle for idle_ms; the bytes discarded.
 * nmb_device_purge_pending: the resources a later call may still discard. nmb_purge_age_ms: the age to pass (the runtime's spare
 * block age). nmb_device_purge_counts, sixteen words: resources and bytes discarded by pressure, then by age; resources and bytes
 * placed again by a NonVolatile request, then by another use; Empty answers for discarded contents; bytes discarded now; bytes that
 * became Volatile or Empty so far and those of them never discardable (pointer or address handed out); the bytes the last call left
 * because they were in use, tied to what was made of them, or not idle long enough; placements again that failed. */
uint64_t nmb_device_purge(const NmbDevice *, uint32_t cause, uint64_t idle_ms);
uint64_t nmb_device_purge_pending(const NmbDevice *);
uint64_t nmb_purge_age_ms(void);
bool nmb_device_purge_counts(const NmbDevice *, uint64_t out[16]);
// Call stacks that allocated device memory of 4 MiB or more, most bytes first: records of twelve words (bytes, allocations, ten return
// addresses); returns how many were written, at most max.
size_t nmb_allocation_sites(uint64_t *out, size_t max);
// No-copy ranges checked, and those whose pages had changed since a buffer was last made over them (reported to the runtime as remapped).
bool nmb_no_copy_remaps(uint64_t out[2]);
/* Artifact lookups and driver pipeline records are separate cache layers. */
struct NmbShaderCacheStats {
    uint64_t hits, misses, rejected, read_failures, writes, write_failures, evictions;
    uint64_t driver_loads, driver_hits, driver_misses, driver_saves, driver_truncated, driver_mismatched, driver_unchanged;
};
bool nmb_device_shader_cache_stats(const NmbDevice *, struct NmbShaderCacheStats *);
size_t nmb_last_warning(char *out, size_t size);
bool nmb_device_max_threads_per_threadgroup(const NmbDevice *, uint64_t out[3]);
/* Device queries the runtime answers by Metal selector: Apple's private counts and flags where the device has an answer of its own,
 * and the public queries. A selector's kind says its result and argument. */
enum {NMB_ANSWER_COUNT = 0, NMB_ANSWER_FLAG = 1, NMB_ANSWER_COUNT_ARG = 2, NMB_ANSWER_FLAG_ARG = 3};
const char *nmb_device_answer_selector(size_t index, uint32_t *kind /* NMB_ANSWER_* */); /* NULL past the last */
bool nmb_device_answer(const NmbDevice *, const char *selector, uint64_t arg, uint64_t *out); /* false: no answer, nmb_last_error says why */
size_t nmb_device_vendor_name(const NmbDevice *, char *out, size_t size);
size_t nmb_device_family_waivers(const NmbDevice *, char *out, size_t size); /* the target families' rows not met, one family per line */
uint64_t nmb_device_linear_bytes_per_row(const NmbDevice *, uint64_t format, uint64_t width); /* 0: refused */

typedef struct NmbBinaryArchive NmbBinaryArchive;
NmbBinaryArchive *nmb_binary_archive_new(NmbDevice *, const char *path /* NULL: empty */);
void nmb_binary_archive_release(NmbBinaryArchive *);
bool nmb_binary_archive_serialize(NmbBinaryArchive *, const char *path);

NmbBuffer *nmb_buffer_new(NmbDevice *, uint64_t length, uint64_t options, const void *bytes /* NULL: zeroed */);
/* Wraps page-aligned memory the caller keeps mapped until the buffer is released (an IOSurface's base, host pages). */
NmbBuffer *nmb_buffer_new_no_copy(NmbDevice *, void *pointer, uint64_t length, uint64_t options);
/* The same with Metal's deallocator: release(context, pointer, length) runs once, on any thread, when the pages' import is freed (the last
 * buffer and every command buffer using them are gone). A refused call (NULL) never runs it. */
NmbBuffer *nmb_buffer_new_no_copy_releasing(NmbDevice *, void *pointer, uint64_t length, uint64_t options,
                                            void (*release)(void *context, void *pointer, uint64_t length), void *context);
void nmb_buffer_release(NmbBuffer *);
/* The CPU pointer and the GPU address are the buffer's for its life: once either is handed out the buffer is never discarded. */
void *nmb_buffer_contents(const NmbBuffer *);
uint64_t nmb_buffer_length(const NmbBuffer *);
uint64_t nmb_buffer_gpu_address(const NmbBuffer *);
/* A command buffer names the resource from the hold until the unhold (its completion, or its release without a commit): the
 * resource is not discarded meanwhile. The hold comes before the command that names the resource is encoded. It answers true where
 * the resource is discarded at that moment: its caller names it without having set it NonVolatile first, and the command will find
 * it placed again, emptied. */
bool nmb_buffer_hold(const NmbBuffer *);
void nmb_buffer_unhold(const NmbBuffer *);

struct NmbTextureDescriptor {
    uint64_t type, format, width, height, depth, levels, samples, array_length, usage, options;
    uint64_t rotation, framebuffer_only, is_drawable;
    uint64_t swizzle; /* RGBA bytes, bit 32 marks an explicit value; zero means identity */
    uint64_t allow_gpu_optimized_contents;
};
/* Heaps: type 0 automatic / 1 placement; offset UINT64_MAX asks an automatic heap to place the resource. */
NmbHeap *nmb_heap_new(NmbDevice *, uint64_t type, uint64_t size, uint64_t options);
void nmb_heap_release(NmbHeap *);
uint64_t nmb_heap_size(const NmbHeap *);
uint64_t nmb_heap_used_size(const NmbHeap *);
uint64_t nmb_heap_allocated_size(const NmbHeap *);
uint64_t nmb_heap_max_available_size(const NmbHeap *, uint64_t alignment);
uint64_t nmb_heap_set_purgeable_state(const NmbHeap *, uint64_t state);
NmbBuffer *nmb_heap_new_buffer(const NmbHeap *, uint64_t length, uint64_t options, uint64_t offset);
NmbTexture *nmb_heap_new_texture(const NmbHeap *, const struct NmbTextureDescriptor *, uint64_t offset);
bool nmb_device_heap_texture_size_and_align(const NmbDevice *, const struct NmbTextureDescriptor *, uint64_t out[2]); /* size, align */
bool nmb_device_heap_buffer_size_and_align(const NmbDevice *, uint64_t length, uint64_t options, uint64_t out[2]);
NmbTexture *nmb_texture_new(NmbDevice *, const struct NmbTextureDescriptor *);
/* A linear texture over a buffer's bytes; iosurface marks the buffer as standing for a surface without planes (Metal's IOSurface rules). */
NmbTexture *nmb_texture_new_on_buffer(NmbBuffer *, const struct NmbTextureDescriptor *, uint64_t offset, uint64_t bytes_per_row, bool iosurface);
typedef uint32_t (*NmbSurfaceSeedFn)(const void *context);
bool nmb_buffer_set_surface_seed_source(NmbBuffer *, NmbSurfaceSeedFn surface_seed, const void *surface_context);
// A texture over a surface with planes; a two-plane surface gives its OSType, the asked plane, its size, plane 1's offset and rows,
// its YCbCr matrix (0 = BT.601/default, 1 = BT.709, 2 = BT.2020), and an optional IOSurface seed reader.
NmbTexture *nmb_texture_new_on_surface(NmbDevice *, NmbBuffer *, const struct NmbTextureDescriptor *, uint64_t offset,
                                       uint64_t bytes_per_row, uint32_t pixel_format, uint64_t plane, uint64_t width, uint64_t height,
                                       uint64_t chroma_offset, uint64_t chroma_bytes_per_row, uint32_t ycbcr_matrix,
                                       NmbSurfaceSeedFn surface_seed, const void *surface_context);
/* Two-plane YCbCr surface textures: made over their planes alone, made with their converted image, images made later at a slot
   binding, textures over their planes another call made whole, converted images alive and their bytes; then textures whose planes
   are read in place and those that keep their image alone by reason (device, layout, swizzle, offset, elements, reach, view). */
bool nmb_ycbcr_surface_counts(const NmbDevice *, uint64_t out[14]);
NmbTexture *nmb_texture_new_linear(NmbBuffer *, const struct NmbTextureDescriptor *, uint64_t offset, uint64_t bytes_per_row, uint64_t bytes_per_image);
/* whole: a view of every level and slice as format; else levels and slices are {start, count} and kind the view's texture type. */
NmbTexture *nmb_texture_new_view(NmbTexture *, uint64_t format, uint64_t kind, const uint64_t levels[2], const uint64_t slices[2], bool whole);
/* setPurgeableState: with Metal's raw state; the answer's raw state, 0 where it fails. A discarded resource answers Empty: to
 * NonVolatile after it is placed again, to a query and to Volatile without being placed. Bit 8 (NMB_PURGE_AGAIN_FAILED) is set where
 * placing it again failed: the low byte is still Empty, the reason is nmb_last_error, and the next use tries again. The heap's
 * nmb_heap_set_purgeable_state answers the same way. */
#define NMB_PURGE_AGAIN_FAILED 0x100ull
uint64_t nmb_texture_set_purgeable_state(const NmbTexture *, uint64_t state);
uint64_t nmb_buffer_set_purgeable_state(const NmbBuffer *, uint64_t state);
bool nmb_texture_hold(const NmbTexture *);
void nmb_texture_unhold(const NmbTexture *);
uint64_t nmb_texture_allocated_size(const NmbTexture *);
uint64_t nmb_device_current_allocated_size(const NmbDevice *);
bool nmb_texture_make_aliasable(const NmbTexture *);
bool nmb_texture_is_aliasable(const NmbTexture *);
bool nmb_buffer_make_aliasable(const NmbBuffer *);
bool nmb_buffer_is_aliasable(const NmbBuffer *);
NmbTexture *nmb_texture_new_view_swizzle(NmbTexture *, uint64_t format, uint64_t kind, const uint64_t levels[2], const uint64_t slices[2], uint64_t swizzle);
uint32_t nmb_function_constant_count(const NmbFunction *);
size_t nmb_function_constant_name_size(const NmbFunction *, uint32_t at);
bool nmb_function_constant_at(const NmbFunction *, uint32_t at, char *name, size_t capacity, uint64_t *index, uint64_t *data_type, bool *required);
int32_t nmb_function_attribute_count(const NmbFunction *);
size_t nmb_function_attribute_at(const NmbFunction *, uint32_t at, char *name, size_t capacity, uint64_t facts[5]);
bool nmb_render_set_viewports(NmbEncoder *, const double *values, size_t count);
bool nmb_render_set_scissors(NmbEncoder *, const uint64_t *values, size_t count);
void nmb_texture_release(NmbTexture *);
/* M4.7: update host IOSurfaceGetSeed() generation on this texture for Over seed-skip. */
void nmb_texture_set_surface_seed(const NmbTexture *, uint32_t seed);
void nmb_texture_describe(const NmbTexture *, struct NmbTextureDescriptor *out);
bool nmb_texture_replace(NmbTexture *, const uint64_t region[6], uint64_t level, uint64_t slice, const void *bytes, uint64_t bytes_per_row,
                         uint64_t bytes_per_image, uint64_t length);
bool nmb_texture_get_bytes(const NmbTexture *, void *bytes, uint64_t bytes_per_row, uint64_t bytes_per_image, uint64_t length,
                           const uint64_t region[6], uint64_t level, uint64_t slice);

/* A metallib (a universal one gives its AIR64 slice), or with air set bare AIR bitcode. */
NmbLibrary *nmb_library_new(NmbDevice *, const void *bytes, size_t length, bool air);
void nmb_library_release(NmbLibrary *);
uint32_t nmb_library_function_count(const NmbLibrary *);
size_t nmb_library_function_name(const NmbLibrary *, uint32_t index, char *out, size_t size);
NmbFunction *nmb_function_new(NmbLibrary *, const char *name);
/* A function specialized with constant values (newFunctionWithName:constantValues:error:): type is Metal's MTLDataType, name is null for an
 * indexed value; bytes holds the value's bytes. */
struct NmbConstant {uint64_t type, index; const char *name; const void *bytes; uint64_t length;};
NmbFunction *nmb_function_new_specialized(NmbLibrary *, const char *name, const struct NmbConstant *constants, uint32_t count);
// The library's function with every function constant it declares set to zero (shader priming), or null.
NmbFunction *nmb_function_new_zero_constants(NmbLibrary *, const char *name);
// Specialize required constants only. Set the selected scalar integer to one, or keep all zero with UINT32_MAX.
NmbFunction *nmb_function_new_required_constants(NmbLibrary *, const char *name, uint32_t one_index);
/* nmb_function_new_specialized, with every declared constant the caller left out set to zero (false for a bool). */
NmbFunction *nmb_function_new_specialized_zero_rest(NmbLibrary *, const char *name, const struct NmbConstant *constants, uint32_t count);
void nmb_function_release(NmbFunction *);
NmbArgumentEncoder *nmb_function_new_argument_encoder(const NmbFunction *, uint64_t buffer_index);
void nmb_argument_encoder_release(NmbArgumentEncoder *);
uint64_t nmb_argument_encoder_encoded_length(const NmbArgumentEncoder *);
uint64_t nmb_argument_encoder_alignment(const NmbArgumentEncoder *);
bool nmb_argument_encoder_set_argument_buffer(NmbArgumentEncoder *, const NmbBuffer *, uint64_t offset);
bool nmb_argument_encoder_set_buffer(NmbArgumentEncoder *, const NmbBuffer *, uint64_t offset, uint64_t index);
bool nmb_argument_encoder_set_texture(NmbArgumentEncoder *, const NmbTexture *, uint64_t index);
bool nmb_argument_encoder_set_sampler(NmbArgumentEncoder *, const NmbSampler *, uint64_t index);
void *nmb_argument_encoder_constant_data(const NmbArgumentEncoder *, uint64_t index);
bool nmb_function_set_specialized_name(NmbFunction *, const char *);
/* Metal's MTLFunctionType (1 vertex, 2 fragment, 3 kernel, ...). */
uint64_t nmb_function_type(const NmbFunction *);
uint64_t nmb_function_patch_type(const NmbFunction *);              /* MTLPatchType */
int64_t nmb_function_patch_control_point_count(const NmbFunction *); /* -1: no patch, or no count stated */

NmbComputePipeline *nmb_compute_pipeline_new(NmbDevice *, NmbFunction *);
void nmb_compute_pipeline_release(NmbComputePipeline *);
uint64_t nmb_compute_pipeline_max_threads(const NmbComputePipeline *);
uint64_t nmb_compute_pipeline_execution_width(const NmbComputePipeline *);

struct NmbColorAttachment {
    uint64_t format, write_mask, blending, source_rgb, destination_rgb, rgb_operation, source_alpha, destination_alpha, alpha_operation;
};
struct NmbVertexAttribute {uint64_t format, offset, buffer;};
struct NmbVertexLayout {uint64_t stride, step_function, step_rate;};
struct NmbRenderPipelineDescriptor {
    NmbFunction *vertex, *fragment;
    struct NmbColorAttachment colors[8];
    uint64_t depth_format, stencil_format, samples, topology, rasterization;
    uint64_t vertex_inputs; /* 0: no vertex descriptor */
    struct NmbVertexAttribute attributes[31];
    struct NmbVertexLayout layouts[31];
    /* A post-tessellation vertex function's state; tessellates 0 leaves it unset (zeroed descriptors stay untessellated). */
    struct NmbTessellation {
        uint64_t tessellates, max_factor, partition_mode, factor_format, factor_step_function, output_winding, control_point_index_type,
            factor_scale_enabled;
    } tessellation;
    /* vertexLinkedFunctions / fragmentLinkedFunctions .functions and .privateFunctions: visible functions each stage calls (RenderBox's
     * custom_blend fragment functions call theirs this way). Zero counts: none. */
    NmbFunction *const *vertex_linked; uint64_t vertex_linked_count;
    NmbFunction *const *vertex_private_linked; uint64_t vertex_private_linked_count;
    NmbFunction *const *fragment_linked; uint64_t fragment_linked_count;
    NmbFunction *const *fragment_private_linked; uint64_t fragment_private_linked_count;
};
NmbRenderPipeline *nmb_render_pipeline_new(NmbDevice *, const struct NmbRenderPipelineDescriptor *);
/* Descriptor binaryArchives and MTLPipelineOption bits. NULL options means defaults.
 * The archive array and its handles must remain valid for the duration of this call. */
struct NmbPipelineOptions {uint64_t flags; NmbBinaryArchive *const *archives; size_t archive_count;};
struct NmbComputePipelineDescriptor {
    NmbFunction *function;
    uint64_t max_threads, multiple_of_execution_width, indirect, max_call_stack_depth, adding_binary_functions;
    uint64_t mutability[31];
    /* linkedFunctions.functions and .privateFunctions: visible functions the kernel calls. */
    NmbFunction *const *linked; uint64_t linked_count;
    NmbFunction *const *private_linked; uint64_t private_linked_count;
};
NmbComputePipeline *nmb_compute_pipeline_new_with_options(NmbDevice *, NmbFunction *, const struct NmbPipelineOptions *);
NmbComputePipeline *nmb_compute_pipeline_new_with_descriptor(NmbDevice *, const struct NmbComputePipelineDescriptor *, const struct NmbPipelineOptions *);
NmbRenderPipeline *nmb_render_pipeline_new_with_options(NmbDevice *, const struct NmbRenderPipelineDescriptor *, const struct NmbPipelineOptions *);
/* The archive makes the state as the matching new call does and keeps what it used (addRender/ComputePipelineFunctionsWithDescriptor:). */
bool nmb_binary_archive_add_render(NmbBinaryArchive *, const struct NmbRenderPipelineDescriptor *);
bool nmb_binary_archive_add_compute(NmbBinaryArchive *, NmbFunction *);
bool nmb_binary_archive_add_compute_descriptor(NmbBinaryArchive *, const struct NmbComputePipelineDescriptor *);
void nmb_render_pipeline_release(NmbRenderPipeline *);
// A pipeline's reflection, as its creation's `reflection:` answers it, in JSON: {"vertex":[...],"fragment":[...]} for a render pipeline,
// {"bindings":[...]} for a compute pipeline; each binding has Metal's raw values and a buffer's nested struct/array/pointer types. Null: refused.
typedef struct NmbReflection NmbReflection;
NmbReflection *nmb_render_pipeline_reflection(const struct NmbRenderPipelineDescriptor *);
NmbReflection *nmb_compute_pipeline_reflection(const struct NmbComputePipelineDescriptor *);
const char *nmb_reflection_json(const NmbReflection *);
void nmb_reflection_release(NmbReflection *);

struct NmbSamplerDescriptor {
    uint64_t min_filter, mag_filter, mip_filter, s_address, t_address, r_address, border_color, normalized, max_anisotropy, compare, lod_average;
    float lod_min, lod_max;
};
NmbSampler *nmb_sampler_new(NmbDevice *, const struct NmbSamplerDescriptor *);
void nmb_sampler_release(NmbSampler *);

struct NmbStencil {uint64_t compare, failure, depth_failure, pass, read_mask, write_mask;};
struct NmbDepthStencilDescriptor {uint64_t compare, write; struct NmbStencil front, back;};
NmbDepthStencil *nmb_depth_stencil_new(NmbDevice *, const struct NmbDepthStencilDescriptor *);
void nmb_depth_stencil_release(NmbDepthStencil *);

NmbQueue *nmb_queue_new(NmbDevice *);
NmbQueue *nmb_queue_new_with_max_command_buffer_count(NmbDevice *, size_t);
void nmb_queue_release(NmbQueue *);
NmbCommandBuffer *nmb_command_buffer_new(NmbQueue *);
void nmb_command_buffer_release(NmbCommandBuffer *);
/* 1 storage dependency, 0 unrelated/already complete, -1 unknown (caller must wait).
 * Includes texture roots, buffer-backed textures, heaps and overlapping imported host ranges.
 * This frontend does not rebind/remap live backing ranges. */
int nmb_command_buffer_uses_buffer(const NmbCommandBuffer *, const NmbBuffer *);
int nmb_command_buffer_uses_texture(const NmbCommandBuffer *, const NmbTexture *);
/* The handler runs once, on a runtime thread, after the command buffer completed or failed. */
bool nmb_command_buffer_on_completed(NmbCommandBuffer *, void (*handler)(void *context), void *context);
/* Runs on actual scheduling, before completion. Not called if submission fails before scheduling.
 * The caller keeps context alive until completion (or a refused commit). */
bool nmb_command_buffer_on_scheduled(NmbCommandBuffer *, void (*handler)(void *context), void *context);
bool nmb_command_buffer_commit(NmbCommandBuffer *);
bool nmb_command_buffer_enqueue(NmbCommandBuffer *);
// Native display fence snapshots must follow the final driver submission, not queue staging.
bool nmb_command_buffer_native_presentation(const NmbCommandBuffer *);
/* Wait for scheduling and scheduled handlers only; false on a refused wait. */
bool nmb_command_buffer_wait_scheduled(NmbCommandBuffer *);
/* 0 completed in time, 1 timed out (timeout_ms 0 waits without a bound). */
int nmb_command_buffer_wait(NmbCommandBuffer *, uint64_t timeout_ms);
/* Metal's MTLCommandBufferStatus (0 not enqueued .. 4 completed, 5 error). */
uint64_t nmb_command_buffer_status(const NmbCommandBuffer *);
size_t nmb_command_buffer_error(const NmbCommandBuffer *, char *out, size_t size);
// Metal's MTLCommandBufferError code, or 0 for no error / a translation-runtime refusal.
uint64_t nmb_command_buffer_metal_error_code(const NmbCommandBuffer *);
double nmb_command_buffer_gpu_time(const NmbCommandBuffer *, bool end);

/* Events: an MTLEvent (shared false) or an MTLSharedEvent within this process. */
NmbEvent *nmb_event_new(NmbDevice *, bool shared);
void nmb_event_release(NmbEvent *);
uint64_t nmb_shared_event_value(const NmbEvent *);
bool nmb_shared_event_set_value(NmbEvent *, uint64_t value);
/* true once the value is reached within timeout_ms */
bool nmb_shared_event_wait(NmbEvent *, uint64_t value, uint64_t timeout_ms);
/* handler(context, value) runs once on the bridge's listener thread when the value is reached (at once if it already is). */
bool nmb_shared_event_notify(NmbEvent *, uint64_t value, void (*handler)(void *context, uint64_t value), void *context);
bool nmb_command_buffer_signal_event(NmbCommandBuffer *, NmbEvent *, uint64_t value);
bool nmb_command_buffer_wait_event(NmbCommandBuffer *, NmbEvent *, uint64_t value);
NmbFence *nmb_fence_new(NmbDevice *);
void nmb_fence_release(NmbFence *);
/* stages: Metal's MTLRenderStages for a render encoder, ignored otherwise */
bool nmb_encoder_update_fence(NmbEncoder *, NmbFence *, uint64_t stages);
bool nmb_encoder_wait_fence(NmbEncoder *, NmbFence *, uint64_t stages);

NmbEncoder *nmb_compute_encoder_new(NmbCommandBuffer *);
NmbEncoder *nmb_compute_encoder_with_dispatch(NmbCommandBuffer *, uint64_t dispatch_type);
bool nmb_encoder_use_resource(NmbEncoder *, const NmbBuffer *, const NmbTexture *, uint64_t usage, uint64_t stages);
bool nmb_encoder_use_heap(NmbEncoder *, const NmbCommandBuffer *, const NmbHeap *, uint64_t stages);
bool nmb_heap_hold(const NmbHeap *);
void nmb_heap_unhold(const NmbHeap *);
bool nmb_encoder_memory_barrier(NmbEncoder *, uint64_t after_stages, uint64_t before_stages);
NmbEncoder *nmb_blit_encoder_new(NmbCommandBuffer *);
struct NmbPassAttachment {
    NmbTexture *texture;
    uint64_t level, slice, depth_plane, load, store;
    double clear[4]; /* color, or clear[0] depth / stencil */
    NmbTexture *resolve_texture;
    uint64_t resolve_level, resolve_slice, resolve_depth_plane, resolve_filter;
};
struct NmbRenderPassDescriptor {
    struct NmbPassAttachment colors[8], depth, stencil;
    uint64_t width, height, array_length, samples;
    NmbBuffer *visibility; /* the pass's visibility result buffer, or null */
    uint64_t tile_width, tile_height, imageblock_sample_length, threadgroup_memory_length; /* 0: Metal's defaults */
};
NmbEncoder *nmb_render_encoder_new(NmbCommandBuffer *, const struct NmbRenderPassDescriptor *);
bool nmb_encoder_end(NmbEncoder *);
void nmb_encoder_discard(NmbEncoder *);

/* stage: 0 compute, 1 vertex, 2 fragment */
bool nmb_encoder_set_buffer(NmbEncoder *, uint32_t stage, NmbBuffer *, uint64_t offset, uint32_t index);
bool nmb_encoder_set_buffer_offset(NmbEncoder *, uint32_t stage, uint64_t offset, uint32_t index);
bool nmb_encoder_set_bytes(NmbEncoder *, uint32_t stage, const void *bytes, size_t length, uint32_t index);
bool nmb_encoder_set_texture(NmbEncoder *, uint32_t stage, NmbTexture *, uint32_t index);
bool nmb_encoder_set_sampler(NmbEncoder *, uint32_t stage, NmbSampler *, uint32_t index);
// The tile stage of a render encoder is stage 3 of the nmb_encoder_set_* binders. A tile pipeline is a render pipeline state made
// from a tile descriptor (newRenderPipelineStateWithTileDescriptor:): formats are MTLPixelFormat values, 0 for no attachment.
typedef struct {
 NmbFunction *tile;
 uint64_t formats[8];
 uint64_t samples;
 uint64_t threadgroup_matches_tile;
 uint64_t max_threads;
 uint64_t max_call_stack_depth;
 uint64_t adding_binary_functions;
 uint64_t mutability[31];
 NmbFunction *const *linked;
 uint64_t linked_count;
 NmbFunction *const *private_linked;
 uint64_t private_linked_count;
} NmbTilePipelineDescriptor;
NmbRenderPipeline *nmb_tile_pipeline_new(NmbDevice *, const NmbTilePipelineDescriptor *, const struct NmbPipelineOptions *options);
bool nmb_render_tile_size(NmbEncoder *, uint64_t *size);   // width, height
bool nmb_render_dispatch_threads_per_tile(NmbEncoder *, const uint64_t *threads);   // width, height, depth
bool nmb_render_dispatch_threads_per_tile_in_region(NmbEncoder *, const uint64_t *threads, const uint64_t *region);
bool nmb_render_set_threadgroup_memory_length(NmbEncoder *, uint64_t length, uint64_t offset, uint32_t index);

bool nmb_compute_set_pipeline(NmbEncoder *, NmbComputePipeline *);
bool nmb_compute_set_threadgroup_memory(NmbEncoder *, uint32_t length, uint32_t index);
bool nmb_compute_dispatch(NmbEncoder *, const uint64_t size[3], const uint64_t per_group[3], bool threads);
bool nmb_compute_dispatch_indirect(NmbEncoder *, NmbBuffer *, uint64_t offset, const uint64_t per_group[3]);

bool nmb_render_set_pipeline(NmbEncoder *, NmbRenderPipeline *);
bool nmb_render_set_depth_stencil(NmbEncoder *, NmbDepthStencil *);
bool nmb_render_set_viewport(NmbEncoder *, const double viewport[6]);
bool nmb_render_set_scissor(NmbEncoder *, const uint64_t rect[4]);
bool nmb_render_set_raster(NmbEncoder *, uint64_t cull_mode, uint64_t winding, uint64_t fill_mode);
bool nmb_render_set_stencil_reference(NmbEncoder *, uint32_t front, uint32_t back);
bool nmb_render_set_blend_color(NmbEncoder *, const float color[4]);
bool nmb_render_set_depth_bias(NmbEncoder *, float bias, float slope_scale, float clamp);
bool nmb_render_set_line_width(NmbEncoder *, float width);
bool nmb_render_set_visibility_mode(NmbEncoder *, uint64_t mode, uint64_t offset);
bool nmb_render_set_depth_clip_mode(NmbEncoder *, uint64_t mode);
bool nmb_render_set_color_store_action(NmbEncoder *, uint64_t action, uint32_t index);
bool nmb_render_set_depth_store_action(NmbEncoder *, uint64_t action);
bool nmb_render_set_stencil_store_action(NmbEncoder *, uint64_t action);
bool nmb_render_draw(NmbEncoder *, uint64_t primitive, uint32_t start, uint32_t count, uint32_t instances, uint32_t base_instance);
bool nmb_render_draw_indexed(NmbEncoder *, uint64_t primitive, uint32_t count, uint64_t index_type, NmbBuffer *indices, uint64_t offset,
                             uint32_t instances, int32_t base_vertex, uint32_t base_instance);
bool nmb_render_draw_indirect(NmbEncoder *, uint64_t primitive, NmbBuffer *indirect, uint64_t indirect_offset);
bool nmb_render_draw_indexed_indirect(NmbEncoder *, uint64_t primitive, uint64_t index_type, NmbBuffer *indices, uint64_t index_offset,
                                      NmbBuffer *indirect, uint64_t indirect_offset);
/* NULL buffer unsets it. */
bool nmb_render_set_tessellation_factor_buffer(NmbEncoder *, NmbBuffer *, uint64_t offset, uint64_t instance_stride);
bool nmb_render_set_tessellation_factor_scale(NmbEncoder *, float scale);
/* NULL indirect: patch_start, patch_count, instances and base_instance; otherwise read from it. NULL control_point_index: the patches'
 * own control points. NULL patch_index: patches patch_start + i. */
bool nmb_render_draw_patches(NmbEncoder *, uint32_t control_points, uint32_t patch_start, uint32_t patch_count, NmbBuffer *patch_index,
                             uint64_t patch_index_offset, NmbBuffer *control_point_index, uint64_t control_point_index_offset,
                             uint32_t instances, uint32_t base_instance, NmbBuffer *indirect, uint64_t indirect_offset);

bool nmb_blit_copy_buffer(NmbEncoder *, NmbBuffer *source, uint64_t source_offset, NmbBuffer *destination, uint64_t destination_offset,
                          uint64_t size);
bool nmb_blit_fill_buffer(NmbEncoder *, NmbBuffer *, uint64_t start, uint64_t end, uint8_t value);
/* origins and sizes are x,y,z / width,height,depth */
bool nmb_blit_copy_texture(NmbEncoder *, NmbTexture *source, uint64_t source_slice, uint64_t source_level, const uint64_t source_origin[3],
                           const uint64_t size[3], NmbTexture *destination, uint64_t destination_slice, uint64_t destination_level,
                           const uint64_t destination_origin[3]);
bool nmb_blit_buffer_to_texture(NmbEncoder *, NmbBuffer *source, uint64_t offset, uint64_t bytes_per_row, uint64_t bytes_per_image,
                                const uint64_t size[3], NmbTexture *destination, uint64_t slice, uint64_t level, const uint64_t origin[3]);
bool nmb_blit_texture_to_buffer(NmbEncoder *, NmbTexture *source, uint64_t slice, uint64_t level, const uint64_t origin[3],
                                const uint64_t size[3], NmbBuffer *destination, uint64_t offset, uint64_t bytes_per_row,
                                uint64_t bytes_per_image);
bool nmb_blit_buffer_to_texture_options(NmbEncoder *, NmbBuffer *source, uint64_t offset, uint64_t bytes_per_row, uint64_t bytes_per_image,
                                        const uint64_t size[3], NmbTexture *destination, uint64_t slice, uint64_t level,
                                        const uint64_t origin[3], uint64_t options);
bool nmb_blit_texture_to_buffer_options(NmbEncoder *, NmbTexture *source, uint64_t slice, uint64_t level, const uint64_t origin[3],
                                        const uint64_t size[3], NmbBuffer *destination, uint64_t offset, uint64_t bytes_per_row,
                                        uint64_t bytes_per_image, uint64_t options);
bool nmb_blit_generate_mipmaps(NmbEncoder *, NmbTexture *);
uint64_t nmb_command_buffer_diagnostic_id(const NmbCommandBuffer *buffer);
void nmb_gpu_diagnostic_hook(void (*hook)(uint32_t,uint64_t,uint64_t,uint64_t));
/* Runtime-v2 DEBUG metrics, 32 words: version; submissions, submit infos, submit ns/max ns,
   queue-lock ns; passes, barriers, copied/zeroed bytes; pipelines, pipeline ns;
   translations, loaded translations, cache bytes written, writes dropped;
   imported-buffer copies/bytes; allocations freed, consumer allocations/ns;
   allocation bytes by texture, texture block, ring, staging region, staging buffer,
   shared take, private take; first-use waits/ns; held releases/bytes.
   Version-1 statistics queries return false under runtime v2; their layouts are not equivalent. */
bool nmb_device_runtime_metrics(const NmbDevice *, uint64_t *out);
/* Version-3 Phase-1 observation metrics (48 u64 words; does not require SHENG_DIAG=1).
   Writes min(capacity_u64, 48) words into out and stores actual written count in *out_written when non-null.
   Layout: [0]=3; [1..3] bound_dispatches, address_dispatches, rendering_interrupts;
   [4..10] barriers (pass_start, pass_home, blit, dispatch_hazard, upload, segment_end, other);
   [11..14] attachment_loop_reads, unslotted_attachment_reads, attachment_read_copies, attachment_read_copy_bytes;
   [15..19] draw facts (known plain, shader fetch declared, observed loop, observed shadow, unresolved); facts may overlap;
   [20..22] completed nonempty encoders (plain, mixed, all-feedback (loop or shadow)); unresolved encoders counted separately;
   [23..28] consumer_alloc [count, ns] for (owned, import, other);
   [29..32] imported over-copy totals (up_copies, up_bytes, rb_copies, rb_bytes);
   [33..40] imported over-copy total bytes by cause (HostMemory, Linear, LinearFeatures, Pitch, RenderReach, Alignment, ImageMemory, other);
   [41..47] imported over-copy upload bytes for those first 7 causes (readback = total - upload). */
bool nmb_device_runtime_metrics_v3(const NmbDevice *, uint64_t *out, uint32_t capacity_u64, uint32_t *out_written);

/* Same prefix as v3, followed by 12 OverCause records in enum order, each
   readback count/bytes then upload count/bytes, then the unresolved encoder count.
   Capacity and out_written are in u64 words. Failure writes a zero count. */
bool nmb_device_phase1_report(const NmbDevice *, uint64_t *out, uint32_t capacity_u64, uint32_t *out_written);
/* OBS-5 PF1 adjacent render-encoder pass-fusion counters (12 u64 words, [0]=1). */
bool nmb_device_phase1_pf_report(const NmbDevice *, uint64_t *out, uint32_t capacity_u64, uint32_t *out_written);
/* OPT-PF Part A + OPT-FB-INPASS execution counters (9 u64 words: [1, fused_pairs, deferred_parks, deferred_flushes, fused_chain_max, fused_saved_barriers, fb_inpass_enabled, fb_inpass_barriers, fb_lazy_begins_saved]). */
bool nmb_device_phase1_pf_exec_report(const NmbDevice *, uint64_t *out, uint32_t capacity_u64, uint32_t *out_written);
bool nmb_device_phase1_ic3_detail(const NmbDevice *, uint64_t *out, uint32_t max_entries, uint32_t *out_entries);
bool nmb_command_buffer_cpu_prof(const NmbCommandBuffer *, uint64_t *out24);
/* Register optional Turnip C callbacks resolved from the RTLD_LOCAL Vulkan ICD handle. */
bool nmb_device_set_phase1_turnip_hooks(const NmbDevice *, void (*set_pass_tag)(const void *), void (*set_submit_seq)(uint64_t));
bool nmb_device_set_turnip_store_dontcare_hook(const NmbDevice *, void (*hook)(void *, uint32_t, bool, bool));
bool nmb_device_set_turnip_surface_gen_hook(const NmbDevice *, uint64_t (*hook)(uint64_t));
bool nmb_device_phase1_m47_stats(const NmbDevice *, uint64_t *out, uint32_t capacity_u64, uint32_t *out_written);
bool nmb_device_set_darwin_submit_manifest(const NmbDevice *, bool enabled);
bool nmb_device_phase1_im_report(const NmbDevice *, uint64_t *out, uint32_t capacity_u64, uint32_t *out_written);
bool nmb_device_phase1_im_top16(const NmbDevice *, uint64_t *out, uint32_t max_entries, uint32_t *out_entries);
/* Set optional OBS-5 (scene_id, frame_id) correlation context on an open command buffer. */
void nmb_command_buffer_set_obs5_context(const NmbCommandBuffer *, uint32_t scene_id, uint32_t frame_id);

// Retain consumer placement and index leases until command retirement.
bool nmb_command_buffer_keep(const NmbCommandBuffer *, const void *, uint32_t kind);

#ifdef __cplusplus
}
#endif
#endif
