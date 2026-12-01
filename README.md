# AdrenoMetal

Metal frontend through `UniXNU/metal2vulkan` and Turnip.

## Translator and runtime

This repository targets the `UniXNU/metal2vulkan` fork (`development` branch, pinned in `UniXNU/scripts/data/gpu-metal-vulkan-inputs.json` at `87a869f7fc4b73265d4812c40d8cccb6a83c7b17`, based on upstream `steelbrain/metal2vulkan` `0c9db4976504d3eba5898506098e7ec00b7418dc`).

The five UniXNU runtime and translator changes are maintained directly in `UniXNU/metal2vulkan` rather than as carried files under `bridge/patches/`:

- Nonpresenting Vulkan instance creation without surface or swapchain requirements for native scanout.
- Deferred native display scheduling after the final driver submission so display fence capture includes the current frame.
- Read-only host-memory buffer imports.
- Zero-copy in-place linear textures (with `VK_EXT_attachment_feedback_loop_layout`) over imported host memory.
- Entry-return floor tail guard across translator shader stages.

## Render worker scheduling

The render server installs user-interactive host QoS on its runtime workers before
opening the device returns. Submission, completion, pool allocation and retirement
therefore run in the compositor's scheduling class. Other clients retain the host
default. The C bridge offers `nmb_device_open_with_worker_start` for a process-lifetime,
thread-safe callback; ordinary `nmb_device_open` preserves its existing behavior.
The callback runs once per device worker, before ready notification and first work.
Compiler and cache helper threads retain their own scheduling policy. The Darwin
fence watcher inherits the requesting completion thread's QoS and relative priority.

After the encoder adopts CoreAnimation's scheduling policy, it transfers that
policy to the four runtime workers as well. A QoS request alone leaves these
workers below the encoder's fixed-priority or time-constraint scheduling class.
The process owns a bounded set of Mach thread rights, retries a failed policy
application, and replaces dead rights after a failed device open. Thread policy
changes occur once after the reference becomes available; the Rust bridge and
cache identity remain unchanged. `bridge/render_worker_scheduling_host.cpp`
covers late registration, retry, dead workers, duplicate rights and the bound.

## Bridge architecture

Indirect buffer and texture declarations, heap declarations, encoder barriers, concurrent compute and queue enqueueing use the runtime public APIs. Commands retain both Objective-C resource owners and consumer placement leases until real GPU completion. Native IOSurface writes are marked across render attachments, resolves, blits and shader-write bindings; ordinary commands keep upstream scheduling behavior.

AdrenoMetal owns descriptor-index grants, heap and buffer placement leases, bounded completion waits, pooled private storage for memoryless descriptors, and compute-based two-plane YCbCr IOSurface conversion with seed-tracked refresh. Commands retain consumer ownership tokens through GPU retirement. Texture views retain backing leases separately from descriptor indices.

Binary archives and the read-only system cache populate the runtime cache directory, isolated by runtime build identity. Imports preserve the generation lock, byte accounting and version record. A system-cache writer publishes readable files; ordinary applications create no publication worker. Pipeline creation and cache decoding remain runtime operations.

## Validation

Command-buffer callback state and in-flight surface leases use separate private
mutexes. A consumer can hold the command buffer's Objective-C monitor while
waiting for completion without blocking scheduling or retirement. Handlers and
IOSurface releases run outside the private locks.

On Linux, `python3 tools/test-command-buffer-monitor.py` exercises the actual
scheduling method with a caller-held monitor, with and without a handler, and
checks callback reentry. `python3 tools/test-surface-retirement-monitor.py`
exercises actual retirement with empty and shared surface leases, checks balanced
release and repeated cleanup, and verifies releases run outside the private lock.
Both accept `--source FILE` to reproduce the failure on a previous frontend.

Host regression tests cover descriptor-index exhaustion and retirement, completion timeouts, concurrent cache imports, cache ownership checks, heap placement, indirect declarations, texture views and heap retention behind an unsignaled event.

End-to-end macOS 27.3 (`26C5035r`) rendering, live window dragging, zero-copy host-import linear textures and fault-free SMMU/GPU execution have been validated on `sheng` (Adreno 740).

Releasing an enqueued, uncommitted frontend command buffer discards its runtime FIFO reservation. Committed work and callbacks keep their ordering. Runtime patch 0090 covers 128 repeated reservations and an already-committed follower behind an abandoned head.

Compressed sampling assets retain Metal usage metadata while omitting an unusable RenderTarget allocation flag when ShaderWrite is absent. Actual compressed attachment use is refused. Runtime patch 0091 limits Unknown compressed usage to sampling and format views; regressions cover BC1 block-byte round trips and real attachment refusal.

Separate D32 and S8 attachments use a bounded per-queue D32S8 scratch with GPU plane copies. Attachment aliases sample the packed contents. Runtime patch 0092 supports depth/stencil attachment-read shadows and emits separate copy regions for each aspect. Single-sample non-layered passes without resolves are covered; depth/stencil and untouched pixels are checked by GPU-ICD regressions. This correctness series adds no performance defaults or private driver ABI.

Copy pruning and same-command-buffer continuations preserve aspect, rounded regions, late StoreAction and encoder/event/commit observations. Native depth feedback is an independent opt-in comparison. Fixed-workload copy counts describe the host regression; Uke frame-time gains remain unmeasured.
