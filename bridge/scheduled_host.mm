// SPDX-License-Identifier: MIT
// A blocked completed handler must not hold waitUntilScheduled. No hardware timing claim:
// the semaphores create a deterministic distinction between scheduling and completion.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurfaceRef.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include "../NativeBridgeMetalFrontend.h"

static dispatch_time_t deadline() {return dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC);}
__attribute__((noinline)) static id nothing() {return nil;}
@protocol CompletionQueue
- (void)setCompletionQueue:(dispatch_queue_t)queue;
@end

// Unity can hold the public monitor while waiting. Exercise both runtime and
// serial completion queues, including failed-CB scheduled-handler delivery.
static bool callerMonitor(id<MTLCommandQueue> queue, id<MTLBuffer> buffer) {
    for (bool serial : {false, true}) {
        [(id<CompletionQueue>)queue setCompletionQueue:serial ? dispatch_queue_create("monitor-test", DISPATCH_QUEUE_SERIAL) : nil];
        for (unsigned variant : {0u, 1u, 2u, 3u}) {
            const bool refused = variant >= 2;
            const bool withScheduled = variant % 2 != 0;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            std::atomic<unsigned> scheduledCount{0}, completedCount{0};
            auto scheduled = &scheduledCount, completed = &completedCount;
            if (withScheduled) [cb addScheduledHandler:^(id<MTLCommandBuffer>) {++*scheduled;}];
            [cb addCompletedHandler:^(id<MTLCommandBuffer>) {++*completed;}];
            auto blit = [cb blitCommandEncoder];
            [blit fillBuffer:refused ? (id<MTLBuffer>)nothing() : buffer range:NSMakeRange(0, 16) value:0x6b];
            [blit endEncoding];
            auto returned = dispatch_semaphore_create(0);
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
                @synchronized(cb) {
                    [cb commit];
                    [cb waitUntilScheduled];
                    [cb waitUntilCompleted];
                }
                dispatch_semaphore_signal(returned);
            });
            if (dispatch_semaphore_wait(returned, deadline())) {
                std::printf("FAIL caller monitor blocked serial=%d variant=%u\n", serial, variant);
                // Blocked callbacks hold pointers to this stack. Exit without
                // unwinding beneath asynchronous work.
                std::fflush(stdout);std::_Exit(1);
            }
            if (scheduledCount != (withScheduled ? 1u : 0u) || completedCount != 1 ||
                cb.status != (refused ? MTLCommandBufferStatusError : MTLCommandBufferStatusCompleted)) {
                std::printf("FAIL caller monitor serial=%d variant=%u scheduled=%u completed=%u status=%lu\n",
                    serial, variant, scheduledCount.load(), completedCount.load(), (unsigned long)cb.status);
                return false;
            }
        }
    }
    return true;
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    @autoreleasepool {
        id<MTLDevice> device = native_bridge_metal_open(argv[1], argv[2], 0x6e6d62, nullptr);
        if (!device) return 2;
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLBuffer> buffer = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
        if (!queue || !buffer) return 2;
        IOSurfaceRef surface = IOSurfaceCreate((__bridge CFDictionaryRef)@{
            (id)kIOSurfaceWidth: @16, (id)kIOSurfaceHeight: @16,
            (id)kIOSurfaceBytesPerElement: @4, (id)kIOSurfaceBytesPerRow: @64,
            (id)kIOSurfacePixelFormat: @((uint32_t)0x42475241),
        });
        auto surfDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:16 height:16 mipmapped:NO];
        surfDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> surfTex = surface ? [device newTextureWithDescriptor:surfDesc iosurface:surface plane:0] : nil;
        if (!surface || !surfTex) { std::puts("FAIL IOSurface texture setup"); return 2; }
        for (unsigned variant : {0u, 1u, 2u, 3u, 4u}) {
            const bool refused = variant == 1 || variant == 3;
            [(id<CompletionQueue>)queue setCompletionQueue:variant == 2 ? dispatch_queue_create("scheduled-test", DISPATCH_QUEUE_SERIAL) : nil];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            auto entered = dispatch_semaphore_create(0), release = dispatch_semaphore_create(0);
            auto returned = dispatch_semaphore_create(0);
            std::atomic<unsigned> scheduledCount{0}, completedCount{0};
            auto scheduled = &scheduledCount, completed = &completedCount;
            [cb addScheduledHandler:^(id<MTLCommandBuffer> command) {
                // This also catches callbacks deferred to Completed by the frontend.
                if (command.status == MTLCommandBufferStatusScheduled) ++*scheduled;
            }];
            [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
                ++*completed;
                dispatch_semaphore_signal(entered);
                dispatch_semaphore_wait(release, deadline());
            }];
            id<MTLBlitCommandEncoder> blit = nil;
            if (variant == 4) {
                // M4.8 GAP-5: IOSurface-writing CB waits for GPU completion directly without deadlocking on blocked _handlers.
                auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
                rp.colorAttachments[0].texture = surfTex;
                rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 1, 0, 1);
                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                auto re = [cb renderCommandEncoderWithDescriptor:rp];
                [re endEncoding];
            } else {
                blit = [cb blitCommandEncoder];
                if (variant == 1) {
                    // A frontend encoding failure has no scheduling event to announce.
                    [blit fillBuffer:(id<MTLBuffer>)nothing() range:NSMakeRange(0, 16) value:0];
                } else {
                    [blit fillBuffer:buffer range:NSMakeRange(0, 256) value:0x5a];
                }
                if (variant != 3) [blit endEncoding];   // variant 3: runtime refuses commit with an encoder open
            }
            [cb commit];
            if (dispatch_semaphore_wait(entered, deadline())) {std::puts("FAIL completion never arrived");return 1;}
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
                [cb waitUntilScheduled];
                dispatch_semaphore_signal(returned);
            });
            const bool independent = dispatch_semaphore_wait(returned, dispatch_time(DISPATCH_TIME_NOW, 300 * NSEC_PER_MSEC)) == 0;
            uint32_t surfPixel = 0;
            if (variant == 4 && independent) {
                IOSurfaceLock(surface, kIOSurfaceLockReadOnly, nullptr);
                surfPixel = *(const uint32_t *)IOSurfaceGetBaseAddress(surface);
                IOSurfaceUnlock(surface, kIOSurfaceLockReadOnly, nullptr);
            }
            dispatch_semaphore_signal(release);
            if (!independent && dispatch_semaphore_wait(returned, deadline())) {std::puts("FAIL scheduled wait stuck");return 1;}
            [cb waitUntilCompleted];
            if (variant == 3) [blit endEncoding];
            if (!independent || completedCount != 1 || scheduledCount != (refused ? 0u : 1u) ||
                cb.status != (refused ? MTLCommandBufferStatusError : MTLCommandBufferStatusCompleted) ||
                (variant == 4 && surfPixel != 0xff00ff00u)) {
                std::printf("FAIL variant=%u independent=%d scheduled=%u completed=%u status=%lu surf=0x%08x\n",
                    variant, independent, scheduledCount.load(), completedCount.load(), (unsigned long)cb.status, surfPixel);
                return 1;
            }
        }
        if (!callerMonitor(queue, buffer)) return 1;
        CFRelease(surface);
        std::puts("PASS: scheduling precedes completion on runtime/serial queues; scheduled waits ignore blocked completed handlers; frontend/runtime refusals announce no scheduling");
    }
}
