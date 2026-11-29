#!/usr/bin/env python3
"""Run the frontend's actual didSchedule method with a caller-held ObjC monitor.

Linux needs clang++ and libobjc. Small Foundation/dispatch peers supply only the
array snapshot and completion notification, without a Vulkan driver or Apple OS.
The optional --source lets the same reproducer check the previous frontend.
"""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[1] / 'NativeBridgeMetalFrontend.mm')
args = parser.parse_args()
source = args.source.read_text()
start = source.index('- (void)didSchedule {')
end = source.index('\n// After completion', start)
method = source[start:end]

peer = r'''
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <mutex>
#include <new>
#include <thread>
extern "C" id class_createInstance(Class, unsigned long);
// Blocks stay on their creating stack; no peer copies or disposes a block.
extern "C" { void *_NSConcreteStackBlock[32]; }
extern "C" void _Block_object_assign(void *to, const void *from, int) {*(const void **)to=from;}
extern "C" void _Block_object_dispose(const void *, int) {}
using NSUInteger=unsigned long;
constexpr bool YES=true;
#define nil ((id)0)
struct Enumeration {NSUInteger state;id *itemsPtr;NSUInteger *mutationsPtr;NSUInteger extra[5];};
@protocol MTLCommandBuffer @end
using MTLCommandBufferHandler=void (^)(id<MTLCommandBuffer>);
__attribute__((objc_root_class))
@interface NSArray {
    Class isa;
@public
    id item;
    NSUInteger mutation;
}
+ (id)new;
- (id)copy;
- (void)removeAllObjects;
- (NSUInteger)countByEnumeratingWithState:(Enumeration *)state objects:(id *)objects count:(NSUInteger)count;
@end
@implementation NSArray
+ (id)new {return class_createInstance(self,0);}
- (id)copy {NSArray *snapshot=[NSArray new];snapshot->item=item;return snapshot;}
- (void)removeAllObjects {item=(id)0;}
- (NSUInteger)countByEnumeratingWithState:(Enumeration *)state objects:(id *)objects count:(NSUInteger)count {
    (void)objects;(void)count;
    if(state->state || !item)return 0;
    state->state=1;state->itemsPtr=&item;state->mutationsPtr=&mutation;return 1;
}
@end
struct Group {
    std::mutex lock;
    std::condition_variable changed;
    unsigned leaves=0;
};
static void dispatch_group_leave(Group *group) {
    std::lock_guard<std::mutex> guard(group->lock);++group->leaves;group->changed.notify_all();
}
struct CommitRecord {uint32_t index=0;uint64_t scheduledUs=0;};
static std::mutex gCommitLock;
static CommitRecord gCommitRing[32];
static uint64_t nowUs(){return 1;}
__attribute__((objc_root_class))
@interface NBCommandBuffer <MTLCommandBuffer> {
    Class isa;
@public
    std::mutex _callbackLock;
    std::atomic<bool> _schedulingDelivered;
    NSArray *_scheduledHandlers;
    Group *_schedulingHandlers;
}
+ (id)new;
- (uint64_t)committedUs;
- (uint32_t)commitIndex;
- (void)didSchedule;
@end
@implementation NBCommandBuffer
+ (id)new {return class_createInstance(self,0);}
- (uint64_t)committedUs{return 0;}
- (uint32_t)commitIndex{return 0;}
METHOD
@end
int main() {
    for(bool withHandler : {false,true}) {
        NBCommandBuffer *command=[NBCommandBuffer new];
        // GNU libobjc does not run Apple's Objective-C++ ivar constructors.
        new (&command->_callbackLock) std::mutex;
        new (&command->_schedulingDelivered) std::atomic<bool>(false);
        command->_scheduledHandlers=[NSArray new];
        Group completed;command->_schedulingHandlers=&completed;
        std::atomic<unsigned> callbacks{0};auto calls=&callbacks;
        MTLCommandBufferHandler handler=^(id<MTLCommandBuffer> value) {
            // Acquiring the same private lock detects invocation under it.
            NBCommandBuffer *cb=(NBCommandBuffer *)value;
            std::lock_guard<std::mutex> guard(cb->_callbackLock);++*calls;
        };
        if(withHandler)command->_scheduledHandlers->item=(id)handler;
        bool returned=false;
        std::thread submit;
        @synchronized(command) {
            submit=std::thread([command]{[command didSchedule];});
            std::unique_lock<std::mutex> lock(completed.lock);
            returned=completed.changed.wait_for(lock,std::chrono::milliseconds(400),[&]{return completed.leaves==1;});
        }
        // Releasing the public monitor lets the old implementation unwind, so
        // the reproducer reports a failure rather than hanging the test runner.
        submit.join();
        if(!returned || completed.leaves!=1 || callbacks!=(withHandler?1u:0u) || !command->_schedulingDelivered) {
            std::printf("FAIL caller-held monitor: handler=%d returned=%d callbacks=%u leaves=%u\n",
                withHandler,returned,callbacks.load(),completed.leaves);return 1;
        }
    }
    std::puts("PASS: actual didSchedule returns under a caller-held monitor, with/without a handler; callbacks run outside the private lock");
}
'''
with tempfile.TemporaryDirectory(prefix='command-buffer-monitor-') as directory:
    path = Path(directory)
    (path / 'monitor.mm').write_text(peer.replace('METHOD', method))
    subprocess.run(['clang++', '-std=c++17', '-fblocks', '-fobjc-runtime=gcc', '-pthread',
                    '-Wall', '-Wextra', '-Werror', str(path / 'monitor.mm'), '-lobjc', '-o', str(path / 'monitor')], check=True)
    sys.exit(subprocess.run([str(path / 'monitor')], timeout=5).returncode)
