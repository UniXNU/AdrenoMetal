#!/usr/bin/env python3
"""Execute actual disown with a caller-held ObjC monitor and counted surfaces."""
import argparse
from pathlib import Path
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[1] / 'NativeBridgeMetalFrontend.mm')
args = parser.parse_args()
source = args.source.read_text()
start = source.index('- (void)disown {')
end = source.index('\n- (void)watchTexture:', start)
method = source[start:end]
peer = r'''
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <mutex>
#include <new>
#include <thread>
#include <vector>
extern "C" id class_createInstance(Class, unsigned long);
using NSUInteger=unsigned long;
constexpr bool NO=false;
struct Surface {unsigned refs=1,uses=0;std::mutex *lock=nullptr;};
using IOSurfaceRef=Surface *;
static void checkUnlocked(Surface *s) {
    if(!s->lock->try_lock())std::abort();
    s->lock->unlock();
}
static void IOSurfaceDecrementUseCount(Surface *s){checkUnlocked(s);if(!s->uses)std::abort();--s->uses;}
static void CFRelease(Surface *s){checkUnlocked(s);if(s->refs<2)std::abort();--s->refs;}
struct Enumeration {NSUInteger state;id *itemsPtr;NSUInteger *mutationsPtr;NSUInteger extra[5];};
__attribute__((objc_root_class))
@interface NBObject {Class isa;@public unsigned releases;}
+ (id)new;
- (bool)purgeHold:(bool)hold;
@end
@implementation NBObject
+ (id)new{return class_createInstance(self,0);}
- (bool)purgeHold:(bool)hold {if(hold)std::abort();++releases;return true;}
@end
__attribute__((objc_root_class))
@interface Owners {Class isa;@public id item;NSUInteger mutation;}
+ (id)new;
- (void)removeAllObjects;
- (NSUInteger)countByEnumeratingWithState:(Enumeration *)s objects:(id *)objects count:(NSUInteger)n;
@end
@implementation Owners
+ (id)new{return class_createInstance(self,0);}
- (void)removeAllObjects{item=(id)0;}
- (NSUInteger)countByEnumeratingWithState:(Enumeration *)s objects:(id *)objects count:(NSUInteger)n {
    (void)objects;(void)n;
    if(s->state || !item)return 0;
    s->state=1;s->itemsPtr=&item;s->mutationsPtr=&mutation;return 1;
}
@end
struct Memo {unsigned clears=0;void clear(){++clears;}};
__attribute__((objc_root_class))
@interface NBCommandBuffer {
    Class isa;
@public
    std::mutex _surfaceUseLock;
    std::vector<IOSurfaceRef> _countedSurfaces;
    Owners *_resourceOwners;
    Memo _ownMemo;
}
+ (id)new;
- (void)disown;
@end
@implementation NBCommandBuffer
+ (id)new{return class_createInstance(self,0);}
METHOD
@end
int main() {
    unsigned failures=0;
    for(bool withSurfaces : {false,true}) {
        NBCommandBuffer *command=[NBCommandBuffer new];
        new (&command->_surfaceUseLock) std::mutex;
        new (&command->_countedSurfaces) std::vector<IOSurfaceRef>;
        new (&command->_ownMemo) Memo;
        NBObject *resource=[NBObject new];
        command->_resourceOwners=[Owners new];command->_resourceOwners->item=resource;
        Surface a{3,2,&command->_surfaceUseLock},b{2,1,&command->_surfaceUseLock};
        if(withSurfaces)command->_countedSurfaces={&a,&a,&b};
        std::mutex doneLock;std::condition_variable changed;bool done=false,returned=false;
        std::thread complete;
        @synchronized(command) {
            complete=std::thread([&]{
                [command disown];
                std::lock_guard<std::mutex> lock(doneLock);done=true;changed.notify_all();
            });
            std::unique_lock<std::mutex> lock(doneLock);
            returned=changed.wait_for(lock,std::chrono::milliseconds(400),[&]{return done;});
        }
        complete.join();
        [command disown]; // A later dealloc must not release the same leases twice.
        bool balanced=!withSurfaces || (a.refs==1 && a.uses==0 && b.refs==1 && b.uses==0);
        if(!returned || !balanced || resource->releases!=1 || !command->_countedSurfaces.empty() || command->_ownMemo.clears!=2) {
            std::printf("FAIL disown: surfaces=%d returned=%d balanced=%d resource releases=%u\n",
                withSurfaces,returned,balanced,resource->releases);++failures;
        }
    }
    if(failures)return 1;
    std::puts("PASS: actual disown completes under caller-held monitor with empty and shared surface leases; references balance once and releases run outside private lock");
}
'''
with tempfile.TemporaryDirectory(prefix='surface-retirement-monitor-') as directory:
    path = Path(directory)
    (path / 'monitor.mm').write_text(peer.replace('METHOD', method))
    subprocess.run(['clang++', '-std=c++17', '-fobjc-runtime=gcc', '-pthread', '-Wall', '-Wextra',
                    '-Werror', str(path / 'monitor.mm'), '-lobjc', '-o', str(path / 'monitor')], check=True)
    raise SystemExit(subprocess.run([str(path / 'monitor')], timeout=5).returncode)
