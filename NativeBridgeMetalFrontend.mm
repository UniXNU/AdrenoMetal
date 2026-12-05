// SPDX-License-Identifier: MIT
// Native Metal API frontend over the bridge (bridge/NativeMetalObjects.h): the metal2vulkan runtime on Turnip, on the Adreno 740 through
// NativeAdreno. Same shape as the offline frontend: the device is a dynamically allocated subclass of the target's own _MTLDevice that
// only adds this file's implementations; every other object is an own class answering the Metal protocol methods it implements.
// Every result comes from the runtime and the GPU: a refused call returns nil/NO with the runtime's reason, an encoder call the runtime
// refuses fails its command buffer (status Error, handlers run) instead of being dropped. A selector this frontend does not implement is
// reported through the missing-selector hook before the usual exception, so a hardware run names the gap.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurfaceRef.h>
#import <objc/runtime.h>
#import <objc/message.h>
#include "NativeRenderServer.h"
#include <os/log.h>
#include <algorithm>
#include <array>
#include <memory>
#include <deque>
#include <condition_variable>
#include <cmath>
#include <cstdarg>
#include <atomic>
#include <optional>
#include <mutex>
#include <set>
#include <pthread.h>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <sys/mman.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <mach-o/getsect.h>
#include <mach-o/loader.h>
#include <execinfo.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_act.h>
#include <mach/thread_policy.h>
#include <os/lock.h>
#include <string_view>
#include <type_traits>
#include <thread>

extern "C" int __ulock_wait(uint32_t operation, void *addr, uint64_t value, uint32_t timeout_us);
extern "C" int __ulock_wake(uint32_t operation, void *addr, uint64_t wake_value);
#include <fcntl.h>
#include <errno.h>
#include <unistd.h>
#include <dirent.h>
#include <sys/time.h>
#include <sys/sysctl.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/stat.h>
#include "bridge/NativeMetalObjects.h"
#include "SharedShaderCache.h"
#include "QueuePriority.h"
#include "RenderWorkerScheduling.h"
#include "NativeBridgeMetalFrontend.h"
#include "NativeGpuTrace.h"
#include "NativeGpuLatency.h"

extern "C" void sys_dcache_flush(void *start, size_t length);

static NmbDevice *gDevice;
static std::string gLoaderPath;   // the Turnip library the runtime loaded (its own handle is local to it)
static char gPhase1LoaderPath[PATH_MAX]; // immortal POD copy for atexit/background phase1 flushes
static id gDeviceObject;
static bool (*gFrameTransport)(uint32_t,const void *,uint32_t);
static std::atomic<uint64_t> gFrameNumber{0};
// The kernel trace (gpu-trace=1) takes only the identities of the render, encode and completion threads, which the kernel's
// CPU sampler follows. Everything else of this process goes to the frame trace file.
static bool gpuTraceOn(){static const bool on=getenv("SHENG_GPU_TRACE")!=nullptr;return on;}
static void traceRuntimeWide(uint64_t,uint32_t,uint32_t);
static void frameRuntime(uint32_t event,uint64_t id,uint64_t a,uint64_t b){if(event==39 && a>=40 && native_gpu_latency_stage((uint32_t)a))traceRuntimeWide(id,(uint32_t)a,(uint32_t)b);}

// DEBUG (the guest's memory corruption, 2026-10-26): with NATIVE_METAL_ABORT_PROBE=1 in its environment, a process that aborts
// (a __stack_chk_fail among them) or faults (SIGSEGV, SIGBUS) first writes to its standard error whether the stack guard changed
// since this library loaded, the words around the guard, the thread's registers with, for each one that points at mapped
// memory, the first words there and how many of the 512 words of its 4 KiB page are zero (a page the kernel dropped reads all
// zero), and the thread's frames (fp, lr and the 12 words below each fp, where a frame keeps its copy of the guard).
extern "C" uintptr_t __stack_chk_guard;
static uintptr_t gGuardAtLoad;
static char *probeHex(char *at, uint64_t value) {
 for (int i = 15; i >= 0; --i) *at++ = "0123456789abcdef"[(value >> (i * 4)) & 0xf];
 return at;
}
static char *probeText(char *at, const char *text) {while (*text) *at++ = *text++; return at;}
extern "C" kern_return_t mach_vm_region(vm_map_read_t, mach_vm_address_t *, mach_vm_size_t *, vm_region_flavor_t, vm_region_info_t,
                                        mach_msg_type_number_t *, mach_port_t *);
// Whether [address, address + 4096) is mapped readable.
static bool probeReadable(uint64_t address) {
 mach_vm_address_t start = address & ~4095ull; mach_vm_size_t size = 0;
 vm_region_basic_info_data_64_t info; mach_msg_type_number_t count = VM_REGION_BASIC_INFO_COUNT_64; mach_port_t object = MACH_PORT_NULL;
 if (mach_vm_region(mach_task_self(), &start, &size, VM_REGION_BASIC_INFO_64, (vm_region_info_t)&info, &count, &object)) return false;
 return start <= (address & ~4095ull) && (address & ~4095ull) + 4096 <= start + size && (info.protection & VM_PROT_READ);
}
static void abortProbe(int signal, siginfo_t *si, void *context) {
 char line[512], *at = line;
 at = probeText(at, "native-metal abort probe: signal "); *at++ = char('0' + signal / 10); *at++ = char('0' + signal % 10);
 at = probeText(at, " address "); at = probeHex(at, (uint64_t)(uintptr_t)si->si_addr); *at++ = '\n';
 (void)!write(2, line, (size_t)(at - line)); at = line;
#if defined(__aarch64__)
 const __darwin_arm_thread_state64 &ss = ((ucontext_t *)context)->uc_mcontext->__ss;
 for (int r = 0; r < 33; ++r) {
  const uint64_t value = r < 29 ? ss.__x[r] : r == 29 ? __darwin_arm_thread_state64_get_fp(ss) : r == 30 ? (uint64_t)(uintptr_t)__darwin_arm_thread_state64_get_lr_fptr(ss) : r == 31 ? __darwin_arm_thread_state64_get_sp(ss) : (uint64_t)(uintptr_t)__darwin_arm_thread_state64_get_pc_fptr(ss);
  at = line; at = probeText(at, "  r"); *at++ = char('0' + r / 10); *at++ = char('0' + r % 10); *at++ = ' ';
  at = probeHex(at, value & 0x0000ffffffffffffull);
  const uint64_t pointer = value & 0x0000ffffffffffffull;
  if (pointer >= 0x100000000ull && pointer < 0x1000000000ull && probeReadable(pointer)) {
   const volatile uint64_t *page = (const volatile uint64_t *)(pointer & ~4095ull);
   unsigned zero = 0;
   for (unsigned w = 0; w < 512; ++w) zero += !page[w];
   at = probeText(at, " zero words in its page ");
   *at++ = char('0' + zero / 100); *at++ = char('0' + zero / 10 % 10); *at++ = char('0' + zero % 10);
   at = probeText(at, ", at it:");
   const volatile uint64_t *word = (const volatile uint64_t *)(pointer & ~7ull);
   for (int i = 0; i < 4 && ((uint64_t)(uintptr_t)(word + i) & 4095) >= ((uint64_t)(uintptr_t)word & 4095); ++i) {*at++ = ' '; at = probeHex(at, word[i]);}
  }
  *at++ = '\n'; (void)!write(2, line, (size_t)(at - line));
 }
 at = line;
 at = probeText(at, "native-metal abort probe: stack guard now "); at = probeHex(at, __stack_chk_guard);
 at = probeText(at, ", at load "); at = probeHex(at, gGuardAtLoad); at = probeText(at, "; around it:");
 const volatile uintptr_t *guard = &__stack_chk_guard;
 for (int i = -4; i <= 4; ++i) {*at++ = ' '; at = probeHex(at, guard[i]);}
 *at++ = '\n'; (void)!write(2, line, (size_t)(at - line));
 uint64_t fp = __darwin_arm_thread_state64_get_fp(((ucontext_t *)context)->uc_mcontext->__ss);
 for (int frame = 0; frame < 8 && fp && !(fp & 7); ++frame) {
  if (!probeReadable(fp) || !probeReadable(fp - 96)) break;
  const volatile uint64_t *f = (const volatile uint64_t *)fp;
  at = line;
  at = probeText(at, "  frame "); *at++ = char('0' + frame);
  at = probeText(at, " fp "); at = probeHex(at, fp);
  at = probeText(at, " lr "); at = probeHex(at, f[1] & 0x0000ffffffffffffull);
  at = probeText(at, " below:");
  for (int i = 1; i <= 12; ++i) {*at++ = ' '; at = probeHex(at, f[-i]);}
  *at++ = '\n'; (void)!write(2, line, (size_t)(at - line));
  fp = f[0];
  if (!probeReadable(fp)) break;
 }
#else
 (void)context; (void)probeReadable; (void)gGuardAtLoad;
#endif
 if (signal != SIGABRT) {   // the fault happens again, unhandled: the crash report as before
  struct sigaction fallback = {}; fallback.sa_handler = SIG_DFL; sigaction(signal, &fallback, nullptr);
 }
}
// NATIVE_METAL_TIMING=1: the telemetry table (where the CPU side's time went: pipelines, libraries, compiles and the shader cache)
// written to standard error every 20 s (an app the system ends at the end of a test never reaches atexit).
extern "C" size_t native_bridge_metal_telemetry(char *out,size_t size);
static void *reportTiming(void *) {
 static char table[6144];
 for(;;) {
  sleep(20);
  const size_t length=native_bridge_metal_telemetry(table,sizeof table);
  const char *title="native-metal timing:\n";
  (void)!write(2,title,strlen(title));(void)!write(2,table,length);
 }
}
__attribute__((constructor)) static void installTimingReport() {
 if(!getenv("NATIVE_METAL_TIMING"))return;
 pthread_t thread;
 if(!pthread_create(&thread,nullptr,reportTiming,nullptr))pthread_detach(thread);
}
__attribute__((constructor)) static void installAbortProbe() {
 if (!getenv("NATIVE_METAL_ABORT_PROBE")) return;
 gGuardAtLoad = __stack_chk_guard;
 struct sigaction action = {};
 action.sa_sigaction = abortProbe; action.sa_flags = SA_SIGINFO;
 sigaction(SIGABRT, &action, nullptr); sigaction(SIGSEGV, &action, nullptr); sigaction(SIGBUS, &action, nullptr);
}
static uint64_t gRegistryID;
static NSString *gName;
static void (*gMissing)(const char *, const char *);

// What this device has been asked and refused, for the plugin's status line (native_bridge_metal_status): commits, render/compute pipelines made,
// refusals, and the last two refusals' texts. Counters only; nothing here changes a result.
static std::atomic<uint64_t> gCommits,gCommitFailures,gPipelines,gProblems,gCompleted,gWaitTimeouts;
// What the render server actually asks of the GPU (int-141: 59 commits in 200 s, and a desktop that behaves like CPU compositing): render passes,
// draws, the pixels of their first colour attachment, compute dispatches, blits and the largest pass (pixels).
static std::atomic<uint64_t> gPasses,gDraws,gPassPixels,gDispatches,gBlits,gBiggestPass,gFullScreenPasses;
// What the screen-size passes (2 Mpx and up) could draw on, for the SA row: how many ended, of them those whose draws' scissors reach
// 90 % of the target and those that drew nothing, and the pixels of the targets and of the scissors' bounding boxes. A bound from above:
// a draw may cover less than its scissor, and a pass that never sets one counts whole.
static std::atomic<uint64_t> gTileDispatches,gTilePipelines;   // tile dispatches encoded and tile pipeline states made (the SA row)
static std::atomic<uint64_t> gBigPassesEnded,gBigPassesWhole,gBigPassesEmpty,gBigPassTargetPixels,gBigPassScissorPixels;
// Where the time goes on the CPU side of the bridge: pipeline, library and function creation (count, total and slowest, in microseconds), and the
// last commits with what each held and how long the GPU took (commit to completion).
static uint64_t nowUs() {return clock_gettime_nsec_np(CLOCK_UPTIME_RAW)/1000;}
struct Timed {std::atomic<uint64_t> count{0},total{0},slowest{0};
 void add(uint64_t began){const uint64_t took=nowUs()-began;count++;total+=took;uint64_t seen=slowest.load();while(took>seen && !slowest.compare_exchange_weak(seen,took)){}}};
static Timed gTimePipeline,gTimeLibrary,gTimeFunction,gTimeEncodeToCommit;
// Where a frame's time goes, as histograms over power-of-two millisecond buckets (<1, <2, <4 ... <256, more): commit to completion of the
// command buffers that hold a full-screen pass (a frame's), of every other one, and a frame's encoding (creation to commit).
static std::atomic<uint64_t> gHistFrameGpu[10],gHistOtherGpu[10],gHistFrameEncode[10];
static void histAdd(std::atomic<uint64_t> *bins,uint64_t us) {unsigned b=0;const uint64_t ms=us/1000;while(b<9 && ms>=(1ull<<b))++b;bins[b]++;}
static Timed gTimeCompile;                     // the system compiler's requests (codeGenRequest), the shader cache's misses
static std::atomic<uint64_t> gCompileCached;   // requests the shader cache answered
static Timed gTimeWaitScheduled,gTimeWaitCompleted;
static Timed gTimeResourceWait;
static std::atomic<uint64_t> gResourceChecks,gResourceSkipped;
static Timed gTimeSurfaceFlush;
static std::atomic<uint64_t> gSurfaceFlushBytes,gSurfaceFlushDuplicates;
struct EncodedWork {uint32_t passes,draws,dispatches,blits;uint64_t pixels;};
struct CommitRecord {uint64_t committedUs=0,callbackUs=0,ageUs=0;int64_t scheduledUs=-1;uint32_t index=0;EncodedWork work={};};
static CommitRecord gCommitRing[32];
// Where the time between two render commits goes, by how long that interval was: [0] under 11 ms, [1] to 16.7, [2] to 33, [3] to 200 ms
// (longer ones are idle). pg = the earlier render buffer's commit-to-callback, enc = this buffer's creation-to-commit, res = what is left
// (negative when the two overlapped), kpx = the earlier one's thousands of pixels, hv = how many earlier ones were over 30 Mpx.
// ---- frame trace: one record per command buffer and per wait, appended to a file by a writer thread ----
// The file is read by the kernel's diagnostic export (BootDiagExport.c lists it), so a hang or a reset still leaves everything up to then.
// 72-byte records: type 1 command buffer {idx, t0 created, t1 committed, t2 scheduled (0: unknown), t3 completion callback, a passes, b draws,
// c thousands of pixels, d blits, tid creator thread, cpu0/cpu1 its cumulative CPU microseconds at creation and at commit, tid2 committing
// thread}; type 2 waitUntilCompleted {t0 begin, t1 end, tid, a caller (low 32 bits), cpu0 the thread's CPU time at the start, cpu1 at the end};
// type 3 the same for waitUntilScheduled; type 4 a thread's name {tid, 24 characters in t0..t2}; type 0 the file's first record {t0 nowUs() now, t1 wall clock microseconds, b process id, c wall clock
// seconds, d format version 2}; type 7 a render pass from Turnip's ring (tu_pass_ring_read) {t0 recorded, t1 its sequence, a width | height << 16, b mode (0 GMEM, 1 SYSMEM
// by the autotuner, 2 SYSMEM otherwise) | colour attachments << 8 | flags (1 mutable view, 2 linear, 4 unpadded, 8 loaded, 16 stored, 32 FDM) << 16 | the first colour
// attachment's view swap << 24, c draws | VkFormat << 16, d thousands of pixels, t2/t3 when the GPU began and ended it in microseconds of its always-on counter (0: not
// run when read; read 300 ms after it was recorded)}; type 8 a kernel submission from the Turnip kmd's ring (tu_darwin_submit_ring_read) {t0 when
// it began, t1 its sequence, a the kernel fence, b microseconds waiting for an unsubmitted sync, c microseconds in the kernel calls, d of those waiting for ring space,
// cpu0 busy answers | chunks << 16 | indirect buffers << 24}; type 12 a runtime command buffer stage (nmb_stage_ring_read, bridge patch 0022) {t0 when (us of the
// uptime clock), t1 the command buffer's id (its shared state's address; 0 the scheduler thread), a stage, b arg, c sequence}. Times are nowUs().
struct TraceRec {uint32_t type,idx;uint64_t t0,t1,t2,t3;uint32_t a,b,c,d,tid,cpu0,cpu1,tid2;};
static_assert(sizeof(TraceRec)==72,"trace record");
static TraceRec gTrace[16384];
static std::atomic<uint32_t> gTraceHead{0};
static std::atomic<bool> gTraceStarted{false};
// What this process's queues asked for with setGPUPriority:/setBackgroundGPUPriority: and how many of those reached the driver.
static std::atomic<uint32_t> gAskFg{0xffffffffu},gAskBg{0xffffffffu},gAskCount{0},gAskSent{0};
static bool nbForwardPriority(uint32_t foreground,uint32_t background);
static NBQueuePriorities gQueuePriorities;
static std::mutex gPriorityLock;
// Every diagnostic of this process (the frame trace, the sampler, Turnip's pass stamps and submission ring, the runtime's stage ring) runs only
// with SHENG_DIAG set, which the plugin sets from the boot argument diag=1 before the device opens (NativeAdrenoMetalPlugin.mm).
// M4.8 R2-4: Unified hot-path diagnostic bitmask (one relaxed load + branch replaces 5 separate __cxa_guard / atomic checks on 16M+ Metal calls).
enum { kHotDiagDiag = 1 << 0, kHotDiagCpuProf = 1 << 1, kHotDiagDump = 1 << 2, kHotDiagDrawStats = 1 << 3 };
static std::atomic<int> gHotDiagBits{-1};
static uint32_t gDumpFirst = 0, gDumpCount = 0;
static __attribute__((noinline)) int initHotDiagBits() {
 static std::mutex lock;
 std::lock_guard<std::mutex> g(lock);
 int v = gHotDiagBits.load(std::memory_order_acquire);
 if (v >= 0) return v;
 int bits = 0;
 if (getenv("SHENG_DIAG") != nullptr) bits |= kHotDiagDiag;
 const char *prof = getenv("METAL2VULKAN_CPU_PROF");
 if (prof && strcmp(prof, "1") == 0) bits |= kHotDiagCpuProf;
 unsigned first = 0, count = 0;
 const char *dump = getenv("NATIVE_METAL_DUMP_CB");
 if (dump && sscanf(dump, "%u:%u", &first, &count) >= 1 && first != 0) {
  gDumpFirst = first;
  gDumpCount = count ? count : 1u;
  bits |= kHotDiagDump;
 }
 if (access("/private/var/ngpu/debug/draw-stats", F_OK) == 0) bits |= kHotDiagDrawStats;
 gHotDiagBits.store(bits, std::memory_order_release);
 return bits;
}
static inline int hotDiagBits() {
 int v = gHotDiagBits.load(std::memory_order_relaxed);
 return __builtin_expect(v < 0, 0) ? initHotDiagBits() : v;
}
static inline bool diagOn() { return __builtin_expect((hotDiagBits() & kHotDiagDiag) != 0, 0); }
static inline bool cpuProfOn() { return __builtin_expect((hotDiagBits() & kHotDiagCpuProf) != 0, 0); }
static inline bool drawStatsOn() { return __builtin_expect((hotDiagBits() & kHotDiagDrawStats) != 0, 0); }
static inline uint64_t cpuProfNowNs() {return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);}
static inline uint64_t cpuProfThreadCpuNs() {return clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);}
struct CpuProfFront {
 bool active=false;
 uint64_t callerStartNs=0,callerCpuStartNs=0,callerCommitNs=0,callerCpuCommitNs=0;
 uint64_t metalStartNs=0,callerMetalNs=0;
 uint64_t noteFmtStartNs=0,flushStartNs=0,flushCallsStart=0,endEncFlushStart=0;
 uint64_t objcOwnNs=0,objcOwnCalls=0,objcNoteFmtNs=0,objcMakeEncNs=0;
 uint64_t objcFlushNs=0,objcFlushCalls=0,objcEndEncFlushes=0,flushSurfacesNs=0;
 uint64_t encQueueWaitNs=0,encWallNs=0,encCpuNs=0,encBatches=0;
};
static thread_local uint64_t tCpuProfNoteFmtNs=0,tCpuProfFlushNs=0,tCpuProfFlushCalls=0,tCpuProfEndEncFlushes=0;
static thread_local uint64_t tCpuProfMetalNs=0;
static thread_local uint32_t tCpuProfMetalDepth=0;
struct MetalTimeScope {
 bool active;
 bool entered;
 uint64_t t0;
 inline MetalTimeScope() : active(false), entered(false), t0(0) {
  if (__builtin_expect(cpuProfOn(), 0)) {
   entered = true;
   if (tCpuProfMetalDepth++ == 0) {
    active = true;
    t0 = cpuProfNowNs();
   }
  }
 }
 inline ~MetalTimeScope() {
  if (__builtin_expect(entered, 0)) {
   if (active) tCpuProfMetalNs += (cpuProfNowNs() - t0);
   tCpuProfMetalDepth--;
  }
 }
};
// Single-writer counters updated strictly on gEncodeThread between consecutive CB submits.
struct EncThreadProfState {
 uint64_t queueWaitNs=0,wallNs=0,cpuNs=0,batches=0;
 uint64_t curBatchWallStartNs=0,curBatchCpuStartNs=0;
 uint64_t snapQueueWaitNs=0,snapWallNs=0,snapCpuNs=0,snapBatches=0;
};
static EncThreadProfState gEncProf;
struct CpuProfTier {
 uint64_t submits=0,passes=0,vkBegins=0,draws=0,vkSetCalls=0,vkBarriers=0;
 uint64_t callerWallNs=0,callerCpuNs=0,callerMetalNs=0,objcOwnNs=0,objcOwnCalls=0,objcNoteFmtNs=0,objcMakeEncNs=0;
 uint64_t objcFlushNs=0,objcFlushCalls=0,objcEndEncFlushes=0,flushSurfacesNs=0;
 uint64_t encQueueWaitNs=0,encWallNs=0,encCpuNs=0,encBatches=0;
 uint64_t m2vPassBeginNs=0,m2vStateDescNs=0,m2vBarrierPlanNs=0,m2vPassEndNs=0,m2vFinishNs=0,obs3RecordNs=0;
 uint64_t tuBeginNs=0,tuBindSetNs=0,tuDrawNs=0,tuBarrierNs=0,tuEndNs=0,tuEndCbNs=0,tuQueueSubmitNs=0;
 uint64_t m2vRecCpuNs=0,m2vSubCpuNs=0;
};
struct CpuProfSample {
 uint64_t uptimeUs=0,submitSeq=0,passes=0,vkBegins=0,draws=0,vkSetCalls=0,vkBarriers=0;
 uint64_t callerWallUs=0,callerCpuUs=0,callerMetalUs=0,objcOwnUs=0,objcOwnCalls=0,objcNoteFmtUs=0,objcMakeEncUs=0;
 uint64_t objcFlushUs=0,objcFlushCalls=0,objcEndEncFlushes=0,flushSurfacesUs=0;
 uint64_t encQueueWaitUs=0,encWallUs=0,encCpuUs=0,encBatches=0;
 uint64_t m2vPassBeginUs=0,m2vStateDescUs=0,m2vBarrierPlanUs=0,m2vPassEndUs=0,m2vFinishUs=0,obs3RecordUs=0;
 uint64_t tuBeginUs=0,tuBindSetUs=0,tuDrawUs=0,tuBarrierUs=0,tuEndUs=0,tuEndCbUs=0,tuQueueSubmitUs=0;
 uint64_t m2vRecCpuUs=0,m2vSubCpuUs=0;
};
static constexpr size_t kCpuProfMaxSamples=128;
static std::mutex gCpuProfLock;
static CpuProfTier gCpuProfTiers[4]={};
static CpuProfSample gCpuProfSamples[kCpuProfMaxSamples]={};
static size_t gCpuProfSampleCount=0;
static uint64_t gCpuProfLastSampleUs=0;
static void cpuProfRecordCompleted(const CpuProfFront &f,const uint64_t m[24]) {
 const uint64_t passes=m[0];
 if(!passes && !m[2])return;
 const unsigned tier=passes<=8?0:(passes<=50?1:(passes<=110?2:3));
 const uint64_t cWall=(f.callerCommitNs>=f.callerStartNs)?(f.callerCommitNs-f.callerStartNs):0;
 const uint64_t cCpu=(f.callerCpuCommitNs>=f.callerCpuStartNs)?(f.callerCpuCommitNs-f.callerCpuStartNs):0;
 std::lock_guard<std::mutex> lock(gCpuProfLock);
 CpuProfTier &t=gCpuProfTiers[tier];
 t.submits+=1;t.passes+=passes;t.vkBegins+=m[1];t.draws+=m[2];t.vkSetCalls+=m[3];t.vkBarriers+=m[4];
 t.callerWallNs+=cWall;t.callerCpuNs+=cCpu;t.callerMetalNs+=f.callerMetalNs;t.objcOwnNs+=f.objcOwnNs;t.objcOwnCalls+=f.objcOwnCalls;
 t.objcNoteFmtNs+=f.objcNoteFmtNs;t.objcMakeEncNs+=f.objcMakeEncNs;
 t.objcFlushNs+=f.objcFlushNs;t.objcFlushCalls+=f.objcFlushCalls;t.objcEndEncFlushes+=f.objcEndEncFlushes;
 t.flushSurfacesNs+=f.flushSurfacesNs;
 t.encQueueWaitNs+=f.encQueueWaitNs;t.encWallNs+=f.encWallNs;t.encCpuNs+=f.encCpuNs;t.encBatches+=f.encBatches;
 t.m2vPassBeginNs+=m[5];t.m2vStateDescNs+=m[6];t.m2vBarrierPlanNs+=m[7];t.m2vPassEndNs+=m[8];t.m2vFinishNs+=m[9];
 t.tuBeginNs+=m[10];t.tuBindSetNs+=m[11];t.tuDrawNs+=m[12];t.tuBarrierNs+=m[13];t.tuEndNs+=m[14];
 t.tuEndCbNs+=m[15];t.tuQueueSubmitNs+=m[16];
 t.m2vRecCpuNs+=m[20];t.m2vSubCpuNs+=m[21];t.obs3RecordNs+=m[22];
 // Time-spread heavy-frame samples (passes>=20) across the full boot so later Obs5Bench runs never overwrite desktop scenes.
 const uint64_t upUs=m[19]?m[19]:(m[18]?m[18]:nowUs());
 if(passes>=20 && gCpuProfSampleCount<kCpuProfMaxSamples &&
    (gCpuProfSampleCount<8 || upUs>=gCpuProfLastSampleUs+1500000ull)) {
  gCpuProfLastSampleUs=upUs;
  CpuProfSample &s=gCpuProfSamples[gCpuProfSampleCount++];
  s.uptimeUs=upUs;s.submitSeq=m[17];s.passes=passes;s.vkBegins=m[1];s.draws=m[2];s.vkSetCalls=m[3];s.vkBarriers=m[4];
  s.callerWallUs=cWall/1000;s.callerCpuUs=cCpu/1000;s.callerMetalUs=f.callerMetalNs/1000;s.objcOwnUs=f.objcOwnNs/1000;s.objcOwnCalls=f.objcOwnCalls;
  s.objcNoteFmtUs=f.objcNoteFmtNs/1000;s.objcMakeEncUs=f.objcMakeEncNs/1000;
  s.objcFlushUs=f.objcFlushNs/1000;s.objcFlushCalls=f.objcFlushCalls;s.objcEndEncFlushes=f.objcEndEncFlushes;
  s.flushSurfacesUs=f.flushSurfacesNs/1000;
  s.encQueueWaitUs=f.encQueueWaitNs/1000;s.encWallUs=f.encWallNs/1000;s.encCpuUs=f.encCpuNs/1000;s.encBatches=f.encBatches;
  s.m2vPassBeginUs=m[5]/1000;s.m2vStateDescUs=m[6]/1000;s.m2vBarrierPlanUs=m[7]/1000;s.m2vPassEndUs=m[8]/1000;s.m2vFinishUs=m[9]/1000;
  s.tuBeginUs=m[10]/1000;s.tuBindSetUs=m[11]/1000;s.tuDrawUs=m[12]/1000;s.tuBarrierUs=m[13]/1000;s.tuEndUs=m[14]/1000;
  s.tuEndCbUs=m[15]/1000;s.tuQueueSubmitUs=m[16]/1000;
  s.m2vRecCpuUs=m[20]/1000;s.m2vSubCpuUs=m[21]/1000;s.obs3RecordUs=m[22]/1000;
 }
}
static uint32_t threadCpuUs() {
 thread_basic_info_data_t info;mach_msg_type_number_t count=THREAD_BASIC_INFO_COUNT;
 if(thread_info(pthread_mach_thread_np(pthread_self()),THREAD_BASIC_INFO,(thread_info_t)&info,&count)!=KERN_SUCCESS)return 0;
 return (uint32_t)((uint64_t)(info.user_time.seconds+info.system_time.seconds)*1000000ull+(uint64_t)(info.user_time.microseconds+info.system_time.microseconds));
}
static uint32_t threadIdLow() {uint64_t id=0;pthread_threadid_np(NULL,&id);return (uint32_t)id;}
static bool traceWanted() {static const bool on=diagOn() && nativeIsRenderServer();return on;}
static void tracePush(const TraceRec &rec) {
 if(!traceWanted())return;
 if(rec.type==12 && (rec.a>=40 || !native_gpu_latency_stage(rec.a)))return;
 if(rec.type==9 || rec.type==10 || rec.type==11)return;
 const uint32_t at=gTraceHead.fetch_add(1);
 gTrace[at%16384]=rec;
 gTrace[at%16384].idx=rec.type==1?rec.idx:at;
}
// The runtime's compact stage ring has a 16-bit argument. Keep memory sizes and
// handle halves directly from its full-width diagnostic hook in the file.
static void traceRuntimeWide(uint64_t id,uint32_t stage,uint32_t argument) {
 TraceRec rec{};rec.type=22;rec.t0=nowUs();rec.t1=id;rec.a=stage;rec.b=argument;tracePush(rec);
}
static thread_local uint64_t tEncodeBatchId;
static void traceThread(uint32_t role) {
 if(!diagOn() || !gpuTraceOn() || !gFrameTransport)return;
 uint64_t tid=0;pthread_threadid_np(nullptr,&tid);
 static std::atomic<uint64_t> seen[128];const uint64_t key=(tid<<2)|role;
 for(auto &slot:seen) {
  uint64_t value=slot.load();if(value==key)return;
  if(!value && slot.compare_exchange_strong(value,key)) {
   NativeGpuTraceRecord rec{};rec.event=GpuTraceThread;rec.value[0]=tid;rec.value[1]=role;
   pthread_getname_np(pthread_self(),(char *)&rec.value[2],32);(void)gFrameTransport(NativeGpuTraceMethod,&rec,sizeof(rec));return;
  }
 }
}
// Types 14/15 persist CPU-side phases beside runtime stages in frames.trace.
static void frontStage(uint64_t command,uint64_t commit,uint32_t phase,uint64_t bytes=0,uint32_t surfaces=0) {
 if(!diagOn())return;
 uint64_t tid=0;pthread_threadid_np(nullptr,&tid);
 TraceRec rec={};rec.type=15;rec.t0=nowUs();rec.t1=command;rec.t2=commit;rec.t3=tEncodeBatchId;
 rec.a=phase;rec.b=(uint32_t)tid;rec.c=surfaces;rec.d=(uint32_t)(bytes>>10);tracePush(rec);
}
// d: at a batch's end (phase 3), the CPU time the encoding thread spent in it, in us (the rest of its run was waiting).
static void batchStage(uint64_t batch,uint32_t phase,uint64_t queuedUs,uint32_t tasks,uint32_t depth,uint32_t cpuUs=0) {
 if(!diagOn())return;
 TraceRec rec={};rec.type=14;rec.t0=nowUs();rec.t1=batch;rec.t2=queuedUs;rec.a=phase;rec.b=tasks;rec.c=depth;rec.d=cpuUs;rec.tid=threadIdLow();tracePush(rec);
}
static thread_local uint64_t tDetailCommand;
static std::atomic<uint64_t> gDetailSequence{0};
static uint64_t blockInvoke(id block) {
 if(!block)return 0;
 uintptr_t function=0;memcpy(&function,(const char *)(__bridge const void *)block+16,sizeof function);return function;
}
static void detailDefinition(uint64_t key,const char *label) {
 static std::atomic<uint64_t> seen[1024];
 if(!key || !label)return;
 for(auto &slot:seen) {
  uint64_t old=slot.load(std::memory_order_relaxed);if(old==key)return;
  if(!old && slot.compare_exchange_strong(old,key)) {
   char text[64]={};strncpy(text,label,sizeof text-1);
   for(unsigned part=0;part<2;++part) {
    uint64_t words[4]={};memcpy(words,text+part*32,32);
    TraceRec rec{};rec.type=19;rec.t0=key;rec.a=part;memcpy(&rec.t1,words,24);memcpy(&rec.b,(char *)words+24,8);tracePush(rec);
   }
   return;
  }
 }
}
static void detailPoint(uint64_t id,uint32_t kind,uint32_t phase,uint64_t command,uint64_t object,uint64_t function,
                        uint64_t began,uint64_t parent,uint64_t queued,uint32_t line=0,uint64_t ended=0) {
 const uint64_t now=ended?ended:nowUs();
 uint64_t tid=0;pthread_threadid_np(nullptr,&tid);
 TraceRec rec{};rec.type=17;rec.t0=now;rec.t1=id;rec.t2=command;rec.t3=object;
 rec.a=kind|(phase<<16);rec.b=(uint32_t)tid;rec.c=(uint32_t)function;rec.d=(uint32_t)(function>>32);
 rec.cpu0=(uint32_t)(began?now-began:0);rec.cpu1=line;tracePush(rec);
 if(phase!=1) {
  TraceRec link{};link.type=18;link.t0=now;link.t1=id;link.t2=parent;link.t3=queued;
  link.a=(uint32_t)began;link.b=(uint32_t)(began>>32);tracePush(link);
 }
}
struct DetailCommandScope {
 uint64_t previous;
 explicit DetailCommandScope(uint64_t command):previous(tDetailCommand){tDetailCommand=command;}
 ~DetailCommandScope(){tDetailCommand=previous;}
};
struct DetailSpan {
 uint64_t id=0,began=0,command=0,object=0,function=0,parent=0;uint32_t kind=0;bool announced=false;
 DetailSpan(uint32_t k,uint64_t o,uint64_t f=0,bool announce=false):object(o),function(f),kind(k),announced(announce) {
  if(!diagOn())return;
  id=++gDetailSequence;began=nowUs();command=tDetailCommand;
  if(announce){detailPoint(id,kind,1,command,object,function,0,parent,0);began=nowUs();}
 }
 ~DetailSpan(){if(id){uint64_t end=nowUs();if(announced || end-began>=250)detailPoint(id,kind,2,command,object,function,began,parent,0,0,end);}}
};
static uint64_t encodeCommandOf(id);
static void traceStartWriter();
// type 5 swap served by the scanout client: {idx, t0 offer arrived, t1 GPU copy returned, t2 swap completed, a sequence, b result}
extern "C" void NBTraceSwap(uint64_t offered,uint64_t copied,uint64_t completed,uint32_t sequence,uint32_t result) {
 TraceRec rec={};rec.type=5;rec.t0=offered;rec.t1=copied;rec.t2=completed;rec.a=sequence;rec.b=result;tracePush(rec);
 traceStartWriter();
}
static void traceNote(uint32_t tid) {
 static std::atomic<uint32_t> seen[64];
 for(unsigned i=0;i<64;i++){uint32_t v=seen[i].load();if(v==tid)return;if(!v){uint32_t zero=0;if(seen[i].compare_exchange_strong(zero,tid))break;if(seen[i].load()==tid)return;}}
 TraceRec rec={};rec.type=4;rec.tid=tid;pthread_getname_np(pthread_self(),(char *)&rec.t0,24);tracePush(rec);
}

// The runtime loads Turnip after this process may have started; its handle is local to it, so the exported setter is found by the path.
static bool nbForwardPriority(uint32_t foreground,uint32_t background) {
 typedef bool (*SetPriority)(uint32_t,uint32_t);
 static std::atomic<SetPriority> setter{nullptr};
 SetPriority fn=setter.load();
 if(!fn) {
  if(gLoaderPath.empty())return false;
  void *turnip=dlopen(gLoaderPath.c_str(),RTLD_NOW|RTLD_NOLOAD);
  if(!turnip)return false;
  fn=(SetPriority)dlsym(turnip,"tu_darwin_set_priority");
  dlclose(turnip);
  if(!fn)return false;
  setter.store(fn);
 }
 gAskCount.fetch_add(1);
 if(!fn(foreground,background))return false;
 gAskSent.fetch_add(1);gAskFg.store(foreground);gAskBg.store(background);return true;
}
static void traceStartWriter() {
 // The file is the render server's: SpringBoard, which runs as the same user, opened the same path with O_TRUNC and the two processes'
 // records overwrote each other's at their own offsets (untagged-3f2bd680: SpringBoard's header, two interleaved stage sequences).
 // Only the render server writes the file; no other process reads its Turnip rings.
 static const bool render=nativeIsRenderServer();
 if(!diagOn() || !render)return;
 bool expected=false;
 if(!gTraceStarted.compare_exchange_strong(expected,true))return;
 std::thread([]{
  pthread_setname_np("frame-trace");
  int fd=-1;
  // The render server's trace file: backboardd's cache on iPadOS; on macOS a directory of its own under /private/var/tmp, which
  // WindowServer may write (its shader cache lies beside it).
  static const char *const paths[]={"/private/var/mobile/Library/Caches/com.apple.backboardd/m2v/frames.trace","/private/var/root/Library/Caches/com.apple.backboardd/m2v/frames.trace",
   "/private/var/tmp/NativeAdrenoMetal.trace/frames.trace"};
  mkdir("/private/var/tmp/NativeAdrenoMetal.trace",0755);
  uint32_t written=0;
  struct PassRec {uint64_t ns;uint32_t seq;uint16_t width,height;uint8_t mode,colors,flags,swap;uint16_t draws,format;uint32_t kpx;uint64_t gpuBegin,gpuEnd;uint16_t fsInstrs,fsTex,fsSy,fsSs;int8_t fsWaves,fsRegs;uint8_t samples,ds;uint32_t bandwidth,verts,fsHash;};
  struct SubRec {uint64_t ns;uint32_t seq,fence,syncWaitUs,callUs,spaceWaitUs;uint16_t busy;uint8_t chunks,buffers;};
  static_assert(sizeof(PassRec)==72 && sizeof(SubRec)==32,"turnip ring records");
  uint32_t passFrom=0,subFrom=0;
  void *turnip=nullptr;
  uint32_t (*passRead)(uint32_t,PassRec *,uint32_t,uint32_t *)=nullptr;
  uint32_t (*subRead)(uint32_t,SubRec *,uint32_t,uint32_t *)=nullptr;
  void (*copyStats)(uint64_t *)=nullptr;
  uint64_t copyLast[16]={};
  bool header=false;
  for(;;) {
   usleep(250000);
   if(render && fd<0)for(const char *path:paths){fd=open(path,O_WRONLY|O_CREAT|O_TRUNC,0644);if(fd>=0)break;}
   if(render && fd<0)continue;
   if(!turnip && !gLoaderPath.empty()) {   // the runtime loads Turnip after this thread may have started
    turnip=dlopen(gLoaderPath.c_str(),RTLD_NOW|RTLD_NOLOAD);
    if(turnip) {
     passRead=(uint32_t (*)(uint32_t,PassRec *,uint32_t,uint32_t *))dlsym(turnip,"tu_pass_ring_read");
     subRead=(uint32_t (*)(uint32_t,SubRec *,uint32_t,uint32_t *))dlsym(turnip,"tu_darwin_submit_ring_read");
     copyStats=(void (*)(uint64_t *))dlsym(turnip,"tu_copy_row_stats");
    }
   }
   if(render && !header) {
    header=true;
    struct timeval wall;gettimeofday(&wall,nullptr);
    TraceRec rec={};rec.type=0;rec.t0=nowUs();rec.t1=(uint64_t)wall.tv_sec*1000000ull+(uint64_t)wall.tv_usec;rec.b=(uint32_t)getpid();rec.c=(uint32_t)wall.tv_sec;rec.d=2;tracePush(rec);
   }
   // Turnip's own rings (render passes, kernel submissions) go into the same file, in the order they are read.
   if(passRead) {
    PassRec recs[64];uint32_t newest=0;
    for(;;) {
     const uint32_t n=passRead(passFrom,recs,64,&newest);
     // A pass recorded in the last 300 ms may not have run yet: it is read, with its GPU times, at the next turn.
     const uint64_t ripe=nowUs()-300000;
     uint32_t taken=0;
     for(uint32_t i=0;i<n && recs[i].ns/1000<=ripe;i++,taken++) {
      const PassRec &p=recs[i];
      TraceRec rec={};rec.type=7;rec.t0=p.ns/1000;rec.t1=p.seq;rec.a=p.width|(uint32_t)p.height<<16;
      rec.b=p.mode|(uint32_t)p.colors<<8|(uint32_t)p.flags<<16|(uint32_t)p.swap<<24;rec.c=p.draws|(uint32_t)p.format<<16;rec.d=p.kpx;
      rec.t2=p.gpuBegin/1000;rec.t3=p.gpuEnd/1000;
      if(render) {
       tracePush(rec);
       // type 13, the pass's shader and geometry figures (read with type 7 by seq): a = instructions | texture fetches << 16, b = (sy) | (ss) stalls << 16,
       // c = waves | GPR << 8 | samples << 16 | depth/stencil << 24, d = bandwidth per sample, tid = vertices
       TraceRec detail={};detail.type=13;detail.t0=p.ns/1000;detail.t1=p.seq;
       detail.a=p.fsInstrs|(uint32_t)p.fsTex<<16;detail.b=p.fsSy|(uint32_t)p.fsSs<<16;
       detail.c=(uint8_t)p.fsWaves|(uint32_t)(uint8_t)p.fsRegs<<8|(uint32_t)p.samples<<16|(uint32_t)p.ds<<24;
       detail.d=p.bandwidth;detail.tid=p.verts;
       detail.cpu0=p.fsHash;   // the heaviest fragment shader's tu_hash32, joined to the pipeline log's names
       tracePush(detail);
      }
      passFrom=p.seq+1;
     }
     if(n<64 || taken<n)break;
    }
   }
   if(!render)continue;   // the submissions, stages and file are the render server's
   if(subRead) {
    SubRec recs[64];uint32_t newest=0;
    for(;;) {
     const uint32_t n=subRead(subFrom,recs,64,&newest);
     for(uint32_t i=0;i<n;i++) {
      const SubRec &p=recs[i];
      TraceRec rec={};rec.type=8;rec.t0=p.ns/1000;rec.t1=p.seq;rec.a=p.fence;rec.b=p.syncWaitUs;rec.c=p.callUs;rec.d=p.spaceWaitUs;
      rec.cpu0=p.busy|(uint32_t)p.chunks<<16|(uint32_t)p.buffers<<24;
      tracePush(rec);subFrom=p.seq+1;
     }
     if(n<64)break;
    }
   }
   {
    struct StageRec {uint64_t ns,id;uint32_t seq;uint16_t stage,arg;};
    static_assert(sizeof(StageRec)==24,"stage record");
    static uint64_t stageFrom=0;
    StageRec recs[256];
    for(;;) {
     uint64_t next=stageFrom;
     const size_t n=nmb_stage_ring_read(stageFrom,recs,256,&next);
     for(size_t i=0;i<n;i++) {
      TraceRec rec={};rec.type=12;rec.t0=recs[i].ns/1000;rec.t1=recs[i].id;rec.a=recs[i].stage;rec.b=recs[i].arg;rec.c=recs[i].seq;
      tracePush(rec);
     }
     stageFrom=next;
     if(n<256)break;
    }
   }
   if(copyStats) {
    uint64_t now[16]={};copyStats(now);
    if(memcmp(now,copyLast,sizeof now)) {
     memcpy(copyLast,now,sizeof now);
     TraceRec rec={};rec.type=11;rec.t0=nowUs();rec.t1=now[0]|now[3]<<32;rec.t2=now[1]|now[4]<<32;rec.t3=now[2];
     rec.a=(uint32_t)now[5];rec.b=(uint32_t)now[6];rec.c=(uint32_t)now[7];rec.d=(uint32_t)now[9];rec.tid=(uint32_t)now[8];rec.cpu0=(uint32_t)(now[8]>>32);
     tracePush(rec);
    }
   }
   uint32_t head=gTraceHead.load();
   if(head<written+4)continue;
   head-=4;                                   // records still being filled stay for the next round
   if(head-written>16000)written=head-16000;   // the ring lapped the writer: the oldest are gone
   // The file stops growing at kFramesTraceCap (64 MiB): it stays within half of the diagnostic export region, and Data never
   // holds more than that of it. Later records are dropped.
   static constexpr uint64_t kFramesTraceCap=64ull<<20;
   static uint64_t fileBytes=0;
   while(written<head){
    uint32_t n=head-written;const uint32_t room=16384-written%16384;if(n>room)n=room;
    const uint64_t left=(kFramesTraceCap-fileBytes)/sizeof(TraceRec);
    if(!left){written=head;break;}
    if(n>left)n=(uint32_t)left;
    if(write(fd,&gTrace[written%16384],n*sizeof(TraceRec))<0)break;
    written+=n;fileBytes+=n*sizeof(TraceRec);
   }
   // A test boot ends in a reset, not a shutdown: what was written reaches the disk every two seconds at the latest.
   static uint64_t syncedBytes=0;static uint32_t turns=0;
   if(++turns%8==0 && syncedBytes!=fileBytes){fsync(fd);syncedBytes=fileBytes;}
  }
 }).detach();
}

struct FrameAttribution {
 uint64_t prevCommitUs=0,prevCtcUs=0,prevKpx=0;
 struct Bin {uint32_t n=0,heavy=0;uint64_t sumI=0,sumPg=0,sumEnc=0,sumKpx=0;int64_t sumRes=0;} bins[4];
};
static FrameAttribution gAttribution;
// Who calls waitUntilCompleted: the caller's return address (the 36 low bits) and its caller's, with a count and the total wait.
struct WaitCaller {std::atomic<uint64_t> lr{0},lr2{0};std::atomic<uint32_t> n{0};std::atomic<uint64_t> us{0};char thread[24]={0},symbol[28]={0};};
static WaitCaller gWaitCallers[8];
static void noteWaitCaller(uint64_t lr,uint64_t lr2,uint64_t us) {
 for(unsigned i=0;i<8;i++) {
  uint64_t seen=gWaitCallers[i].lr.load();
  if(!seen){uint64_t zero=0;if(gWaitCallers[i].lr.compare_exchange_strong(zero,lr)){
   gWaitCallers[i].lr2=lr2;pthread_getname_np(pthread_self(),gWaitCallers[i].thread,sizeof gWaitCallers[i].thread);
   Dl_info info;if(dladdr((void*)(uintptr_t)lr2,&info)&&info.dli_sname)strlcpy(gWaitCallers[i].symbol,info.dli_sname,sizeof gWaitCallers[i].symbol);
  }seen=gWaitCallers[i].lr.load();}
  if(seen==lr){gWaitCallers[i].n++;gWaitCallers[i].us+=us;return;}
 }
}
static std::mutex gCommitLock;
// Command buffers committed in the last windowUs microseconds (at most the ring's 32): shader priming waits while the render server animates.
extern "C" unsigned native_bridge_metal_recent_commits(uint64_t windowUs) {
 const uint64_t now=nowUs();unsigned n=0;
 std::lock_guard<std::mutex> lock(gCommitLock);
 for(const CommitRecord &r: gCommitRing)if(r.index && r.committedUs<=now && now-r.committedUs<=windowUs)n++;
 return n;
}
static std::mutex gProblemLock;
static char gLastProblems[2][200];
// The process's first problem, kept: a client process has no telemetry table, and its first refusal is usually the cause of the rest.
static char gFirstProblem[200];
// Called once with the first problem, on the thread that hit it: a polling reader missed WidgetRenderer's, which crashed within its first second.
void (*native_bridge_metal_problem_hook)(const char *);
// Shader priming's thread: its refusals (a vertex function primed without the vertex descriptor its app gives it) are counted, not
// reported, so the first problem and the last ones stay the clients' own.
// Process-local evidence in a diagnostic boot, carried in the existing kernel text channel.
// Only the selected client emits these notifications. They do not schedule GPU work.
static bool iconMetalTrace() {
 return gpuTraceOn() && gFrameTransport && !strcmp(getprogname(), "iconservicesagent");
}
static void iconMetalText(const char *line) {
 NativeGpuTraceRecord rec{};
 rec.event=GpuTraceProblem;
 strlcpy((char *)&rec.value[1],line,sizeof(rec.value)-sizeof(rec.value[0]));
 (void)gFrameTransport(NativeGpuTraceMethod,&rec,sizeof(rec));
}
static thread_local bool tQuietProblems;
extern "C" void native_bridge_metal_quiet_problems(bool quiet) {tQuietProblems=quiet;}
// Notes every process makes and that change nothing it draws: they must not stand in the one line a client's failure is reported on.
static bool harmlessProblem(NSString *what) {
 for(NSString *prefix in @[@"native-metal: no device answer",@"native-metal: setGPUPriority",@"native-metal: setBackgroundGPUPriority",
                           @"native-metal: binary archive refused",@"native-metal: texture layouts are"])
  if([what hasPrefix:prefix])return true;
 return false;
}
static void noteProblem(NSString *what) {
 gProblems++;
 if(tQuietProblems)return;
 std::lock_guard<std::mutex> lock(gProblemLock);
 // The client's line shows its latest real problem (a later failure is what ends a process; the first one was often a harmless note).
 if(!harmlessProblem(what)) {
  char line[sizeof gFirstProblem];
  strlcpy(line,what.UTF8String?:"?",sizeof line);
  if(strcmp(line,gFirstProblem)) {
   memcpy(gFirstProblem,line,sizeof line);
   if(native_bridge_metal_problem_hook)native_bridge_metal_problem_hook(gFirstProblem);
  }
 }
 // With gpu-trace=1 each distinct refusal text reaches the kernel GPU ring (event 65, 88 characters a part), for the processes
 // whose crash follows a nil Metal object (iconservicesagent in untagged-102cb4a069).
 if(gpuTraceOn() && gFrameTransport) {
  const char *text=what.UTF8String?:"?";const size_t length=strlen(text);
  for(uint64_t part=0;part<2 && part*88<length;++part) {
   NativeGpuTraceRecord rec{};rec.event=GpuTraceProblem;rec.value[0]=part;
   strncpy((char *)&rec.value[1],text+part*88,88);(void)gFrameTransport(NativeGpuTraceMethod,&rec,sizeof(rec));
  }
 }
 memcpy(gLastProblems[1],gLastProblems[0],sizeof gLastProblems[0]);
 strlcpy(gLastProblems[0],what.UTF8String?:"?",sizeof gLastProblems[0]);
}
// A note from the plugin (NativeAdrenoMetalPlugin.mm), for the telemetry's problem lines.
extern "C" void native_bridge_metal_note(const char *what) {noteProblem([NSString stringWithUTF8String:what]?:@"?");}
// NMB_LOG_STDERR: also on stderr (a daemon's NSLog reaches only the unified log, which a bring-up board does not read).
static bool logToStderr() {static bool on=getenv("NMB_LOG_STDERR")!=nullptr;return on;}
// The GPU stack's log lines (log-gpu=1 on the boot line: the plugin sets SHENG_LOG_GPU): the log output, the pipeline journal. The problem notes that feed
// the status rows (noteProblem) are kept either way. A line goes to the system log as a public string: NSLog's object arguments are
// stored redacted on macOS 27 (every line of a refusal's text read "<private>" in the log archive).
static bool logGpuOn() {static const bool on=getenv("SHENG_LOG_GPU")!=nullptr;return on;}
#define GLOG(...) do{if(logGpuOn()){NSString *glogText=[NSString stringWithFormat:__VA_ARGS__];\
 os_log(OS_LOG_DEFAULT,"%{public}s",glogText.UTF8String?:"?");}}while(0)
#define NBLOG(...) do{NSString *nbText=[NSString stringWithFormat:__VA_ARGS__];GLOG(@"%@",nbText);noteProblem(nbText);\
 if(logToStderr())fprintf(stderr,"%s: %.140s\n",getprogname(),nbText.UTF8String?:"?");}while(0)
// The render server does not get past the loss of its GPU context: CoreAnimation keeps submitting to the dead context and
// the display shows the surfaces it composed last until backboardd restarts (the hang's evidence is in the host's KGSL log
// and the context's loss mask, not here). End it once its completed handlers have seen the error; launchd starts it
// again, SpringBoard with it, and the screen comes back at the lock screen. Other clients get AccessRevoked and decide.
static bool isRenderServer() {return nativeIsRenderServer();}
static void endRenderServerAfterGpuLoss() {
 static std::atomic<bool> ending{false};
 if(!isRenderServer() || ending.exchange(true))return;
 NBLOG(@"native-metal: the render server's GPU context is lost; ending %s so launchd starts it again",NATIVE_RENDER_SERVER);
 dispatch_after(dispatch_time(DISPATCH_TIME_NOW,(int64_t)(500*NSEC_PER_MSEC)),dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE,0),^{
  kill(getpid(),SIGTERM);
 });
}
// The pixel formats textures were asked for (first eight distinct), with how many were refused: native_bridge_metal_formats.
static uint32_t gFormats[8];static unsigned gFormatCount;static std::atomic<uint64_t> gTextureRefusals;
// Textures over IOSurfaces: made, refused, and how many of the requests named a planar surface.
static std::atomic<uint64_t> gSurfaceTextures,gSurfaceRefusals,gSurfacePlanar,gSurfaceB3a8;
// Set before the singleton Metal device is published.
static bool gPhase1;
static std::atomic<uint64_t> gSurfaceViewReadOnly,gSurfaceViewWritable,gSurfaceViewUnknown,gFullScreenBgraStride;
static std::atomic<uint64_t> gSurfaceRotations[5];
static uint64_t textureRotation(id descriptor) {
 SEL sel=sel_registerName("rotation");
 return [descriptor respondsToSelector:sel]?((NSUInteger (*)(id,SEL))objc_msgSend)(descriptor,sel):0;
}
static bool textureFlag(id descriptor,const char *name) {
 SEL sel=sel_registerName(name);
 return [descriptor respondsToSelector:sel] && ((BOOL (*)(id,SEL))objc_msgSend)(descriptor,sel);
}
// Diagnostic, render server only, while /private/var/ngpu/debug/texture-log exists when it starts: every texture made over an
// IOSurface or a no-copy buffer is logged "native-metal: texture-log ..." with the surface's own size, rows, format and planes
// next to the texture's, to tell which memory and which shape a garbled layer was drawn from.
static const bool gLogTextures=isRenderServer() && access("/private/var/ngpu/debug/texture-log",F_OK)==0;
static std::atomic<uint64_t> gTexturesLogged;
// The first 2000 texture-log lines, then every 100th: the uploads run every frame.
static bool textureLogTurn() {const uint64_t n=++gTexturesLogged;return n<=2000 || n%100==0;}
static void logTexture(const char *kind,MTLTextureDescriptor *d,IOSurfaceRef surface,NSUInteger plane,const void *bytes,
                       NSUInteger offset,NSUInteger row,bool made) {
 if(!textureLogTurn())return;
 const uint64_t n=gTexturesLogged.load();
 if(surface)
  GLOG(@"native-metal: texture-log %llu %s %s desc %lux%lu fmt %lu rot %lu | surface id %u %zux%zu rows %zu fmt %08x planes %zu "
        @"plane %lu alloc %zu | offset %lu rows %lu",(unsigned long long)n,kind,made?"made":"REFUSED",(unsigned long)d.width,
        (unsigned long)d.height,(unsigned long)d.pixelFormat,(unsigned long)textureRotation(d),IOSurfaceGetID(surface),
        IOSurfaceGetWidth(surface),IOSurfaceGetHeight(surface),IOSurfaceGetBytesPerRow(surface),IOSurfaceGetPixelFormat(surface),
        IOSurfaceGetPlaneCount(surface),(unsigned long)plane,IOSurfaceGetAllocSize(surface),(unsigned long)offset,(unsigned long)row);
 else
  GLOG(@"native-metal: texture-log %llu %s %s desc %lux%lu fmt %lu | memory %p offset %lu rows %lu",(unsigned long long)n,kind,
        made?"made":"REFUSED",(unsigned long)d.width,(unsigned long)d.height,(unsigned long)d.pixelFormat,bytes,(unsigned long)offset,
        (unsigned long)row);
}
// The last refused surface texture: the check that refused it (1 plane, 2 base, 3 plane range, 4 import, 5 texture), the surface's format,
// planes, requested plane, plane offset, plane row bytes and allocation, and the descriptor's size and pixel format.
struct SurfaceRefusal {uint32_t step,format,planes,plane,pixelFormat;uint64_t offset,row,allocation,width,height,surfaceWidth,surfaceHeight,rotation;bool framebufferOnly;};
static SurfaceRefusal gSurfaceLastRefusal;
#if !TARGET_OS_OSX
// Shader priming's progress (PrimeShaders.h, in the plugin), for the PR row. Weak here: the plugin's own definition wins, and a host
// binary that links the frontend without the plugin (every check-*-host.py test) has zeroes instead of an undefined symbol.
extern "C" {
__attribute__((weak)) volatile uint32_t native_prime_compiling;
__attribute__((weak)) volatile uint32_t native_prime_libraries_done;
__attribute__((weak)) volatile uint32_t native_prime_libraries_total;
__attribute__((weak)) volatile uint32_t native_prime_made;
__attribute__((weak)) volatile uint32_t native_prime_rate;
__attribute__((weak)) volatile uint32_t native_prime_functions_resumed;
__attribute__((weak)) volatile uint32_t native_prime_libraries_primed;   // libraries this process's passes compiled
__attribute__((weak)) volatile uint32_t native_prime_libraries_skipped;  // other GPUs' driver bundles (whole system) or not loaded here
__attribute__((weak)) volatile uint32_t native_prime_pass_complete;
__attribute__((weak)) volatile uint32_t native_prime_libraries_failed;
__attribute__((weak)) volatile uint32_t native_prime_functions_refused;
__attribute__((weak)) volatile uint32_t native_prime_functions_skipped;
__attribute__((weak)) volatile uint32_t native_prime_inventory_failed;
__attribute__((weak)) volatile uint32_t native_prime_scope;              // 0 no pass yet, 1 loaded bundles only, 2 the whole system
}
#endif
static void refuseSurface(uint32_t step,IOSurfaceRef surface,MTLTextureDescriptor *d,NSUInteger plane,uint64_t offset,uint64_t row) {
 gSurfaceRefusals++;
 SurfaceRefusal r={step,surface?IOSurfaceGetPixelFormat(surface):0,surface?(uint32_t)IOSurfaceGetPlaneCount(surface):0,(uint32_t)plane,
                   d?(uint32_t)d.pixelFormat:0,offset,row,surface?IOSurfaceGetAllocSize(surface):0,d?d.width:0,d?d.height:0,
                   surface?IOSurfaceGetWidth(surface):0,surface?IOSurfaceGetHeight(surface):0,textureRotation(d),textureFlag(d,"framebufferOnly")};
 std::lock_guard<std::mutex> lock(gProblemLock);gSurfaceLastRefusal=r;
}
static void noteFormat(uint32_t format,bool made) {
 std::lock_guard<std::mutex> lock(gProblemLock);
 if(!made)gTextureRefusals++;
 for(unsigned i=0;i<gFormatCount;i++)if(gFormats[i]==format)return;
 if(gFormatCount<8)gFormats[gFormatCount++]=format;
}
// The system's own front end (MTLCompiler.framework, which MTLCompilerService runs for Apple's newLibraryWithSource: and stitched
// libraries) answers a request here, in the client, with a metallib of AIR, which is then loaded as any library from data. The reply,
// to a block called before the request returns, is a header whose u32s at 8 and 12 are its own size and that of the warnings after it,
// then the metallib. One service per process, one request at a time.
typedef void (^NBCodeGenReply)(int32_t status,const void *reply,size_t length,const char *message);
// The compiler was written for MTLCompilerService's threads and recurses deeply; here it runs on whatever thread asked, and a dispatch
// worker's 512 KiB stack was too small for it (Aztec Ruins' shaders: a stack-protector abort inside libGPUCompilerImplLazy). A request
// runs on a thread of its own with a 16 MiB stack, the caller waiting.
static void *runBlock(void *block) {@autoreleasepool {((__bridge void (^)(void))block)();}return nullptr;}
static void onLargeStack(void (^body)(void)) {
 pthread_attr_t attr;pthread_t thread;
 if(pthread_attr_init(&attr)){body();return;}
 const bool made=!pthread_attr_setstacksize(&attr,16u<<20) && !pthread_create(&thread,&attr,runBlock,(__bridge void *)body);
 pthread_attr_destroy(&attr);
 if(made)pthread_join(thread,nullptr);else body();
}
// A request's reply depends only on its bytes and the compiler, so writable same-user caches share it
// (native-metal-shaders/SHA256.reply, SHA-256 of MTLCompiler's LC_UUID, the request type and its bytes): an
// app that compiles its shaders from source at every launch (GFXBench spends minutes of Clang and LLVM loading a test)
// compiles each one once. A file is the magic, the warning and metallib lengths and the SHA-256 of both, then both; it is
// written to a temporary name and renamed, and one that does not check out is compiled again. Failures are not kept.
// NATIVE_METAL_NO_SHADER_CACHE=1 turns it off.
// The directory is the same-user shared one, else the directory the device's pipeline cache opened in (gCacheRoot), which the
// plugin has found writable under the process's sandbox, else the user's Caches directory. macOS's iconservicesagent may write
// its Metal cache directory but not Library/Caches: with the replies only there it kept none, and each of its launches compiled
// every request again.
static std::string gCacheRoot;   // the pipeline cache directory the device opened with (native_bridge_metal_open)
// The system shader cache as this process uses it (native_bridge_metal_system_cache): 0 not named, 1 read as a layer, 2 filled by
// this process, 3 refused; its directory or the refusal's reason; and the compiler replies the layer answered.
static int gSystemCacheState;
static std::string gSystemCacheText;
static std::atomic<uint64_t> gCompileSystem;
struct NBShaderCacheHeader {uint32_t magic,warningBytes;uint64_t metallibBytes;unsigned char digest[CC_SHA256_DIGEST_LENGTH];};
static const uint32_t kNBShaderCacheMagic=0x3143534e;   // "NSC1"
static NSString *shaderCacheName(const unsigned char uuid[16],uint32_t type,const std::vector<uint8_t> &request) {
 CC_SHA256_CTX context;CC_SHA256_Init(&context);
 CC_SHA256_Update(&context,uuid,16);CC_SHA256_Update(&context,&type,sizeof type);
 CC_SHA256_Update(&context,request.data(),(CC_LONG)request.size());
 unsigned char key[CC_SHA256_DIGEST_LENGTH];CC_SHA256_Final(key,&context);
 char name[2*CC_SHA256_DIGEST_LENGTH+8];
 for(int i=0;i<CC_SHA256_DIGEST_LENGTH;i++)snprintf(name+2*i,3,"%02x",key[i]);
 strlcat(name,".reply",sizeof name);
 return @(name);
}
static NSString *shaderCachePath(NSString *name) {
 static NSString *directory;
 static dispatch_once_t once;
 dispatch_once(&once,^{
  if(getenv("NATIVE_METAL_NO_SHADER_CACHE"))return;
  const std::string shared=sharedShaderCacheDirectory();
  NSMutableArray<NSString *> *roots=[NSMutableArray array];
  // The process that fills the system cache keeps its replies there, where every process reads them.
  if(gSystemCacheState==2 && !gCacheRoot.empty())[roots addObject:@(gCacheRoot.c_str())];
  if(!shared.empty())[roots addObject:@(shared.c_str())];
  if(!gCacheRoot.empty())[roots addObject:@(gCacheRoot.c_str())];
  if(NSString *caches=NSSearchPathForDirectoriesInDomains(NSCachesDirectory,NSUserDomainMask,YES).firstObject)[roots addObject:caches];
  for(NSString *root in roots) {
   NSString *path=[root stringByAppendingPathComponent:@"native-metal-shaders"];
   if([[NSFileManager defaultManager] createDirectoryAtPath:path withIntermediateDirectories:YES attributes:nil error:nil] &&
      access(path.fileSystemRepresentation,W_OK)==0){directory=path;break;}
  }
 });
 if(!directory)return nil;
 return [directory stringByAppendingPathComponent:name];
}
static bool shaderCacheDecode(NSData *file,NSData **metallib,NSString **warnings) {
 NBShaderCacheHeader header;
 if(file.length<sizeof header)return false;
 memcpy(&header,file.bytes,sizeof header);
 if(header.magic!=kNBShaderCacheMagic || !header.metallibBytes || sizeof header+header.warningBytes+header.metallibBytes!=file.length)return false;
 const uint8_t *payload=(const uint8_t *)file.bytes+sizeof header;
 unsigned char digest[CC_SHA256_DIGEST_LENGTH];
 CC_SHA256(payload,(CC_LONG)(header.warningBytes+header.metallibBytes),digest);
 if(memcmp(digest,header.digest,sizeof digest))return false;
 *warnings=header.warningBytes?[[NSString alloc] initWithBytes:payload length:header.warningBytes encoding:NSUTF8StringEncoding]:nil;
 *metallib=[NSData dataWithBytes:payload+header.warningBytes length:(NSUInteger)header.metallibBytes];
 return true;
}
// The reply at `path` in this process's directory, else the one of that name the system layer holds (the render server's, read by
// the layer's owner and mode rules), checked the same way: a reply the layer holds is one this process does not compile.
static bool shaderCacheRead(NSString *path,NSString *name,NSData **metallib,NSString **warnings) {
 NSData *file=path?[NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe error:nil]:nil;
 if(shaderCacheDecode(file,metallib,warnings))return true;
 if(gSystemCacheState!=1 || getenv("NATIVE_METAL_NO_SHADER_CACHE"))return false;
 size_t length=0;
 uint8_t *bytes=nmb_system_cache_read([@"native-metal-shaders/" stringByAppendingString:name].UTF8String,256u<<20,&length);
 if(!bytes)return false;
 const bool good=shaderCacheDecode([NSData dataWithBytesNoCopy:bytes length:length freeWhenDone:YES],metallib,warnings);
 nmb_system_cache_verdict(good,length);
 if(good)gCompileSystem++;
 return good;
}
static void shaderCacheWrite(NSString *path,NSData *metallib,NSString *warnings) {
 if(!path || !metallib.length)return;
 NSData *warned=[warnings dataUsingEncoding:NSUTF8StringEncoding];
 NBShaderCacheHeader header={kNBShaderCacheMagic,(uint32_t)warned.length,metallib.length,{}};
 NSMutableData *file=[NSMutableData dataWithCapacity:sizeof header+warned.length+metallib.length];
 [file appendBytes:&header length:sizeof header];
 if(warned.length)[file appendData:warned];
 [file appendData:metallib];
 uint8_t *bytes=(uint8_t *)file.mutableBytes;
 CC_SHA256(bytes+sizeof header,(CC_LONG)(warned.length+metallib.length),((NBShaderCacheHeader *)bytes)->digest);
 NSString *temporary=[path stringByAppendingFormat:@".%d.%u.tmp",getpid(),pthread_mach_thread_np(pthread_self())];
 if(![file writeToFile:temporary atomically:NO] || rename(temporary.fileSystemRepresentation,path.fileSystemRepresentation))
  unlink(temporary.fileSystemRepresentation);
}
// For refusal texts: the compiler version loaded ("top", "Current", the version directory's number, "none") and stitched libraries made
// and refused.
static char gCompilerLoaded[16]="untried";
static std::atomic<uint32_t> gStitchMade,gStitchFailed;
static NSData *codeGenRequest(uint32_t type,const std::vector<uint8_t> &request,NSString **warnings,NSString **failure) {
 static void *service;
 static void (*build)(void *,void *,uint32_t,const void *,size_t,NBCodeGenReply);
 static unsigned char compilerUuid[16];
 static dispatch_once_t once;
 static std::mutex lock;
 dispatch_once(&once,^{
  static const char kFramework[]="/System/Library/PrivateFrameworks/MTLCompiler.framework";
  // The top-level path, then the version the framework's own Current link names (macOS), then the highest version directory: iOS 27
  // ships the framework with no top-level link and no Current (Versions/32023 and 32024 in the shared cache, each directory holding only
  // its Info.plist on disk), and every version's library exports the same codegen service. Without one, every stitched library (Core
  // Image's create_metal_dag, RenderBox's custom_blend) and every source compile was refused.
  std::string path=std::string(kFramework)+"/MTLCompiler";
  void *library=dlopen(path.c_str(),RTLD_NOW);
  // The version Apple's Metal.framework itself loads: the compiler path recorded among its C strings (24A446: Versions/32023). Read from
  // the loaded image, so a sandbox that refuses to list the framework's directory does not matter.
  if(!library) {
   static const char kPrefix[]="/System/Library/PrivateFrameworks/MTLCompiler.framework/Versions/";
   for(uint32_t i=0,n=_dyld_image_count();i<n && !library;i++) {
    const char *name=_dyld_get_image_name(i);
    if(!name || !strstr(name,"/Metal.framework/") || strcmp(strrchr(name,'/'),"/Metal"))continue;
    unsigned long size=0;
    const char *strings=(const char *)getsectiondata((const struct mach_header_64 *)_dyld_get_image_header(i),"__TEXT","__cstring",&size);
    for(unsigned long at=0;strings && at+sizeof kPrefix<size;) {
     const char *text=strings+at;const size_t length=strnlen(text,size-at);
     if(!strncmp(text,kPrefix,sizeof kPrefix-1) && length>sizeof kPrefix && !strcmp(text+length-12,"/MTLCompiler")) {
      path.assign(text,length);library=dlopen(path.c_str(),RTLD_NOW);break;
     }
     at+=length+1;
    }
   }
  }
  if(!library && !access((std::string(kFramework)+"/Versions/Current/MTLCompiler").c_str(),R_OK)) {
   path=std::string(kFramework)+"/Versions/Current/MTLCompiler";
   library=dlopen(path.c_str(),RTLD_NOW);
  }
  if(!library) {
   unsigned long highest=0;
   for(NSString *entry in [[NSFileManager defaultManager] contentsOfDirectoryAtPath:[@(kFramework) stringByAppendingString:@"/Versions"] error:nil]) {
    const unsigned long version=strtoul(entry.UTF8String,nullptr,10);
    if(version>highest && [entry isEqualToString:[NSString stringWithFormat:@"%lu",version]])highest=version;
   }
   if(highest) {
    path=std::string(kFramework)+"/Versions/"+std::to_string(highest)+"/MTLCompiler";
    library=dlopen(path.c_str(),RTLD_NOW);
   }
  }
  if(library && path!=std::string(kFramework)+"/MTLCompiler")GLOG(@"native-metal: Metal compiler loaded from %s",path.c_str());
  const size_t versions=path.find("/Versions/");
  strlcpy(gCompilerLoaded,!library?"none":versions==std::string::npos?"top":path.substr(versions+10,path.rfind('/')-versions-10).c_str(),
          sizeof gCompilerLoaded);
  void *(*create)(const char *)=library?(void *(*)(const char *))dlsym(library,"MTLCodeGenServiceCreate"):nullptr;
  build=library?(void (*)(void *,void *,uint32_t,const void *,size_t,NBCodeGenReply))dlsym(library,"MTLCodeGenServiceBuildRequest"):nullptr;
  service=create && build?create("native-metal"):nullptr;
  Dl_info info;
  if(build && dladdr((const void *)build,&info) && info.dli_fbase) {
   const mach_header_64 *header=(const mach_header_64 *)info.dli_fbase;
   const uint8_t *command=(const uint8_t *)(header+1);
   for(uint32_t i=0;i<header->ncmds;i++,command+=((const load_command *)command)->cmdsize)
    if(((const load_command *)command)->cmd==LC_UUID){memcpy(compilerUuid,((const uuid_command *)command)->uuid,16);break;}
  }
 });
 if(!service){*failure=@"the system's Metal compiler (MTLCompiler.framework) is not available";return nil;}
 NSString *cachedName=shaderCacheName(compilerUuid,type,request);
 NSString *cached=shaderCachePath(cachedName);
 NSData *kept=nil;NSString *keptWarnings=nil;
 if(shaderCacheRead(cached,cachedName,&kept,&keptWarnings)) {
  gCompileCached++;
  *warnings=keptWarnings;*failure=nil;
  return kept;
 }
 __block NSData *metallib=nil;
 __block NSString *warned=nil,*message=nil;
 __block bool called=false;
 {
  std::lock_guard<std::mutex> guard(lock);
  const uint64_t compileBegan=nowUs();
  onLargeStack(^{build(service,nullptr,type,request.data(),request.size(),^(int32_t status,const void *reply,size_t length,const char *why) {
   called=true;
   uint32_t header=0,warning=0;
   if(reply && length>=16){memcpy(&header,(const uint8_t *)reply+8,4);memcpy(&warning,(const uint8_t *)reply+12,4);}
   if(status || !reply || length<16 || (uint64_t)header+warning>length) {
    message=why && *why?@(why):[NSString stringWithFormat:@"the Metal compiler failed (status %d)",status];
    return;
   }
   if(warning)warned=[[NSString alloc] initWithBytes:(const uint8_t *)reply+header length:warning encoding:NSUTF8StringEncoding];
   metallib=[NSData dataWithBytes:(const uint8_t *)reply+header+warning length:length-header-warning];
  });});
  gTimeCompile.add(compileBegan);
 }
 if(!called)message=@"the Metal compiler did not answer";
 *warnings=warned;*failure=message;
 if(!message)shaderCacheWrite(cached,metallib,warned);
 return message?nil:metallib;
}
// Metal source, request 13: two little-endian u64 lengths, the source NUL-padded to a multiple of 4 bytes and the arguments
// NUL-terminated.
// DEBUG: NATIVE_METAL_DUMP_TESS=1 writes to standard error every Metal source with a patch function, and every tessellation
// pipeline's tessellation state and vertex inputs (what an app's tessellation asks of the bridge).
static const bool gDumpTessellation=getenv("NATIVE_METAL_DUMP_TESS")!=nullptr;
static void dumpText(NSString *text) {NSData *bytes=[text dataUsingEncoding:NSUTF8StringEncoding];(void)!write(2,bytes.bytes,bytes.length);}
static NSData *compileMetalSource(NSString *source,NSString *arguments,NSString **warnings,NSString **failure) {
 if(gDumpTessellation && [source containsString:@"[[patch"])
  dumpText([NSString stringWithFormat:@"\n=== native-metal tessellation source (options %@) ===\n%@\n=== end ===\n",arguments,source]);
 NSData *text=[source dataUsingEncoding:NSUTF8StringEncoding];
 const char *options=arguments.UTF8String;
 const uint64_t sourceBytes=(text.length+1+3)&~uint64_t(3),optionBytes=strlen(options)+1;
 std::vector<uint8_t> request(16+sourceBytes+optionBytes,0);
 memcpy(request.data(),&sourceBytes,8);memcpy(request.data()+8,&optionBytes,8);
 memcpy(request.data()+16,text.bytes,text.length);memcpy(request.data()+16+sourceBytes,options,optionBytes);
 return codeGenRequest(13,request,warnings,failure);
}
// The front end's arguments for a set of compile options, as Metal passes them: the language version, math mode and FP32 functions,
// invariance, size optimization and the preprocessor macros; module caches in this process's temporary directory, which a sandboxed
// client may write.
static NSString *compileArgument(NSString *text) {
 if([text rangeOfCharacterFromSet:[NSCharacterSet characterSetWithCharactersInString:@" \t\"\\'"]].location==NSNotFound)return text;
 NSString *escaped=[[text stringByReplacingOccurrencesOfString:@"\\" withString:@"\\\\"] stringByReplacingOccurrencesOfString:@"\"" withString:@"\\\""];
 return [NSString stringWithFormat:@"\"%@\"",escaped];
}
static NSString *compileArguments(MTLCompileOptions *options) {
 NSMutableArray<NSString *> *arguments=[NSMutableArray arrayWithObjects:@"--driver-mode=metal",@"-x",@"metal",nil];
 const NSUInteger version=options && options.languageVersion?(NSUInteger)options.languageVersion:(NSUInteger)MTLLanguageVersion3_1;
 const unsigned major=(unsigned)(version>>16),minor=(unsigned)(version&0xffff);
 [arguments addObject:[NSString stringWithFormat:major>=3?@"-std=metal%u.%u":@"-std=ios-metal%u.%u",major,minor]];
 const SEL modeSelector=sel_registerName("mathMode"),functionsSelector=sel_registerName("mathFloatingPointFunctions");
 NSString *modeName=nil,*functionsName=nil;
 if([options respondsToSelector:modeSelector] && [options respondsToSelector:functionsSelector]) {
  switch(((NSInteger (*)(id,SEL))objc_msgSend)(options,modeSelector)) {
   case MTLMathModeSafe:modeName=@"safe";break;
   case MTLMathModeRelaxed:modeName=@"relaxed";break;
   case MTLMathModeFast:modeName=@"fast";break;
  }
  switch(((NSInteger (*)(id,SEL))objc_msgSend)(options,functionsSelector)) {
   case MTLMathFloatingPointFunctionsFast:functionsName=@"fast";break;
   case MTLMathFloatingPointFunctionsPrecise:functionsName=@"precise";break;
  }
 }
 if(modeName && functionsName) {
  [arguments addObject:[@"-fmetal-math-mode=" stringByAppendingString:modeName]];
  [arguments addObject:[@"-fmetal-math-fp32-functions=" stringByAppendingString:functionsName]];
 } else {
  const BOOL fast=options?((BOOL (*)(id,SEL))objc_msgSend)(options,sel_registerName("fastMathEnabled")):YES;
  [arguments addObject:fast?@"-ffast-math":@"-fno-fast-math"];
 }
 if(options.preserveInvariance)[arguments addObject:@"-fpreserve-invariance"];
 if(options.optimizationLevel==MTLLibraryOptimizationLevelSize)[arguments addObject:@"-Os"];
 [options.preprocessorMacros enumerateKeysAndObjectsUsingBlock:^(NSString *name,NSObject *value,BOOL *) {
  [arguments addObject:compileArgument([NSString stringWithFormat:@"-D%@=%@",name,value])];
 }];
 [arguments addObject:compileArgument([@"-fmodules-cache-path=" stringByAppendingString:[NSTemporaryDirectory() stringByAppendingPathComponent:@"m2v-msl"]])];
 return [arguments componentsJoinedByString:@" "];
}
static NSError *nbError(NSString *why) {
 return [NSError errorWithDomain:@"org.blu-sharky.native-metal" code:-1 userInfo:@{NSLocalizedDescriptionKey:why?:@"refused"}];
}
static NSString *lastError() {return [NSString stringWithUTF8String:nmb_last_error()];}
// The render pipeline journal: one line per render pipeline creation (when, on which thread, how long, the outcome, both functions with
// every constant value, the attachments, blending and vertex descriptor) appended to pipelines.log in the runtime's cache directory, which
// the board log exports with the caches (CacheExport.h): every pipeline a boot made, or was refused, can be made again on the host.
static std::mutex gJournalLock;
static std::string gJournalPath;
static uint64_t gJournalBegan;
static bool gPhase1Sh=false;
static std::atomic<uint64_t> gImPageSize{0},gImSurfaceCount{0},gImSurfaceAllocMin{UINT64_MAX},gImSurfaceAllocMax{0},gImSurfaceUnalignedH{0};
static void journal(const std::string &line) {
 if(gJournalPath.empty())return;
 std::lock_guard<std::mutex> lock(gJournalLock);
 if(FILE *f=fopen(gJournalPath.c_str(),"a")){fwrite(line.data(),1,line.size(),f);fputc('\n',f);fclose(f);}
 // A test boot ends in a reset: every 16 lines the file is synced to disk.
 static uint32_t lines=0;
 if(++lines%16==0){const int fd=open(gJournalPath.c_str(),O_RDONLY);if(fd>=0){fsync(fd);close(fd);}}
}
static void journalFlush() {
 if(gJournalPath.empty())return;
 std::lock_guard<std::mutex> lock(gJournalLock);
 const int fd=open(gJournalPath.c_str(),O_RDONLY);
 if(fd>=0){fsync(fd);close(fd);}
}
static void scanCacheDirPreOpen(const char *dir,uint64_t *outFiles,uint64_t *outBytes) {
 *outFiles=0;*outBytes=0;
 if(!dir || !*dir)return;
 DIR *dp=opendir(dir);
 if(!dp)return;
 struct dirent *ent=nullptr;
 while((ent=readdir(dp))!=nullptr) {
  if(ent->d_name[0]=='.' && (!ent->d_name[1] || (ent->d_name[1]=='.' && !ent->d_name[2])))continue;
  char full[PATH_MAX];
  if(snprintf(full,sizeof full,"%s/%s",dir,ent->d_name)>=(int)sizeof full)continue;
  struct stat st={};
  if(stat(full,&st)==0 && S_ISREG(st.st_mode)){(*outFiles)++;(*outBytes)+=(uint64_t)st.st_size;}
 }
 closedir(dp);
}

// A selector this file lacks (iPadOS 27's QuartzCore sends setResponsibleTaskIDs:count: to every command buffer, which 17 never did): answered
// once as a no-op returning nil/0, and noted once, instead of the NSInvalidArgumentException that ended the render server. respondsToSelector:
// still answers NO, so a caller that asks first keeps its own fallback.
static NSMethodSignature *missingSignature(id self,SEL selector) {
 static std::mutex lock;static std::unordered_set<std::string> seen;
 std::string key=std::string(class_getName(object_getClass(self)))+" "+sel_getName(selector);
 {std::lock_guard<std::mutex> hold(lock);if(!seen.insert(key).second)return [NSMethodSignature signatureWithObjCTypes:"@@:"];}
 if(gMissing)gMissing(class_getName(object_getClass(self)),sel_getName(selector));
 noteProblem([NSString stringWithFormat:@"missing %s (answered nil)",key.c_str()]);
 return [NSMethodSignature signatureWithObjCTypes:"@@:"];
}
// The objects declare their Metal protocols, so a selector they lack can come with the protocol's own signature: a void method takes
// no return value (setting one traps in NSInvocation, SpringBoard crashed at launch) and a struct or double is answered with zeroes
// of its own size.
static void answerMissing(NSInvocation *invocation) {
 const NSUInteger length=invocation.methodSignature.methodReturnLength;
 if(!length)return;
 alignas(16) unsigned char zero[256]={};
 if(length<=sizeof zero)[invocation setReturnValue:zero];
}

@interface NBObject : NSObject
@property(atomic,copy) NSString *label;
// A command buffer names the object from now on (YES) until it completed or went (NO): a buffer or a texture is not discarded
// meanwhile (nmb_buffer_hold). YES where the object is discarded as the hold begins. Nothing for any other object.
- (BOOL)purgeHold:(BOOL)hold;
- (BOOL)keepForCommand:(NmbCommandBuffer *)command;
@end
// What the caller asked of setPurgeableState: (MTLResource, MTLHeap), for the telemetry's PG row: how much memory the process has declared
// discardable. [0..2] requests on buffers, textures, heaps; [3] bytes of the objects whose state is Volatile now, [4] of those whose
// state is Empty now; [5] bytes ever made volatile or empty, [6] bytes made non-volatile again, [7] the largest such object. An
// object carries which of [3] and [4] counts it (`counted`), so the two are exact for the states the caller was last told: one the
// bridge discarded since (NativeMetalPurge.rs) stays under Volatile until the caller asks again, and the bytes discarded now are the
// PGb row's.
static std::atomic<uint64_t> gPurgeable[8];
static void countPurgeable(uint8_t &counted,uint8_t slot,uint64_t bytes) {
 if(counted==slot)return;
 if(counted)gPurgeable[counted].fetch_sub(bytes,std::memory_order_relaxed);
 if(slot)gPurgeable[slot].fetch_add(bytes,std::memory_order_relaxed);
 if(slot && !counted) {
  gPurgeable[5].fetch_add(bytes,std::memory_order_relaxed);
  uint64_t big=gPurgeable[7].load(std::memory_order_relaxed);
  while(bytes>big && !gPurgeable[7].compare_exchange_weak(big,bytes,std::memory_order_relaxed)){}
 } else if(!slot && counted) gPurgeable[6].fetch_add(bytes,std::memory_order_relaxed);
 counted=slot;
}
static void armPurgeAge();
// A command names a buffer or texture that is discarded: its caller did not set it NonVolatile first, which Metal's contract asks
// for, and the command will find the resource placed again and emptied (what a purged resource shows on any GPU). Such a caller
// shows wrong pixels wherever the system purges, and here whenever a resource stays Volatile and idle for the purge age, so the
// first four distinct callers are kept with their call stacks, taken on the calling thread: for the telemetry's PU rows in the
// render server, and one line each in the system log of any process with diag=1 or log-gpu=1.
struct LateUse {uint64_t count;int depth;void *frames[10];};
static std::mutex gLateUseLock;
static LateUse gLateUses[4];
static unsigned gLateUseSites;
static std::atomic<uint64_t> gLateUseCount;
// A return address as its image and offset, for a line that names a caller without symbols.
static void lateUseFrame(const void *address,char *out,size_t size) {
 Dl_info info={};
 if(dladdr(address,&info) && info.dli_fbase) {
  const char *name=info.dli_fname?strrchr(info.dli_fname,'/'):nullptr;
  snprintf(out,size,"%.14s+%llx",name?name+1:"?",(unsigned long long)((uintptr_t)address-(uintptr_t)info.dli_fbase));
 } else snprintf(out,size,"%llx",(unsigned long long)(uintptr_t)address);
}
__attribute__((noinline)) static void noteLateUse() {
 gLateUseCount++;
 void *stack[12];
 const int depth=backtrace(stack,12);
 // Without this function and the command buffer's own: : the frontend method that named the resource, then its callers.
 const int skip=2,kept=std::max(0,std::min(depth-skip,10));
 std::lock_guard<std::mutex> lock(gLateUseLock);
 for(unsigned i=0;i<gLateUseSites;i++)
  if(gLateUses[i].depth==kept && !memcmp(gLateUses[i].frames,stack+skip,sizeof(void *)*(size_t)kept)){gLateUses[i].count++;return;}
 if(gLateUseSites==4)return;
 LateUse &site=gLateUses[gLateUseSites++];
 site.count=1;site.depth=kept;memcpy(site.frames,stack+skip,sizeof(void *)*(size_t)kept);
 if(!diagOn() && !logGpuOn())return;
 char text[10][32]={};
 for(int f=0;f<kept;f++)lateUseFrame(site.frames[f],text[f],sizeof text[f]);
 os_log(OS_LOG_DEFAULT,"NativeAdrenoMetal late use: a command names a discarded resource whose caller did not set it NonVolatile | "
  "%{public}s %{public}s %{public}s %{public}s %{public}s %{public}s %{public}s %{public}s",text[0],text[1],text[2],text[3],text[4],
  text[5],text[6],text[7]);
}
// The bridge's answer to setPurgeableState: (0: the call failed) as Metal's, counted. `before` is the state before the call (the
// state now for a query); the state after is the one asked, but Volatile asked of an Empty object leaves it Empty, as Metal does.
static MTLPurgeableState notePurgeable(unsigned kind,uint64_t answer,MTLPurgeableState asked,uint64_t bytes,uint8_t &counted,const char *what) {
 if(!answer){NBLOG(@"native-metal: %s setPurgeableState refused: %@",what,lastError());return (MTLPurgeableState)0;}
 // The contents were discarded and the object could not be placed again: it stays without memory, the answer is still Empty, and
 // its next use tries again and fails as an allocation fails.
 if(answer&NMB_PURGE_AGAIN_FAILED)NBLOG(@"native-metal: %s could not be placed again after its discard: %@",what,lastError());
 const MTLPurgeableState before=(MTLPurgeableState)(answer&0xff);
 gPurgeable[kind].fetch_add(1,std::memory_order_relaxed);
 const MTLPurgeableState after=asked==MTLPurgeableStateKeepCurrent || (answer&NMB_PURGE_AGAIN_FAILED) ||
                               (before==MTLPurgeableStateEmpty && asked==MTLPurgeableStateVolatile)?before:asked;
 countPurgeable(counted,after==MTLPurgeableStateVolatile?3:after==MTLPurgeableStateEmpty?4:0,bytes);
 // An object that may be discarded by age: the timer runs while there is one.
 if(after==MTLPurgeableStateVolatile || after==MTLPurgeableStateEmpty)armPurgeAge();
 return before;
}

static std::atomic<uint64_t> gNextTraceObjectID{1};
@implementation NBObject { std::atomic<uint64_t> _traceObjectID; }
- (id<MTLDevice>)device {return gDeviceObject;}
- (uint64_t)globalTraceObjectID {
 uint64_t current=_traceObjectID.load(std::memory_order_relaxed);
 if(current)return current;
 uint64_t allocated=gNextTraceObjectID.fetch_add(1,std::memory_order_relaxed);
 if(!allocated)allocated=gNextTraceObjectID.fetch_add(1,std::memory_order_relaxed);
 uint64_t expected=0;
 return _traceObjectID.compare_exchange_strong(expected,allocated,std::memory_order_relaxed)?allocated:expected;
}
- (BOOL)purgeHold:(BOOL)hold {(void)hold;return NO;}
- (BOOL)keepForCommand:(NmbCommandBuffer *)command {(void)command;return YES;}
- (NSMethodSignature *)methodSignatureForSelector:(SEL)selector {
 NSMethodSignature *signature=[super methodSignatureForSelector:selector];
 return signature?signature:missingSignature(self,selector);
}
- (void)forwardInvocation:(NSInvocation *)invocation {answerMissing(invocation);}
// SPI that attributes a resource's memory to another process (iPadOS 27 QuartzCore sends it for every buffer and texture). Nothing to attribute.
- (void)setResponsibleProcess:(int)pid {(void)pid;}
@end

// ---- resources ----
// The wait takes a strong snapshot of already-committed buffers; new commits require the
// caller's usual resource synchronization. Storage dependency checks are in the runtime.
static NSMutableSet *gInFlight;
static void waitForResource(id resource);
// Resource SPI the runtime has no state for: no protected content (Metal's default options), and no owner transfer
// (memory attribution is the kernel driver's, by the importing task), refused as not supported.
#define NB_RESOURCE_SPI \
- (uint64_t)protectionOptions {return 0;} \
- (id<MTLHeap>)heap {return _parentHeap;} \
- (int)setOwnerWithIdentity:(unsigned)identity {(void)identity;return 46; /* KERN_NOT_SUPPORTED */} \
- (void)waitUntilComplete {waitForResource(self);}
@interface NBBuffer : NBObject
@property(nonatomic) NmbBuffer *handle;
@property(nonatomic) MTLResourceOptions options;
@property(nonatomic) void *wrapped;
@property(nonatomic,strong) id<MTLHeap> parentHeap;   // the heap that made the buffer, nil otherwise
@property(nonatomic) NSUInteger heapOffset;
// A surface import's own surface object, which the runtime buffer retains until it is freed (surfaceBuffer); nullptr otherwise.
@property(nonatomic) IOSurfaceRef importedSurface;
@end
@interface NBTexture : NBObject
@property(nonatomic) NmbTexture *handle;
@property(nonatomic) uint32_t pvrtc;   // the PVRTC format the texture was asked for, decoded into its RGBA8 (0: none)
@property(nonatomic) uint32_t xr10;    // the Apple XR10 format asked for, carried on RGBA16Float (0: none)
- (void)replacePvrtcRegion:(MTLRegion)r mipmapLevel:(NSUInteger)level slice:(NSUInteger)slice withBytes:(const void *)bytes length:(size_t)length;
@property(nonatomic) NmbTextureDescriptor descriptor;
@property(nonatomic,strong) NBBuffer *buffer;
@property(nonatomic) IOSurfaceRef surface;
@property(nonatomic) NSUInteger surfacePlane;
@property(nonatomic) NSUInteger offset,rowBytes;
@property(nonatomic,strong) id<MTLTexture> parent;
@property(nonatomic) NSUInteger parentRelativeLevel,parentRelativeSlice;
@property(nonatomic,strong) id<MTLHeap> parentHeap;
@property(nonatomic) NSUInteger heapOffset;
@property(nonatomic) BOOL counted;   // its surface counted in use (countUse)
@property(nonatomic) uint32_t lastSurfaceSeed;
@property(nonatomic) BOOL hasSurfaceSeed;
- (void)countUse;
@end
// The render server counts the surfaces it uses in flight. By default (m2v-surface-use-cmdbuf=1)
// counts follow in-flight NBCommandBuffer ownership (own: -> disown at actual GPU completion),
// matching Apple AGXMetal so QuartzCore's cache evictor and CAImageQueue::did_display see
// IOSurfaceIsInUse == 0 once GPU compositing retires. Setting m2v-surface-use-cmdbuf=0 reverts to
// legacy NBTexture lifetime (countUse -> dealloc) for A/B comparison.
static const bool gCountsSurfaceUse=nativeIsRenderServer();
static bool surfaceUseCmdbufEnabled() {
 static std::atomic<int> cached{-1};
 int v=cached.load(std::memory_order_relaxed);
 if(v<0) {
  const char *env=getenv("METAL2VULKAN_SURFACE_USE_CMDBUF");
  v=(env && strcmp(env,"0")==0)?0:1;
  cached.store(v,std::memory_order_relaxed);
 }
 return v!=0;
}
// A no-copy import keeps its pages until the runtime frees it, which can be after the buffer object goes (a command buffer still using
// it). The owner's release (Metal's deallocator, an IOSurface's mapping) waits for that, as Metal's does: run earlier, the owner could
// unmap or reuse pages the GPU still reads or writes.
static std::atomic<uint64_t> gNoCopyAll,gNoCopyMade,gNoCopyReleased,gSurfaceImportsMade,gSurfaceImportsReleased;
static void releaseBlock(void *context,void *pointer,uint64_t length) {
 gNoCopyReleased++;
 DetailSpan timing(6,(uintptr_t)pointer,blockInvoke((__bridge id)context),true);
 void (^deallocator)(void *,NSUInteger)=(__bridge_transfer void (^)(void *,NSUInteger))context;deallocator(pointer,(NSUInteger)length);
}
static void releaseSurface(void *context,void *,uint64_t) {DetailSpan timing(7,(uintptr_t)context);gSurfaceImportsReleased++;CFRelease((IOSurfaceRef)context);}
@implementation NBBuffer {
 uint8_t _purgeCounted;   // which of gPurgeable[3] and [4] counts its bytes (0: neither)
}
- (BOOL)isAliasable {return nmb_buffer_is_aliasable(_handle);}
- (void)makeAliasable {if(!nmb_buffer_make_aliasable(_handle))NBLOG(@"native-metal: buffer makeAliasable: %@",lastError());}
- (BOOL)keepForCommand:(NmbCommandBuffer *)command {return nmb_command_buffer_keep(command,_handle,0);}
- (void)dealloc {
 DetailSpan timing(4,(uintptr_t)_handle);
 if(_purgeCounted)countPurgeable(_purgeCounted,0,nmb_buffer_length(_handle));
 nmb_buffer_release(_handle);
 // A heap whose last resource went may be discarded now: the age timer runs again if the heap waits for it.
 if(_parentHeap)armPurgeAge();
}
- (BOOL)purgeHold:(BOOL)hold {if(hold)return nmb_buffer_hold(_handle);nmb_buffer_unhold(_handle);return NO;}
- (NSUInteger)length {return nmb_buffer_length(_handle);}
- (void *)contents {return nmb_buffer_contents(_handle);}
- (uint64_t)gpuAddress {return nmb_buffer_gpu_address(_handle);}
- (MTLResourceOptions)resourceOptions {return _options;}
- (MTLStorageMode)storageMode {return (MTLStorageMode)((_options&MTLResourceStorageModeMask)>>MTLResourceStorageModeShift);}
- (MTLCPUCacheMode)cpuCacheMode {return (MTLCPUCacheMode)((_options&MTLResourceCPUCacheModeMask)>>MTLResourceCPUCacheModeShift);}
- (MTLHazardTrackingMode)hazardTrackingMode {return (MTLHazardTrackingMode)((_options&MTLResourceHazardTrackingModeMask)>>MTLResourceHazardTrackingModeShift);}
- (void)didModifyRange:(NSRange)range {(void)range;}
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
 return notePurgeable(0,nmb_buffer_set_purgeable_state(_handle,state),state,[self allocatedSize],_purgeCounted,"buffer");
}
- (NSUInteger)allocatedSize {return nmb_buffer_length(_handle);}
- (IOSurfaceRef)iosurface {return nullptr;}   // a buffer is never the backing of a surface here (surfaces back textures)
NB_RESOURCE_SPI
@end
// Reuse only an import still held by a texture/view or pending command. Weak
// values never extend a GPU allocation's lifetime. The strong buffer snapshot
// and its retained surface prevent object/address reuse during a hit. A new
// mapping, allocation identity or size needs a separate import; ordinary
// caller-owned no-copy buffers do not enter this cache.
static NSMapTable<NSValue *,NBBuffer *> *gSurfaceImports;
static std::mutex gSurfaceImportLock;
// Core Animation makes a texture of each window surface at every frame and drops it when the frame completes, so the weak table
// lost the import between frames and each frame imported every surface again (allocate, map, free). As Metal keeps a surface's GPU
// mapping for as long as the surface lives, an import stays held while anything else in this process still retains its surface (the
// import's own retain is the only one left once the surface is gone), and everything held goes back when the system reports memory
// pressure. No count or age limit: held imports whose surface is gone are let go at the next import, at every command buffer's
// completion and on memory pressure (native_bridge_metal_trim_surface_imports).
#include <map>
#include <tuple>
struct HeldImport {NBBuffer *buffer;IOSurfaceRef surface;};
// Under gSurfaceImportLock. Never destroyed: a completion thread may still trim it while the process exits.
static auto &gHeldImports=*new std::map<std::tuple<uint64_t,uint64_t,uint64_t>,HeldImport>;
static NSUInteger gSurfaceImportsPruned=64;     // the table size at which dead associations are next pruned
// Drops (into `gone`, released by the caller outside the lock) every held import whose surface only the import still retains, or every
// one when `all`.
static void pruneHeldImports(bool all,std::vector<NBBuffer *> &gone) {
 for(auto it=gHeldImports.begin();it!=gHeldImports.end();) {
  if(all || CFGetRetainCount(it->second.surface)<=1){gone.push_back(it->second.buffer);it=gHeldImports.erase(it);}
  else ++it;
 }
}
static void trimHeldImports(bool all) {
 std::vector<NBBuffer *> gone;
 {std::lock_guard<std::mutex> lock(gSurfaceImportLock);pruneHeldImports(all,gone);}
 gone.clear();   // the imports' last frontend references go here, outside the lock
}
extern "C" void native_bridge_metal_trim_surface_imports(void) {trimHeldImports(false);}
// The system's memory pressure events this process got, for the telemetry's PE row: [0] warnings, [1] critical ones, [2] the blocks
// the runtime gave back at them.
static std::atomic<uint64_t> gPressureEvents[3];
// Discards the buffers, textures and heaps the caller declared Volatile or Empty that nothing uses (NativeMetalPurge.rs): all of
// them for cause 0, the system's memory pressure signal, as the kernel purges volatile memory when it needs pages; for cause 1 those
// idle for idleMs. The bytes discarded. Nothing with the boot argument gpu-purge=0.
// With diag=1, a process other than the render server (whose table has the PGb and PGc rows) writes a line for each pass that
// discarded something: the pass's MiB and cause, then the process's totals (nmb_device_purge_counts): MiB discarded now, at
// pressure and by age, placed again by a NonVolatile request and by another use (a caller that used a discarded resource without
// setting it NonVolatile first), Empty answers, MiB never discardable because a pointer or address was handed out, placements again
// that failed. At most one line a pass, and the age timer passes twice an age.
extern "C" uint64_t native_bridge_metal_purge(uint32_t cause,uint64_t idleMs) {
 if(!gDevice)return 0;
 const uint64_t discarded=nmb_device_purge(gDevice,cause,idleMs);
 if(discarded && diagOn() && !isRenderServer()) {
  uint64_t pg[16]={};
  (void)nmb_device_purge_counts(gDevice,pg);
  os_log(OS_LOG_DEFAULT,"NativeAdrenoMetal purge: %lluK by %{public}s | out %lluM pressure %lluM age %lluM | again %lluM use %lluM empty %llu | "
   "pinned %lluM fail %llu",(unsigned long long)(discarded>>10),cause?"age":"pressure",(unsigned long long)(pg[9]>>20),
   (unsigned long long)(pg[1]>>20),(unsigned long long)(pg[3]>>20),(unsigned long long)(pg[5]>>20),(unsigned long long)(pg[7]>>20),
   (unsigned long long)pg[8],(unsigned long long)(pg[11]>>20),(unsigned long long)pg[15]);
 }
 return discarded;
}
extern "C" bool native_bridge_metal_purge_counts(uint64_t out[16]) {return gDevice && nmb_device_purge_counts(gDevice,out);}
// What a memory pressure event gives back: the surface imports held between frames, what the caller declared discardable (first,
// so the blocks it empties go with the rest), then the runtime's parked objects and its spare and kept empty blocks (bridge patches
// 0021 and 0034), as Metal's resource cache gives memory back. The bytes discarded.
static uint64_t trimTurnipBoCache(uint64_t maxAgeS) {
 const char *idleEnv=getenv("TU_DARWIN_BO_CACHE_IDLE_TRIM");
 if(!idleEnv || idleEnv[0]!='1' || idleEnv[1]!=0) return 0;
 static dispatch_once_t once;
 static uint64_t (*cacheTrim)(uint64_t);
 dispatch_once(&once,^{
  if(!gLoaderPath.empty()) {
   if(void *turnip=dlopen(gLoaderPath.c_str(),RTLD_NOW|RTLD_NOLOAD))
    cacheTrim=(uint64_t (*)(uint64_t))dlsym(turnip,"tu_darwin_bo_cache_trim");
  }
 });
 return cacheTrim ? cacheTrim(maxAgeS) : 0;
}
extern "C" uint64_t native_bridge_metal_relieve_memory(void) {
 trimHeldImports(true);
 const uint64_t discarded=native_bridge_metal_purge(0,0);
 const size_t released=gDevice ? nmb_device_release_kept_memory(gDevice) : 0;
 gPressureEvents[2]+=released;
 trimTurnipBoCache(0);
 if(released>0) {
  // Follow-up trim after m2v-blocks finishes Wait::over -> vkFreeMemory asynchronously.
  dispatch_after(dispatch_time(DISPATCH_TIME_NOW,250*(int64_t)NSEC_PER_MSEC),
                 dispatch_get_global_queue(QOS_CLASS_UTILITY,0),^{ trimTurnipBoCache(0); });
 }
 return discarded;
}
// Pressure events are rare on a system whose GPU memory is wired (one warning in the five boots of run61's log archive, with 3.1 of
// 4.72 GiB wired), so what stays Volatile or Empty and idle for the runtime's spare block age goes by age too. The timer runs only
// while something may still go: armed by a setPurgeableState: that leaves an object Volatile or Empty, and again by a pass that
// left some. Two passes an age, so an object goes at most half an age late.
static void armPurgeAge() {
 static std::atomic<bool> armed;
 if(!gDevice || !nmb_device_purge_pending(gDevice) || armed.exchange(true))return;
 const uint64_t age=nmb_purge_age_ms();
 dispatch_after(dispatch_time(DISPATCH_TIME_NOW,(int64_t)(age/2)*(int64_t)NSEC_PER_MSEC),dispatch_get_global_queue(QOS_CLASS_UTILITY,0),^{
  armed.store(false);
  const uint64_t discarded=native_bridge_metal_purge(1,age);
  if(discarded>0 && gDevice) {
   const char *trimEnv=getenv("METAL2VULKAN_TRIM_RESERVES");
   if(trimEnv && trimEnv[0]=='1' && trimEnv[1]==0) {
    const size_t released=nmb_device_release_kept_memory(gDevice);
    gPressureEvents[2]+=released;
    trimTurnipBoCache(1);
   }
  }
  armPurgeAge();
 });
}
static void watchImportPressure() {
 static dispatch_once_t once;
 // The source lives as long as the process: a source whose last reference goes is taken off its event queue, and this file's
 // objects are reference counted by the compiler, so one held only by a local of the block below never delivered an event.
 static dispatch_source_t source;
 dispatch_once(&once,^{
  source=dispatch_source_create(DISPATCH_SOURCE_TYPE_MEMORYPRESSURE,0,
   DISPATCH_MEMORYPRESSURE_WARN|DISPATCH_MEMORYPRESSURE_CRITICAL,dispatch_get_global_queue(QOS_CLASS_UTILITY,0));
  if(!source)return;
  dispatch_source_set_event_handler(source,^{
   gPressureEvents[dispatch_source_get_data(source)&DISPATCH_MEMORYPRESSURE_CRITICAL?1:0]++;
   native_bridge_metal_relieve_memory();
  });
  dispatch_activate(source);
 });
}
// The entry records the surface object the import itself retains, never the caller's: a hit may come with another object for the same
// surface, which nothing here retains, and a later prune read its retain count after the caller freed it (backboardd died on the isa
// authentication inside CFGetRetainCount, called from pruneHeldImports at a command buffer's completion).
static void holdImport(uint64_t identity,uint64_t address,uint64_t bytes,NBBuffer *buffer,std::vector<NBBuffer *> &gone) {
 pruneHeldImports(false,gone);
 gHeldImports[{identity,address,bytes}]={buffer,buffer.importedSurface};
}
static uint32_t surfaceSeed(const void *context);
static NBBuffer *surfaceBuffer(IOSurfaceRef surface,void *base,size_t bytes) {
 struct Key {uint64_t identity,address,bytes;};
 const Key value={IOSurfaceGetID(surface),(uintptr_t)base,bytes};
 NSValue *key=value.identity?[NSValue valueWithBytes:&value objCType:@encode(Key)]:nil;
 watchImportPressure();
 std::vector<NBBuffer *> gone;   // declared before the lock: released after it
 std::lock_guard<std::mutex> lock(gSurfaceImportLock);
 if(!gSurfaceImports)gSurfaceImports=[NSMapTable strongToWeakObjectsMapTable];
 NBBuffer *buffer=key?[gSurfaceImports objectForKey:key]:nil;
 if(buffer){if(key)holdImport(value.identity,value.address,value.bytes,buffer,gone);return buffer;}
 // The surface keeps its CPU mapping (the imported pages) until the import is freed.
 NmbBuffer *handle=nmb_buffer_new_no_copy_releasing(gDevice,base,bytes,MTLResourceStorageModeShared,releaseSurface,(void *)CFRetain(surface));
 if(!handle){CFRelease(surface);NBLOG(@"native-metal: surface import refused: %@",lastError());return nil;}
 // M4.8 P0-B1: register live IOSurfaceGetSeed reader; surface is retained until releaseSurface runs
 // strictly after m2v unregisters the VkDeviceMemory in free_own().
 nmb_buffer_set_surface_seed_source(handle,surfaceSeed,(const void *)surface);
 gSurfaceImportsMade++;buffer=[NBBuffer new];buffer.handle=handle;buffer.options=MTLResourceStorageModeShared;buffer.importedSurface=surface;
 if(key) {
  // Associations whose import is gone are pruned whenever the table has doubled since the last pruning; a live one is never evicted.
  if(gSurfaceImports.count>=gSurfaceImportsPruned) {
   for(NSValue *old in gSurfaceImports.keyEnumerator.allObjects)
    if(![gSurfaceImports objectForKey:old])[gSurfaceImports removeObjectForKey:old];
   gSurfaceImportsPruned=MAX(gSurfaceImports.count*2,(NSUInteger)64);
  }
  [gSurfaceImports setObject:buffer forKey:key];
  holdImport(value.identity,value.address,value.bytes,buffer,gone);
 }
 return buffer;
}
// PVRTC (PowerVR's compressed formats, MTLPixelFormatPVRTC_* 160-167) has no Vulkan format on Adreno, and metal2vulkan keeps such a
// texture's blocks for copies only: every command that samples it is refused (GFXBench's T-Rex drew nothing, half its command
// buffers refused). So a PVRTC texture is made RGBA8 (sRGB for the sRGB formats), still answers its own pixelFormat, and its blocks
// are decoded on the CPU as they are written: replaceRegion, and a copy from a buffer, which is done as the copy is encoded. The
// decoder is PVRTC1's: a block (8 bytes, 4 x 4 texels at 4 bits, 8 x 4 at 2) is a modulation word and a colour word with two
// colours, A (bits 15-1) and B (bits 31-16), each opaque (RGB 5:5:4 or 5:5:5) or translucent (ARGB 3:4:4:3 or 3:4:4:4); every
// texel blends the A and B images, each interpolated bilinearly between the four block centres around it (wrapping at the edges),
// by its modulation value. A level's blocks lie in Morton order, the y bit lowest. The 2-bit format's interpolated modulation
// mode is approximated (the texels it stores, their neighbours' mean between).
static bool isPvrtc(uint64_t format) {return format>=160 && format<=167;}
static uint64_t pvrtcCarrier(uint64_t format) {return (format&1)?71 /* RGBA8Unorm_sRGB */:70 /* RGBA8Unorm */;}
// Carry GPU-owned Apple XR10 textures and render/tile pipelines on RGBA16Float (115) when the backend
// does not support ExtendedRange textures or blended XR10 render pipelines directly.
static bool isXr10Format(uint64_t format) {return format==550 || format==552 || format==554 || format==555 || format==576 || format==577;}
static uint64_t xr10Carrier(uint64_t format) {(void)format;return 115 /* MTLPixelFormatRGBA16Float */;}
struct PvrtcColor {float r,g,b,a;};
static int pvrtc45(int v) {return (v<<1)|(v>>3);}
static int pvrtc35(int v) {return (v<<2)|(v>>1);}
static PvrtcColor pvrtcColor(uint32_t word,bool b) {
 const uint32_t w=b?word>>16:word&0xffff;
 int r,g,bl,a;
 if(w&0x8000) {
  r=(w>>10)&31;g=(w>>5)&31;bl=b?(int)(w&31):pvrtc45((w>>1)&15);a=15;
 } else {
  r=pvrtc45((w>>8)&15);g=pvrtc45((w>>4)&15);bl=b?pvrtc45(w&15):pvrtc35((w>>1)&7);a=((w>>12)&7)<<1;
 }
 return {r/31.0f,g/31.0f,bl/31.0f,a/15.0f};
}
static uint32_t pvrtcMorton(uint32_t x,uint32_t y,uint32_t across,uint32_t down) {
 const uint32_t smaller=std::min(across,down);
 uint32_t index=0,shift=0;
 for(uint32_t bit=1;bit<smaller;bit<<=1){if(y&bit)index|=1u<<shift;shift++;if(x&bit)index|=1u<<shift;shift++;}
 if(across>down)index|=(x/smaller)<<shift;else if(down>across)index|=(y/smaller)<<shift;
 return index;
}
// Decodes a level of width x height texels from `length` bytes of blocks into RGBA8 rows of width * 4 bytes.
static void pvrtcDecode(const uint8_t *data,size_t length,uint32_t width,uint32_t height,bool twoBit,bool alpha,uint8_t *out) {
 const int bw=twoBit?8:4,bh=4;
 uint32_t across=1,down=1;
 while(across*bw<width)across<<=1;
 while(down*bh<height)down<<=1;
 std::vector<PvrtcColor> colorA(across*down),colorB(across*down);
 std::vector<uint32_t> modulation(across*down),mode(across*down);
 for(uint32_t y=0;y<down;y++)for(uint32_t x=0;x<across;x++) {
  const size_t at=(size_t)pvrtcMorton(x,y,across,down)*8;uint32_t m=0,c=0;
  if(at+8<=length){memcpy(&m,data+at,4);memcpy(&c,data+at+4,4);}
  const size_t i=y*across+x;modulation[i]=m;mode[i]=c&1;colorA[i]=pvrtcColor(c,false);colorB[i]=pvrtcColor(c,true);
 }
 static const int fourBit[2][4]={{0,3,5,8},{0,4,4,8}};
 for(uint32_t y=0;y<height;y++)for(uint32_t x=0;x<width;x++) {
  // The four block centres around the texel, and its weights between them.
  const int px=(int)x-bw/2,py=(int)y-bh/2;
  const int x0=px>=0?px/bw:-((bw-1-px)/bw),y0=py>=0?py/bh:-((bh-1-py)/bh);
  const float fx=(float)(px-x0*bw)/bw,fy=(float)(py-y0*bh)/bh;
  auto at=[&](int bx,int by){return (size_t)(((by%(int)down)+(int)down)%(int)down)*across+(size_t)(((bx%(int)across)+(int)across)%(int)across);};
  const size_t p=at(x0,y0),q=at(x0+1,y0),r=at(x0,y0+1),t=at(x0+1,y0+1);
  auto blend=[&](const std::vector<PvrtcColor> &c){
   PvrtcColor o;
   o.r=(c[p].r*(1-fx)+c[q].r*fx)*(1-fy)+(c[r].r*(1-fx)+c[t].r*fx)*fy;
   o.g=(c[p].g*(1-fx)+c[q].g*fx)*(1-fy)+(c[r].g*(1-fx)+c[t].g*fx)*fy;
   o.b=(c[p].b*(1-fx)+c[q].b*fx)*(1-fy)+(c[r].b*(1-fx)+c[t].b*fx)*fy;
   o.a=(c[p].a*(1-fx)+c[q].a*fx)*(1-fy)+(c[r].a*(1-fx)+c[t].a*fx)*fy;
   return o;};
  const PvrtcColor a=blend(colorA),b=blend(colorB);
  // The texel's own block: its modulation.
  const size_t own=(size_t)(y/bh)%down*across+(size_t)(x/bw)%across;
  const uint32_t m=modulation[own],tx=x%bw,ty=y%bh;
  int weight=0;bool punch=false;
  if(!twoBit) {
   const int v=(int)((m>>(2*(ty*4+tx)))&3);weight=fourBit[mode[own]][v];punch=mode[own] && v==2;
  } else if(!mode[own]) {
   weight=((m>>(ty*8+tx))&1)?8:0;
  } else {
   auto stored=[&](uint32_t sx){return fourBit[0][(m>>(2*((ty*8+sx)/2)))&3];};
   weight=((tx+ty)&1)?(stored((tx+7)%8)+stored((tx+1)%8))/2:stored(tx);
  }
  const float w=weight/8.0f;
  uint8_t *o=out+((size_t)y*width+x)*4;
  o[0]=(uint8_t)lrintf((a.r+(b.r-a.r)*w)*255.0f);o[1]=(uint8_t)lrintf((a.g+(b.g-a.g)*w)*255.0f);
  o[2]=(uint8_t)lrintf((a.b+(b.b-a.b)*w)*255.0f);
  o[3]=!alpha?255:punch?0:(uint8_t)lrintf((a.a+(b.a-a.a)*w)*255.0f);
 }
}
static size_t pvrtcLevelBytes(uint32_t width,uint32_t height,bool twoBit) {
 uint32_t across=1,down=1;
 while(across*(twoBit?8u:4u)<width)across<<=1;
 while(down*4u<height)down<<=1;
 return (size_t)across*down*8;
}
// All clients use one sample by default. The override also allows host qualification.
static bool singleSample() {
 static const bool enabled=[] {
  if(const char *value=getenv("NATIVE_METAL_SINGLE_SAMPLE"))return strcmp(value,"0")!=0;
  return true;
 }();
 return enabled;
}
static bool honestSamplesEnabled() {
 static const bool enabled=[] {
  const char *value=getenv("METAL2VULKAN_HONEST_SAMPLES");
  return value && strcmp(value,"0")!=0;
 }();
 return enabled;
}
static bool waitSchedSurfaceEnabled() {
 static const bool enabled=[] {
  const char *value=getenv("METAL2VULKAN_WAIT_SCHED_SURFACE");
  return !value || strcmp(value,"0")!=0;
 }();
 return enabled;
}
static uint64_t packedSwizzle(MTLTextureSwizzleChannels s) {
 return (1ull<<32)|(uint64_t)s.red|((uint64_t)s.green<<8)|((uint64_t)s.blue<<16)|((uint64_t)s.alpha<<24);
}
static bool textureDescriptor(MTLTextureDescriptor *d,NmbTextureDescriptor *out) {
 if(!d)return false;
 *out={(uint64_t)d.textureType,(uint64_t)d.pixelFormat,d.width,d.height,d.depth,d.mipmapLevelCount,d.sampleCount,d.arrayLength,(uint64_t)d.usage,(uint64_t)d.resourceOptions,
       textureRotation(d),textureFlag(d,"framebufferOnly"),textureFlag(d,"isDrawable"),packedSwizzle(d.swizzle),(uint64_t)d.allowGPUOptimizedContents};
 if(singleSample() && out->samples>1) {
  out->samples=1;
  if(out->type==MTLTextureType2DMultisample)out->type=MTLTextureType2D;
  if(out->type==MTLTextureType2DMultisampleArray)out->type=MTLTextureType2DArray;
  // A preserved attachment may be copied to its resolve target after the pass.
  if((out->options&MTLResourceStorageModeMask)==MTLResourceStorageModeMemoryless)
   out->options=(out->options&~MTLResourceStorageModeMask)|MTLResourceStorageModePrivate;
 }
 if(isPvrtc(out->format)) {
  static std::atomic<bool> told;
  if(!told.exchange(true)){const char *note="native-metal: PVRTC textures are made RGBA8 and decoded on the CPU\n";(void)!write(2,note,strlen(note));}
  out->format=pvrtcCarrier(out->format);out->usage|=MTLTextureUsageShaderRead;
 }
 return true;
}
@implementation NBTexture {
 uint8_t _purgeCounted;   // as NBBuffer's
}
- (BOOL)purgeHold:(BOOL)hold {if(hold)return nmb_texture_hold(_handle);nmb_texture_unhold(_handle);return NO;}
- (NSUInteger)allocatedSize {return nmb_texture_allocated_size(_handle);}
- (BOOL)isAliasable {return nmb_texture_is_aliasable(_handle);}
- (void)makeAliasable {if(!nmb_texture_make_aliasable(_handle))NBLOG(@"native-metal: texture makeAliasable: %@",lastError());}
- (MTLTextureSwizzleChannels)swizzle {
 const uint64_t s=_descriptor.swizzle;
 return MTLTextureSwizzleChannelsMake((MTLTextureSwizzle)(s&255),(MTLTextureSwizzle)((s>>8)&255),(MTLTextureSwizzle)((s>>16)&255),(MTLTextureSwizzle)((s>>24)&255));
}
- (BOOL)keepForCommand:(NmbCommandBuffer *)command {return nmb_command_buffer_keep(command,_handle,1);}
- (void)dealloc {
 DetailSpan timing(5,(uintptr_t)_handle);
 if(_purgeCounted)countPurgeable(_purgeCounted,0,nmb_texture_allocated_size(_handle));
 nmb_texture_release(_handle);if(_surface){if(_counted)IOSurfaceDecrementUseCount(_surface);CFRelease(_surface);}
 // What it was made of (a viewed texture, a buffer, a heap) may be discarded now: the age timer runs again if that waits for it.
 if(_parent || _parentHeap || _buffer)armPurgeAge();
}
- (void)countUse {if(surfaceUseCmdbufEnabled())return;if(_surface && !_counted && gCountsSurfaceUse){IOSurfaceIncrementUseCount(_surface);_counted=YES;}}
- (MTLTextureType)textureType {return (MTLTextureType)_descriptor.type;}
- (MTLPixelFormat)pixelFormat {return (MTLPixelFormat)(_pvrtc?_pvrtc:(_xr10?_xr10:_descriptor.format));}
- (NSUInteger)width {return _descriptor.width;}
- (NSUInteger)height {return _descriptor.height;}
- (NSUInteger)depth {return _descriptor.depth;}
- (NSUInteger)mipmapLevelCount {return _descriptor.levels;}
- (NSUInteger)sampleCount {return _descriptor.samples;}
- (NSUInteger)arrayLength {return _descriptor.array_length;}
- (MTLTextureUsage)usage {return (MTLTextureUsage)_descriptor.usage;}
- (MTLResourceOptions)resourceOptions {return (MTLResourceOptions)_descriptor.options;}
- (MTLStorageMode)storageMode {return (MTLStorageMode)((_descriptor.options&MTLResourceStorageModeMask)>>MTLResourceStorageModeShift);}
- (MTLCPUCacheMode)cpuCacheMode {return (MTLCPUCacheMode)((_descriptor.options&MTLResourceCPUCacheModeMask)>>MTLResourceCPUCacheModeShift);}
- (BOOL)isFramebufferOnly {return _descriptor.framebuffer_only!=0;}
- (BOOL)isDrawable {return _descriptor.is_drawable!=0;}
- (BOOL)allowGPUOptimizedContents {return _descriptor.allow_gpu_optimized_contents!=0;}
- (IOSurfaceRef)iosurface {return _surface;}
- (NSUInteger)iosurfacePlane {return _surfacePlane;}
- (id<MTLBuffer>)buffer {return _surface?nil:(id<MTLBuffer>)_buffer;}
- (NSUInteger)bufferOffset {return _offset;}
- (NSUInteger)bufferBytesPerRow {return _rowBytes;}
- (id<MTLTexture>)parentTexture {return _parent;}
- (NSUInteger)rotation {return _descriptor.rotation;}
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
 return notePurgeable(1,nmb_texture_set_purgeable_state(_handle,state),state,[self allocatedSize],_purgeCounted,"texture");
}
NB_RESOURCE_SPI
- (id<MTLTexture>)view:(NmbTexture *)handle {
 if(!handle){NBLOG(@"native-metal: texture view refused: %@",lastError());return nil;}
 NBTexture *view=[NBTexture new];view.handle=handle;NmbTextureDescriptor descriptor;nmb_texture_describe(handle,&descriptor);view.descriptor=descriptor;
 view.parent=(id<MTLTexture>)self;view.buffer=_buffer;view.offset=_offset;view.rowBytes=_rowBytes;
 if(_surface){view.surface=(IOSurfaceRef)CFRetain(_surface);view.surfacePlane=_surfacePlane;view.hasSurfaceSeed=_hasSurfaceSeed;view.lastSurfaceSeed=_lastSurfaceSeed;[view countUse];}
 return (id<MTLTexture>)view;
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)format {
 const uint32_t origXr10=(_xr10 && isXr10Format(format))?(uint32_t)format:0;
 if(isPvrtc(format))format=(MTLPixelFormat)pvrtcCarrier(format);
 else if(origXr10)format=(MTLPixelFormat)xr10Carrier(format);
 NBTexture *v=(NBTexture *)[self view:nmb_texture_new_view(_handle,format,0,nullptr,nullptr,true)];
 if(v && origXr10)v.xr10=origXr10;
 return (id<MTLTexture>)v;
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)format textureType:(MTLTextureType)type levels:(NSRange)levels slices:(NSRange)slices {
 const uint64_t l[2]={levels.location,levels.length},s[2]={slices.location,slices.length};
 const uint32_t origXr10=(_xr10 && isXr10Format(format))?(uint32_t)format:0;
 if(isPvrtc(format))format=(MTLPixelFormat)pvrtcCarrier(format);
 else if(origXr10)format=(MTLPixelFormat)xr10Carrier(format);
 NBTexture *v=(NBTexture *)[self view:nmb_texture_new_view(_handle,format,type,l,s,false)];
 if(v){v.parentRelativeLevel=levels.location;v.parentRelativeSlice=slices.location;if(origXr10)v.xr10=origXr10;}
 return (id<MTLTexture>)v;
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)format textureType:(MTLTextureType)type levels:(NSRange)levels slices:(NSRange)slices swizzle:(MTLTextureSwizzleChannels)swizzle {
 const uint64_t l[2]={levels.location,levels.length},r[2]={slices.location,slices.length};
 const uint32_t origXr10=(_xr10 && isXr10Format(format))?(uint32_t)format:0;
 if(isPvrtc(format))format=(MTLPixelFormat)pvrtcCarrier(format);
 else if(origXr10)format=(MTLPixelFormat)xr10Carrier(format);
 NBTexture *v=(NBTexture *)[self view:nmb_texture_new_view_swizzle(_handle,format,type,l,r,packedSwizzle(swizzle))];
 if(v){v.parentRelativeLevel=levels.location;v.parentRelativeSlice=slices.location;if(origXr10)v.xr10=origXr10;}
 return (id<MTLTexture>)v;
}
- (void)replaceRegion:(MTLRegion)r mipmapLevel:(NSUInteger)level slice:(NSUInteger)slice withBytes:(const void *)bytes bytesPerRow:(NSUInteger)row bytesPerImage:(NSUInteger)image {
 const uint64_t region[6]={r.origin.x,r.origin.y,r.origin.z,r.size.width,r.size.height,r.size.depth};
 const uint64_t length=(r.size.depth>1?image*(r.size.depth-1):0)+row*r.size.height;
 if(gLogTextures && textureLogTurn())
  GLOG(@"native-metal: texture-log %llu replaceRegion origin %lu,%lu size %lux%lu level %lu slice %lu rows %lu | texture %llux%llu fmt %llu "
        @"options %llx surface %u",(unsigned long long)gTexturesLogged.load(),(unsigned long)r.origin.x,(unsigned long)r.origin.y,
        (unsigned long)r.size.width,(unsigned long)r.size.height,(unsigned long)level,(unsigned long)slice,(unsigned long)row,
        (unsigned long long)_descriptor.width,(unsigned long long)_descriptor.height,(unsigned long long)_descriptor.format,
        (unsigned long long)_descriptor.options,_surface?IOSurfaceGetID(_surface):0u);
 if(_pvrtc) {   // PVRTC blocks: decoded into the RGBA8 texture (the region taken as a whole level of its size)
  [self replacePvrtcRegion:r mipmapLevel:level slice:slice withBytes:bytes length:pvrtcLevelBytes((uint32_t)r.size.width,(uint32_t)r.size.height,
   _pvrtc==160 || _pvrtc==161 || _pvrtc==164 || _pvrtc==165)];
  return;
 }
 if(!nmb_texture_replace(_handle,region,level,slice,bytes,row,image,length)) {
  NBLOG(@"native-metal: replaceRegion refused: %@",lastError());
 } else if(_surface) {
  // M4.8 P0-B1 cross-process coherence: bump kernel-global IOSurfaceGetSeed() strictly AFTER
  // nmb_texture_replace() wrote host bytes (IOSurfaceLock(0) is recursive-safe on Darwin).
  IOSurfaceLock(_surface,0,nullptr);
  IOSurfaceUnlock(_surface,0,nullptr);
  _hasSurfaceSeed=NO;
 }
}
- (void)replacePvrtcRegion:(MTLRegion)r mipmapLevel:(NSUInteger)level slice:(NSUInteger)slice withBytes:(const void *)bytes length:(size_t)length {
 const bool twoBit=_pvrtc==160 || _pvrtc==161 || _pvrtc==164 || _pvrtc==165,alpha=_pvrtc>=164;
 const uint32_t width=(uint32_t)r.size.width,height=(uint32_t)r.size.height;
 if(!bytes || !width || !height)return;
 std::vector<uint8_t> rgba((size_t)width*height*4);
 pvrtcDecode((const uint8_t *)bytes,length,width,height,twoBit,alpha,rgba.data());
 const uint64_t region[6]={r.origin.x,r.origin.y,r.origin.z,width,height,1};
 if(!nmb_texture_replace(_handle,region,level,slice,rgba.data(),(uint64_t)width*4,(uint64_t)width*4*height,rgba.size())) {
  NBLOG(@"native-metal: PVRTC replaceRegion refused: %@",lastError());
 } else if(_surface) {
  IOSurfaceLock(_surface,0,nullptr);
  IOSurfaceUnlock(_surface,0,nullptr);
  _hasSurfaceSeed=NO;
 }
}
- (void)replaceRegion:(MTLRegion)r mipmapLevel:(NSUInteger)level withBytes:(const void *)bytes bytesPerRow:(NSUInteger)row {
 [self replaceRegion:r mipmapLevel:level slice:0 withBytes:bytes bytesPerRow:row bytesPerImage:row*r.size.height];
}
- (void)getBytes:(void *)bytes bytesPerRow:(NSUInteger)row bytesPerImage:(NSUInteger)image fromRegion:(MTLRegion)r mipmapLevel:(NSUInteger)level slice:(NSUInteger)slice {
 const uint64_t region[6]={r.origin.x,r.origin.y,r.origin.z,r.size.width,r.size.height,r.size.depth};
 const uint64_t length=(r.size.depth>1?image*(r.size.depth-1):0)+row*r.size.height;
 if(!nmb_texture_get_bytes(_handle,bytes,row,image,length,region,level,slice))NBLOG(@"native-metal: getBytes refused: %@",lastError());
}
- (void)getBytes:(void *)bytes bytesPerRow:(NSUInteger)row fromRegion:(MTLRegion)r mipmapLevel:(NSUInteger)level {
 [self getBytes:bytes bytesPerRow:row bytesPerImage:row*r.size.height fromRegion:r mipmapLevel:level slice:0];
}
@end
// A command can use many independent imports/views of one IOSurface. Their
// owners keep the mapping live through this phase. Maintain each exact CPU
// range once; no address identity or decision is carried into another phase
// or command, and distinct/partially overlapping ranges retain their calls.
// iPadOS 27's sys_dcache_flush is a barrier alone (dsb ish; ret): the call did no maintenance, while finding each surface's base address
// (IOSurfaceGetBaseAddress maps it into the task the first time) and sorting the ranges cost CPU on every commit and completion. The
// kernel keeps imports right without it: read-only ones are mapped coherent, GPU-written ones are cleaned and invalidated when mapped and
// unmapped, and write-combined surfaces hold no line at all.
#if (defined(__IPHONE_OS_VERSION_MIN_REQUIRED) && __IPHONE_OS_VERSION_MIN_REQUIRED >= 270000) || \
    (TARGET_OS_OSX && defined(__MAC_OS_X_VERSION_MIN_REQUIRED) && __MAC_OS_X_VERSION_MIN_REQUIRED >= 270000)
static constexpr bool kSurfaceFlush=false;
#else
static constexpr bool kSurfaceFlush=true;
#endif
// Diagnostic: while /private/var/ngpu/debug/no-surface-flush exists when the process starts, no surface is flushed here either.
static const bool gSkipSurfaceFlush=access("/private/var/ngpu/debug/no-surface-flush",F_OK)==0;
static uint64_t flushSurfaces(NSMutableSet *surfaces) {
 if(!kSurfaceFlush || !surfaces.count || gSkipSurfaceFlush)return 0;
 std::vector<std::pair<uintptr_t,size_t>> ranges;
 ranges.reserve(surfaces.count);
 for(NBTexture *texture in surfaces)if(texture.surface)
  ranges.emplace_back(reinterpret_cast<uintptr_t>(IOSurfaceGetBaseAddress(texture.surface)),IOSurfaceGetAllocSize(texture.surface));
 std::sort(ranges.begin(),ranges.end());
 const auto last=std::unique(ranges.begin(),ranges.end());
 gSurfaceFlushDuplicates+=(uint64_t)(ranges.end()-last);
 uint64_t flushed=0;
 for(auto it=ranges.begin();it!=last;++it) {
  const uint64_t began=nowUs();
  sys_dcache_flush(reinterpret_cast<void *>(it->first),it->second);
  gSurfaceFlushBytes+=it->second;gTimeSurfaceFlush.add(began);flushed+=it->second;
 }
 return flushed;
}
static NBTexture *textureOnBuffer(NBBuffer *buffer,MTLTextureDescriptor *d,NSUInteger offset,NSUInteger row,bool surface) {
 NmbTextureDescriptor descriptor;if(!buffer || !textureDescriptor(d,&descriptor))return nil;
 NmbTexture *handle=nmb_texture_new_on_buffer(buffer.handle,&descriptor,offset,row,surface);
 if(!handle){NBLOG(@"native-metal: texture over buffer refused: %@",lastError());return nil;}
 NBTexture *texture=[NBTexture new];texture.handle=handle;nmb_texture_describe(handle,&descriptor);texture.descriptor=descriptor;
 texture.buffer=buffer;texture.offset=offset;texture.rowBytes=row;return texture;
}
// myron: a two-plane extended-range surface ('b3a8', RGB10A8_2P_XR10) whose planes report no row bytes. IOSurfaceGetBytesPerRowOfPlane
// answers 0 for it on these ports, so the texture used to be refused (step 3) and its layer left undrawn (Data A Live bb43, same SoC, the
// App Library there). Its allocation is two linear planes, rows aligned to 64 bytes, one after the other: {offset0, row0, offset1, row1},
// or false when the surface reports its rows itself or the computed planes do not fit the allocation.
static bool b3a8Planes(IOSurfaceRef surface,size_t allocation,size_t planes[4]) {
 if(!surface || IOSurfaceGetPixelFormat(surface)!=0x62336138 || IOSurfaceGetPlaneCount(surface)!=2)return false;
 if(IOSurfaceGetBytesPerRowOfPlane(surface,0) && IOSurfaceGetBytesPerRowOfPlane(surface,1))return false;
 const size_t w=IOSurfaceGetWidth(surface),h=IOSurfaceGetHeight(surface);
 const size_t row0=(w*4+63)&~(size_t)63,row1=(w+63)&~(size_t)63;
 if(!w || !h || row0*h+row1*h>allocation)return false;
 planes[0]=0;planes[1]=row0;planes[2]=row0*h;planes[3]=row1;
 static std::atomic<int> told{0};
 if(told.fetch_add(1)<8)GLOG(@"native-metal: b3a8 %lux%lu planes computed (row %lu at 0, row %lu at %lu; %lu of %lu bytes)",(unsigned long)w,
  (unsigned long)h,(unsigned long)row0,(unsigned long)row1,(unsigned long)(row0*h),(unsigned long)(row0*h+row1*h),(unsigned long)allocation);
 gSurfaceB3a8++;
 return true;
}
static uint32_t surfaceYCbCrMatrix(IOSurfaceRef surface) {
 CFTypeRef value=IOSurfaceCopyValue(surface,CFSTR("IOSurfaceYCbCrMatrix"));
 if(!value)return 0;
 uint32_t matrix=0;
 if(CFGetTypeID(value)==CFStringGetTypeID()) {
  if(CFEqual(value,CFSTR("ITU_R_709_2")))matrix=1;
  else if(CFEqual(value,CFSTR("ITU_R_2020")))matrix=2;
 }
 CFRelease(value);
 return matrix;
}
static uint32_t surfaceSeed(const void *context) {
 return context ? IOSurfaceGetSeed((IOSurfaceRef)context) : 0;
}
// A texture over a two-plane surface: the bridge converts two-plane YCbCr planes on GPU from the surface's own layout.
static NBTexture *textureOnSurface(NBBuffer *buffer,MTLTextureDescriptor *d,IOSurfaceRef surface,NSUInteger plane,NSUInteger offset,NSUInteger row) {
 NmbTextureDescriptor descriptor;if(!buffer || !textureDescriptor(d,&descriptor))return nil;
 const uint64_t base=(uintptr_t)IOSurfaceGetBaseAddress(surface),chroma=(uintptr_t)IOSurfaceGetBaseAddressOfPlane(surface,1);
 uint64_t chromaOffset=chroma>=base?chroma-base:0,chromaRow=IOSurfaceGetBytesPerRowOfPlane(surface,1);
 size_t computed[4];   // myron: a 'b3a8' surface without plane rows
 if(!chromaRow && b3a8Planes(surface,IOSurfaceGetAllocSize(surface),computed)){chromaOffset=computed[2];chromaRow=computed[3];}
 // Pass buffer.importedSurface (retained by the buffer's release callback), never the caller's temporary surface handle.
 const void *seedContext=(const void *)buffer.importedSurface;
 NmbTexture *handle=nmb_texture_new_on_surface(gDevice,buffer.handle,&descriptor,offset,row,IOSurfaceGetPixelFormat(surface),plane,
  IOSurfaceGetWidth(surface),IOSurfaceGetHeight(surface),chromaOffset,chromaRow,surfaceYCbCrMatrix(surface),
  seedContext ? surfaceSeed : nullptr, seedContext);
 if(!handle){NBLOG(@"native-metal: texture over surface refused: %@",lastError());return nil;}
 NBTexture *texture=[NBTexture new];texture.handle=handle;nmb_texture_describe(handle,&descriptor);texture.descriptor=descriptor;
 texture.buffer=buffer;texture.offset=offset;texture.rowBytes=row;return texture;
}
// Textures over host pages whose rows or offset are not whole 64-byte steps, which no linear image of this GPU lays out (fd6_layout: a
// linear pitch of 64 bytes): the runtime keeps them as shadows and copies their bytes in. Count, bytes, and the largest one's size and
// caller, for the telemetry's TB row.
static std::mutex gUnalignedLock;
static uint64_t gUnalignedCount,gUnalignedBytes,gUnalignedLargest,gUnalignedCaller;
static uint32_t gUnalignedSize[3];
static char gUnalignedImage[24];
static void noteUnalignedTexture(MTLTextureDescriptor *d,NSUInteger offset,NSUInteger row,const void *caller) {
 if(!(row%64) && !(offset%64))return;
 const uint64_t bytes=(uint64_t)row*d.height*(d.depth?d.depth:1);
 std::lock_guard<std::mutex> lock(gUnalignedLock);
 gUnalignedCount++;gUnalignedBytes+=bytes;
 if(bytes<=gUnalignedLargest)return;
 gUnalignedLargest=bytes;gUnalignedSize[0]=(uint32_t)d.width;gUnalignedSize[1]=(uint32_t)d.height;gUnalignedSize[2]=(uint32_t)row;
 Dl_info info={};
 if(dladdr(caller,&info) && info.dli_fbase) {
  gUnalignedCaller=(uint64_t)caller-(uint64_t)info.dli_fbase;
  const char *name=info.dli_fname?strrchr(info.dli_fname,'/'):nullptr;
  strlcpy(gUnalignedImage,name?name+1:(info.dli_fname?info.dli_fname:"?"),sizeof gUnalignedImage);
 } else {gUnalignedCaller=(uint64_t)caller;gUnalignedImage[0]=0;}
}
@implementation NBBuffer (Textures)
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)d offset:(NSUInteger)offset bytesPerRow:(NSUInteger)row {
 if(self.wrapped)noteUnalignedTexture(d,offset,row,__builtin_return_address(0));
 NBTexture *texture=textureOnBuffer(self,d,offset,row,false);
 if(gLogTextures && self.wrapped)logTexture("no-copy",d,nullptr,0,self.wrapped,offset,row,texture!=nil);
 return (id<MTLTexture>)texture;
}
- (id<MTLTexture>)newLinearTextureWithDescriptor:(MTLTextureDescriptor *)d offset:(NSUInteger)offset bytesPerRow:(NSUInteger)row bytesPerImage:(NSUInteger)image {
 NmbTextureDescriptor descriptor;if(!textureDescriptor(d,&descriptor))return nil;
 NmbTexture *handle=nmb_texture_new_linear(self.handle,&descriptor,offset,row,image);
 if(!handle){NBLOG(@"native-metal: linear texture refused: %@",lastError());return nil;}
 NBTexture *texture=[NBTexture new];texture.handle=handle;nmb_texture_describe(handle,&descriptor);texture.descriptor=descriptor;
 texture.buffer=self;texture.offset=offset;texture.rowBytes=row;return (id<MTLTexture>)texture;
}
@end

// ---- libraries, functions, states ----
@interface NBLibrary : NBObject
@property(nonatomic) NmbLibrary *handle;
@property(nonatomic,strong) id storage;          // what keeps the metallib's bytes mapped: its functions' bitcode, for stitching
@property(nonatomic) const uint8_t *bytes;
@property(nonatomic) size_t length;
- (id<MTLFunction>)nb_newFunctionWithName:(NSString *)name constantValues:(MTLFunctionConstantValues *)values zeroRest:(BOOL)zeroRest
                                    error:(NSError **)error;
@end
@interface NBFunction : NBObject
@property(nonatomic) NmbFunction *handle;
@property(nonatomic,copy) NSString *sourceName;
@property(nonatomic,copy) NSString *name;
@property(nonatomic) MTLFunctionType functionType;
@property(nonatomic) std::string constantsText;   // name:type:hex of each constant value it was specialized with (the journal's)
@property(nonatomic,strong) NBLibrary *library;      // where it came from (stitching reads its bitcode), and the values it was
@property(nonatomic,strong) NSData *bitCodeHashData;
@property(nonatomic,strong) MTLFunctionConstantValues *constantValues;   // specialized with (nil: none), for the zero-rest rebuild of a refused pipeline
@end
@interface NBFunctionConstant : NSObject
@property(nonatomic,copy) NSString *name;
@property(nonatomic) MTLDataType type;
@property(nonatomic) NSUInteger index;
@property(nonatomic,getter=isRequired) BOOL required;
@end
@implementation NBFunctionConstant
@end
@interface NBFunctionAttribute : NSObject
@property(nonatomic,copy) NSString *name;
@property(nonatomic) NSUInteger attributeIndex;
@property(nonatomic) MTLDataType attributeType;
@property(nonatomic,getter=isActive) BOOL active;
@property(nonatomic,getter=isPatchData) BOOL patchData;
@property(nonatomic,getter=isPatchControlPointData) BOOL patchControlPointData;
@end
@implementation NBFunctionAttribute
@end
static void libraryAirBytes(NBLibrary *library,const void *bytes,size_t length) {
 const uint8_t *file=(const uint8_t *)bytes;
 library.bytes=file;library.length=length;
 if(length<8 || memcmp(file,"\xca\xfe\xba\xbe",4))return;
 auto word=[&](size_t at) {return ((uint32_t)file[at]<<24)|((uint32_t)file[at+1]<<16)|((uint32_t)file[at+2]<<8)|file[at+3];};
 const uint32_t count=word(4);
 if(count>(length-8)/20)return;
 for(uint32_t i=0;i<count;i++) {
  const size_t at=8+20*(size_t)i;if(at>length || length-at<20)return;
  if(word(at)!=0x01000017)continue;
  const size_t offset=word(at+8),size=word(at+12);
  if(offset>length || size>length-offset)return;
  library.bytes=file+offset;library.length=size;return;
 }
}
@implementation NBFunction
- (NSArray *)stageInputAttributes {
 if(!_handle)return nil;
 int32_t count=nmb_function_attribute_count(_handle);if(count<=0)return nil;
 NSMutableArray *attributes=[NSMutableArray arrayWithCapacity:count];
 for(int32_t i=0;i<count;i++) {
  char name[1024];uint64_t facts[5]={};
  size_t length=nmb_function_attribute_at(_handle,(uint32_t)i,name,sizeof name,facts);
  if(!length || length>sizeof name)return nil;
  NBFunctionAttribute *a=[NBFunctionAttribute new];a.name=@(name);a.attributeIndex=facts[0];a.attributeType=(MTLDataType)facts[1];
  a.active=facts[2];a.patchData=facts[3];a.patchControlPointData=facts[4];[attributes addObject:a];
 }
 return attributes;
}
- (NSArray *)vertexAttributes {return self.functionType==MTLFunctionTypeVertex?[self stageInputAttributes]:nil;}
- (NSDictionary<NSString *,MTLFunctionConstant *> *)functionConstantsDictionary {
 NSMutableDictionary *result=[NSMutableDictionary dictionary];
 if(!_handle)return result;
 for(uint32_t i=0,n=nmb_function_constant_count(_handle);i<n;i++) {
  const size_t size=nmb_function_constant_name_size(_handle,i);if(!size)return nil;
  std::vector<char> name(size);uint64_t index=0,type=0;bool required=false;
  if(!nmb_function_constant_at(_handle,i,name.data(),name.size(),&index,&type,&required))return nil;
  NBFunctionConstant *c=[NBFunctionConstant new];c.name=@(name.data());c.index=index;c.type=(MTLDataType)type;c.required=required;
  result[c.name]=c;
 }
 return result;
}
- (void)dealloc {DetailSpan timing(8,(uintptr_t)_handle);if(_handle)nmb_function_release(_handle);}
// _MTLFunction's bitCodeHash (32 bytes), read by the stitched-library path (createStitchingScriptHash): a digest naming this function
// object, its name and a serial no other function in the process has.
- (const void *)bitCodeHash {
 @synchronized(self) {
  if(!_bitCodeHashData) {
   static std::atomic<uint64_t> serial;
   NSData *text=[[NSString stringWithFormat:@"%@#%llu",_name,(unsigned long long)++serial] dataUsingEncoding:NSUTF8StringEncoding];
   NSMutableData *digest=[NSMutableData dataWithLength:CC_SHA256_DIGEST_LENGTH];
   CC_SHA256(text.bytes,(CC_LONG)text.length,(unsigned char *)digest.mutableBytes);
   _bitCodeHashData=digest;
  }
  return _bitCodeHashData.bytes;
 }
}
- (MTLFunctionOptions)options {return MTLFunctionOptionNone;}
- (MTLPatchType)patchType {return _handle?(MTLPatchType)nmb_function_patch_type(_handle):MTLPatchTypeNone;}
- (NSInteger)patchControlPointCount {return _handle?(NSInteger)nmb_function_patch_control_point_count(_handle):0;}
@end
// The target's own accessors of MTLFunctionConstantValues (as the offline frontend reads them); their ABI is checked before any call.
@interface MTLFunctionConstantValues (NBOriginalConstantAccess)
- (NSArray *)newIndexedConstantArray;
- (NSArray *)newNamedConstantArray;
@end
@protocol NBOriginalConstantValue
- (NSUInteger)dataType;
- (void *)data;
- (NSUInteger)index;
- (NSString *)name;
@end
static bool methodABI(id object,SEL selector,const char *encoding) {
 Method method=class_getInstanceMethod(object_getClass(object),selector);
 return method && !strcmp(method_getTypeEncoding(method),encoding);
}
// Packed bytes of scalar and vector function constants.
static uint64_t constantBytes(uint64_t type) {
 switch(type) {
  case 3:case 29:case 33:return 4;
  case 4:case 30:case 34:return 8;
  case 5:case 31:case 35:return 12;
  case 6:case 32:case 36:return 16;
  case 16:case 37:case 41:case 121:return 2;
  case 17:case 38:case 42:case 122:return 4;
  case 18:case 39:case 43:case 123:return 6;
  case 19:case 40:case 44:case 124:return 8;
  case 45:case 49:case 53:return 1;
  case 46:case 50:case 54:return 2;
  case 47:case 51:case 55:return 3;
  case 48:case 52:case 56:return 4;
  case 81:case 85:return 8;
  case 82:case 86:return 16;
  case 83:case 87:return 24;
  case 84:case 88:return 32;
  default:return 0;
 }
}
static std::string quartzCoreCallers();
// A Core Image kernel library (metallib file_type 1: ci_stdlib, ci_filters, ci_raw, ci_stdlib_h) lists its kernels as TYPE 5 entries over
// one shared module. Metal names none of them (functionNames is empty) yet answers newFunctionWithName: and
// newFunctionWithName:constantValues:error: with a function of functionType 4 (Apple's Metal on macOS 26.5.1 with its own ci_stdlib.metallib:
// _add, _srcOver). Core Image's DAG path takes its precompiled kernels so (CI::MetalDAGHelper::get_precompiled_kernel) and stitches them;
// without them create_metal_dag ended in a null program and iconservicesagent crashed in create_program_and_arguments. Such a function has
// no runtime handle: it is stitched from its bitcode (functionBitcode) and refused as a pipeline's own function.
static NBFunction *ciKernelFunction(NBLibrary *library,NSString *name);
static bool forEachLibraryEntry(NBLibrary *library,const std::function<bool(const std::string &,int)> &visit);
static NSError *functionLookupError(NBLibrary *library, NSString *name, NSString *detail) {
 const char *wanted = name.UTF8String;
 bool found = false;
 // Core Image can search several libraries for the same kernel. Keep a missing
 // function distinguishable from a failure to specialize a function that exists.
 if(wanted && forEachLibraryEntry(library,[&](const std::string &entry,int) {
  found = entry == wanted;
  return !found;
 }) && !found) {
  return [NSError errorWithDomain:MTLLibraryErrorDomain code:MTLLibraryErrorFunctionNotFound
                         userInfo:@{NSLocalizedDescriptionKey:detail}];
 }
 return nbError(detail);
}
@implementation NBLibrary
- (void)dealloc {DetailSpan timing(9,(uintptr_t)_handle);nmb_library_release(_handle);}
- (id<MTLFunction>)newFunctionWithName:(NSString *)name constantValues:(MTLFunctionConstantValues *)values error:(NSError **)error {
 return [self nb_newFunctionWithName:name constantValues:values zeroRest:NO error:error];
}
// zeroRest: every constant the function declares that values leaves out is zero (nmb_function_new_specialized_zero_rest); only for the
// retry of a pipeline the runtime refused because such a constant had no value.
- (id<MTLFunction>)nb_newFunctionWithName:(NSString *)name constantValues:(MTLFunctionConstantValues *)values zeroRest:(BOOL)zeroRest
                                    error:(NSError **)error {
 if(NBFunction *kernel=ciKernelFunction(self,name)){if(error)*error=nil;return (id<MTLFunction>)kernel;}
 if(!values)values=[MTLFunctionConstantValues new];
 if(!name || !values || !methodABI(values,@selector(newIndexedConstantArray),"@16@0:8") || !methodABI(values,@selector(newNamedConstantArray),"@16@0:8")) {
  if(error)*error=nbError(@"unqualified function constant values");return nil;
 }
 MTLFunctionConstantValues *snapshot=[values copy];
 NSArray *indexed=[snapshot newIndexedConstantArray],*named=[snapshot newNamedConstantArray];
 std::vector<NmbConstant> constants;
 for(unsigned group=0;group<2;group++)for(id value in (group?named:indexed)) {
  if(!methodABI(value,@selector(dataType),"Q16@0:8") || !methodABI(value,@selector(data),"^v16@0:8") ||
     !methodABI(value,group?@selector(name):@selector(index),group?"@16@0:8":"Q16@0:8")) {
   if(error)*error=nbError(@"unqualified constant value ABI");return nil;
  }
  id<NBOriginalConstantValue> v=value;
  const uint64_t bytes=constantBytes(v.dataType);
  if(!bytes || !v.data){if(error)*error=nbError([NSString stringWithFormat:@"constant type %lu is not qualified",(unsigned long)v.dataType]);return nil;}
  constants.push_back({v.dataType,group?0:v.index,group?v.name.UTF8String:nullptr,v.data,bytes});
 }
 std::string text;
 for(const NmbConstant &c:constants) {
  char head[32];if(!c.name)snprintf(head,sizeof head,"#%llu",(unsigned long long)c.index);
  text+=text.empty()?"":" ";text+=c.name?c.name:head;snprintf(head,sizeof head,":%llu:",(unsigned long long)c.type);text+=head;
  for(uint64_t i=0;i<c.length;i++){snprintf(head,sizeof head,"%02x",((const uint8_t *)c.bytes)[i]);text+=head;}
 }
 const uint64_t functionBegan=nowUs();
 NmbFunction *handle=(zeroRest?nmb_function_new_specialized_zero_rest:nmb_function_new_specialized)(_handle,name.UTF8String,constants.data(),
     (uint32_t)constants.size());gTimeFunction.add(functionBegan);
 // One S line per specialization (int-155: every QuartzCore pipeline was made on its draw, and a refused generic function would leave its
 // generic pipeline unmade without a word): the function, its constants, the time, the refusal and QuartzCore's callers.
 if(!gJournalPath.empty()) {
  char head[96];snprintf(head,sizeof head,"S t=%llu us=%llu ok=%d name=",(unsigned long long)((functionBegan-gJournalBegan)/1000),
      (unsigned long long)(nowUs()-functionBegan),handle?1:0);
  journal(head+std::string(name.UTF8String?:"?")+" k="+text+(handle?std::string():" err="+std::string(lastError().UTF8String?:"?"))+" | "+quartzCoreCallers());
 }
 if(!handle){
  NSString *detail=[NSString stringWithFormat:@"specialized function: %@",lastError()];
  NSError *lookupErr=functionLookupError(self,name,detail);
  if(!(lookupErr.domain==MTLLibraryErrorDomain && lookupErr.code==MTLLibraryErrorFunctionNotFound)) {
   noteProblem([NSString stringWithFormat:@"specialized function %@: %@",name,lastError()]);
  }
  if(error)*error=lookupErr;
  return nil;
 }
 NBFunction *function=[NBFunction new];function.handle=handle;function.name=name;function.sourceName=name;function.functionType=(MTLFunctionType)nmb_function_type(handle);
 function.constantsText=text;function.library=self;function.constantValues=snapshot;if(error)*error=nil;return (id<MTLFunction>)function;
}
- (void)newFunctionWithName:(NSString *)name constantValues:(MTLFunctionConstantValues *)values completionHandler:(void (^)(id<MTLFunction>,NSError *))handler {
 NSError *error=nil;id<MTLFunction> function=[self newFunctionWithName:name constantValues:values error:&error];
 handler(function,error);
}
- (MTLLibraryType)type {return MTLLibraryTypeExecutable;}
// A specialized name is the exported link symbol; sourceName keeps library lookup exact.
- (id<MTLFunction>)newFunctionWithDescriptor:(MTLFunctionDescriptor *)d error:(NSError **)error {
 if(!d.name){if(error)*error=nbError(@"a function name is required");return nil;}
 NBFunction *function=(NBFunction *)(d.constantValues?[self newFunctionWithName:d.name constantValues:d.constantValues error:error]:[self newFunctionWithName:d.name]);
 if(!function){
  if(error && !d.constantValues)*error=functionLookupError(self,d.name,[NSString stringWithFormat:@"function %@: %@",d.name,lastError()]);
  return nil;
 }
 if(d.specializedName) {
  if(function.handle && !nmb_function_set_specialized_name(function.handle,d.specializedName.UTF8String)) {
   if(error)*error=nbError(lastError());return nil;
  }
  function.name=d.specializedName;
 }
 if(error)*error=nil;return (id<MTLFunction>)function;
}
- (void)newFunctionWithDescriptor:(MTLFunctionDescriptor *)d completionHandler:(void (^)(id<MTLFunction>,NSError *))handler {
 NSError *error=nil;id<MTLFunction> function=[self newFunctionWithDescriptor:d error:&error];
 if(handler)handler(function,error);
}
- (NSArray<NSString *> *)functionNames {
 NSMutableArray *names=[NSMutableArray array];
 for(uint32_t i=0,n=nmb_library_function_count(_handle);i<n;i++) {
  char name[256];nmb_library_function_name(_handle,i,name,sizeof name);[names addObject:[NSString stringWithUTF8String:name]];
 }
 return names;
}
- (NSArray<NSString *> *)nb_primeFunctionNames {
 NSMutableArray<NSString *> *names=[NSMutableArray array];
 if(!forEachLibraryEntry(self,[&](const std::string &entry,int type) {
  if((type==0 || type==2) && !entry.empty())[names addObject:@(entry.c_str())];
  return true;
 }))return self.functionNames;
 return names;
}
// _MTLLibrary's externFunctionNames: the entries of external linkage (TYPE 5), an empty array for a library without any. iPadOS 27's Core
// Image collects the precompiled kernels' names so (DAGPrecompiledKernels: [CIKernelLibrary externFunctionNames] of ci_stdlib and
// ci_filters) and links a kernel into its DAG only when its name is there or in a stitchable library; without the answer (nil, an unknown
// selector) create_metal_dag gave a null program and iconservicesagent crashed in create_program_and_arguments. Apple's Metal on macOS
// 26.5.1 answers 228 names for its ci_stdlib and 612 for ci_filters, none for a stitchable library.
- (NSArray<NSString *> *)externFunctionNames {
 NSMutableArray<NSString *> *names=[NSMutableArray array];
 forEachLibraryEntry(self,[&](const std::string &entry,int type) {
  if(type==5 && !entry.empty())if(NSString *name=@(entry.c_str()))[names addObject:name];
  return true;
 });
 return names;
}
- (id<MTLFunction>)newFunctionWithName:(NSString *)name {
 const uint64_t functionBegan=nowUs();
 if(NBFunction *kernel=ciKernelFunction(self,name)){gTimeFunction.add(functionBegan);return (id<MTLFunction>)kernel;}
 NmbFunction *handle=name?nmb_function_new(_handle,name.UTF8String):nullptr;gTimeFunction.add(functionBegan);
 if(!handle) {
  static std::atomic<int> told{0};
  if(told.fetch_add(1)<64)NBLOG(@"native-metal: function %@ refused: %@",name,lastError());
  return nil;
 }
 NBFunction *function=[NBFunction new];function.handle=handle;function.name=name;function.sourceName=name;function.functionType=(MTLFunctionType)nmb_function_type(handle);
 function.library=self;return (id<MTLFunction>)function;
}
// Shader priming (PrimeShaders.h): the function with each of its function constants set to zero, or nil.
- (id<MTLFunction>)nb_newFunctionForPriming:(NSString *)name requiredOnly:(BOOL)requiredOnly oneIndex:(uint32_t)index {
 if(!name)return nil;
 NmbFunction *handle=requiredOnly?nmb_function_new_required_constants(_handle,name.UTF8String,index):
                                  nmb_function_new_zero_constants(_handle,name.UTF8String);
 if(!handle)return nil;
 NBFunction *function=[NBFunction new];function.handle=handle;function.name=name;function.sourceName=name;function.functionType=(MTLFunctionType)nmb_function_type(handle);
 function.library=self;
 return (id<MTLFunction>)function;
}
- (id<MTLFunction>)nb_newFunctionWithZeroConstants:(NSString *)name {
 return [self nb_newFunctionForPriming:name requiredOnly:NO oneIndex:UINT32_MAX];
}
@end
// A function's wrapped bitcode in its library's metallib: the function list's entry NAMEd as the function, MDSZ bytes at OFFT's bitcode
// offset into the bitcode section (header: function list at 24, bitcode section offset and size at 72 and 80; tags a fourcc, a u16
// length and the bytes, up to ENDT).
static NSData *functionBitcode(NBFunction *function) {
 NBLibrary *library=function.library;const uint8_t *file=library.bytes;const size_t length=library.length;
 const char *wanted=(function.sourceName?:function.name).UTF8String;
 if(!file || !wanted || length<88 || memcmp(file,"MTLB",4))return nil;
 uint64_t listAt,bitcodeAt,bitcodeSize;memcpy(&listAt,file+24,8);memcpy(&bitcodeAt,file+72,8);memcpy(&bitcodeSize,file+80,8);
 if(listAt>length-4 || bitcodeAt>length || bitcodeSize>length-bitcodeAt)return nil;
 uint32_t count;memcpy(&count,file+listAt,4);
 size_t at=listAt+4;
 for(uint32_t i=0;i<count;i++) {
  uint32_t size;if(at>length-4)return nil;memcpy(&size,file+at,4);
  if(size<8 || size>length-at)return nil;
  const size_t end=at+size;
  std::string name;uint64_t bytes=0,offset=0;bool sized=false,placed=false;
  for(size_t t=at+4;t+4<=end && memcmp(file+t,"ENDT",4);) {
   if(t+6>end)return nil;
   uint16_t n;memcpy(&n,file+t+4,2);const uint8_t *v=file+t+6;
   if(n>end-(t+6))return nil;
   if(!memcmp(file+t,"NAME",4))name.assign((const char *)v,strnlen((const char *)v,n));
   else if(!memcmp(file+t,"MDSZ",4) && n>=8){memcpy(&bytes,v,8);sized=true;}
   else if(!memcmp(file+t,"OFFT",4) && n>=24){memcpy(&offset,v+16,8);placed=true;}
   t+=6+n;
  }
  if(name==wanted) {
   if(!sized || !placed || offset>bitcodeSize || bytes>bitcodeSize-offset)return nil;
   return [NSData dataWithBytes:file+bitcodeAt+offset length:(NSUInteger)bytes];
  }
  at=end;
 }
 return nil;
}
// Each entry of a metallib's function list, in file order, as its name and TYPE (-1: none); false for a list that is not well formed.
static bool forEachLibraryEntry(NBLibrary *library,const std::function<bool(const std::string &,int)> &visit) {
 const uint8_t *file=library.bytes;const size_t length=library.length;
 if(!file || length<88 || memcmp(file,"MTLB",4))return false;
 uint64_t listAt;memcpy(&listAt,file+24,8);
 if(listAt>length-4)return false;
 uint32_t count;memcpy(&count,file+listAt,4);
 size_t at=listAt+4;
 for(uint32_t i=0;i<count;i++) {
  uint32_t size;if(at>length-4)return false;memcpy(&size,file+at,4);
  if(size<8 || size>length-at)return false;
  const size_t end=at+size;
  std::string entry;int type=-1;
  for(size_t t=at+4;t+4<=end && memcmp(file+t,"ENDT",4);) {
   if(t+6>end)return false;
   uint16_t n;memcpy(&n,file+t+4,2);const uint8_t *v=file+t+6;
   if(n>end-(t+6))return false;
   if(!memcmp(file+t,"NAME",4))entry.assign((const char *)v,strnlen((const char *)v,n));
   else if(!memcmp(file+t,"TYPE",4) && n>=1)type=v[0];
   t+=6+n;
  }
  if(!visit(entry,type))return true;
  at=end;
 }
 return true;
}
static NBFunction *ciKernelFunction(NBLibrary *library,NSString *name) {
 const uint8_t *file=library.bytes;const char *wanted=name.UTF8String;
 if(!file || !wanted || library.length<88 || file[10]!=1)return nil;
 NBFunction *found=nil;
 forEachLibraryEntry(library,[&](const std::string &entry,int type) {
  if(entry!=wanted)return true;
  if(type==5) {
   found=[NBFunction new];found.name=name;found.sourceName=name;found.functionType=(MTLFunctionType)4;found.library=library;
  }
  return false;
 });
 return found;
}
@interface NBComputePipeline : NBObject
@property(nonatomic) NmbComputePipeline *handle;
@end
@implementation NBComputePipeline
- (BOOL)keepForCommand:(NmbCommandBuffer *)command {return nmb_command_buffer_keep(command,_handle,3);}
- (void)dealloc {DetailSpan timing(10,(uintptr_t)_handle);nmb_compute_pipeline_release(_handle);}
- (NSUInteger)maxTotalThreadsPerThreadgroup {return nmb_compute_pipeline_max_threads(_handle);}
- (NSUInteger)threadExecutionWidth {return nmb_compute_pipeline_execution_width(_handle);}
@end
@interface NBRenderPipeline : NBObject
@property(nonatomic) NmbRenderPipeline *handle;
@property(nonatomic,copy) NSString *dumpInfo;   // NATIVE_METAL_DUMP_CB: its functions, formats and vertex layout
@property(nonatomic) uint32_t stateFormat;   // its colour 0 pixel format (the DF rows)
@end
@implementation NBRenderPipeline
- (BOOL)keepForCommand:(NmbCommandBuffer *)command {return nmb_command_buffer_keep(command,_handle,4);}
- (void)dealloc {DetailSpan timing(11,(uintptr_t)_handle);nmb_render_pipeline_release(_handle);}
// The threadgroup size a tile dispatch of this pipeline could use: the device's limit (no tile shaders are offered).
- (NSUInteger)maxTotalThreadsPerThreadgroup {
 uint64_t s[3]={};if(!nmb_device_max_threads_per_threadgroup(gDevice,s))return 0;
 return s[0];
}
@end
@interface NBSampler : NBObject
@property(nonatomic) NmbSampler *handle;
@property(nonatomic) NmbSamplerDescriptor descriptor;   // what made it, for a binding that replaces its LOD clamps
@end
@implementation NBSampler {
 NSMutableDictionary<NSString *,NBSampler *> *_clamped;
}
- (BOOL)keepForCommand:(NmbCommandBuffer *)command {return nmb_command_buffer_keep(command,_handle,2);}
- (void)dealloc {DetailSpan timing(12,(uintptr_t)_handle);nmb_sampler_release(_handle);}
- (NSUInteger)pixelFormat {return MTLPixelFormatInvalid;}   // SPI: a sampler built from a plain descriptor names no format
// This sampler with its LOD clamps replaced (a binding's lodMinClamp:lodMaxClamp:, which GFXBench's Car Chase uses): made once per pair
// and kept, at most 64 pairs (a caller that varies them every draw starts over rather than growing without bound).
- (NBSampler *)withLodMin:(float)lodMin max:(float)lodMax {
 if(lodMin==_descriptor.lod_min && lodMax==_descriptor.lod_max)return self;
 NSString *key=[NSString stringWithFormat:@"%a %a",lodMin,lodMax];
 @synchronized(self) {
  if(!_clamped || _clamped.count>=64)_clamped=[NSMutableDictionary dictionary];
  if(NBSampler *found=_clamped[key])return found;
  NmbSamplerDescriptor d=_descriptor;d.lod_min=lodMin;d.lod_max=lodMax;
  NmbSampler *handle=nmb_sampler_new(gDevice,&d);
  if(!handle){NBLOG(@"native-metal: sampler with LOD clamps refused: %@",lastError());return nil;}
  NBSampler *sampler=[NBSampler new];sampler.handle=handle;sampler.descriptor=d;_clamped[key]=sampler;
  return sampler;
 }
}
@end
@interface NBDepthStencil : NBObject
@property(nonatomic) NmbDepthStencil *handle;
@property(nonatomic,copy) NSString *dumpInfo;   // NATIVE_METAL_DUMP_CB: its depth test and write
@end
@implementation NBDepthStencil
- (void)dealloc {DetailSpan timing(13,(uintptr_t)_handle);nmb_depth_stencil_release(_handle);}
@end

// ---- events and fences ----
@interface NBEvent : NBObject
@property(nonatomic) NmbEvent *handle;
@end
@implementation NBEvent
- (void)dealloc {DetailSpan timing(14,(uintptr_t)_handle);nmb_event_release(_handle);}
@end
@interface MTLSharedEventHandle (NBOriginalSharedHandle)
- (instancetype)initWithSharedEvent:(id)event;
- (mach_port_t)eventPort;
- (uint64_t)labelTraceID;
@end
@class NBSharedEvent;
@interface NBWeakSharedEvent : NSObject
@property(nonatomic,weak) NBSharedEvent *target;
@end
@implementation NBWeakSharedEvent
@end
static std::mutex gSharedEventPortLock;
static std::unordered_map<mach_port_t,NBWeakSharedEvent *> gSharedEventPorts;
static std::atomic<uint64_t> gNextSharedEventTraceID{1};
@interface NBSharedEvent : NBEvent {
 mach_port_t _exportPort;
 uint64_t _traceID;
}
@end
static void notified(void *context,uint64_t value);
@implementation NBSharedEvent
- (void)dealloc {
 mach_port_t port=MACH_PORT_NULL;
 {
  std::lock_guard<std::mutex> hold(gSharedEventPortLock);
  if(_exportPort) {
   port=_exportPort;_exportPort=MACH_PORT_NULL;
   gSharedEventPorts.erase(port);
  }
 }
 if(port!=MACH_PORT_NULL) {
  mach_port_deallocate(mach_task_self(),port);
  mach_port_mod_refs(mach_task_self(),port,MACH_PORT_RIGHT_RECEIVE,-1);
 }
}
- (uint64_t)signaledValue {return nmb_shared_event_value(self.handle);}
- (void)setSignaledValue:(uint64_t)value {nmb_shared_event_set_value(self.handle,value);}
- (BOOL)waitUntilSignaledValue:(uint64_t)value timeoutMS:(uint64_t)milliseconds {BOOL result=nmb_shared_event_wait(self.handle,value,milliseconds);return result;}
// The block runs on the listener's dispatch queue (Metal's contract); the bridge's listener thread only forwards it there.
- (void)notifyListener:(MTLSharedEventListener *)listener atValue:(uint64_t)value block:(MTLSharedEventNotificationBlock)block {
 if(!block)return;
 dispatch_queue_t queue=listener.dispatchQueue?:dispatch_get_global_queue(QOS_CLASS_DEFAULT,0);
 NSArray *job=@[self,queue,[block copy]];
 if(!nmb_shared_event_notify(self.handle,value,notified,(__bridge_retained void *)job)) {
  (void)(__bridge_transfer NSArray *)(__bridge void *)job;
  NBLOG(@"native-metal: notifyListener refused: %@",lastError());
 }
}
- (mach_port_t)eventPort {
 std::lock_guard<std::mutex> hold(gSharedEventPortLock);
 if(_exportPort)return _exportPort;
 mach_port_t port=MACH_PORT_NULL;
 if(mach_port_allocate(mach_task_self(),MACH_PORT_RIGHT_RECEIVE,&port)!=KERN_SUCCESS)return MACH_PORT_NULL;
 if(mach_port_insert_right(mach_task_self(),port,port,MACH_MSG_TYPE_MAKE_SEND)!=KERN_SUCCESS) {
  mach_port_mod_refs(mach_task_self(),port,MACH_PORT_RIGHT_RECEIVE,-1);
  return MACH_PORT_NULL;
 }
 _exportPort=port;
 _traceID=gNextSharedEventTraceID.fetch_add(1,std::memory_order_relaxed);
 NBWeakSharedEvent *ref=[NBWeakSharedEvent new];ref.target=self;
 gSharedEventPorts[port]=ref;
 return _exportPort;
}
- (uint64_t)labelTraceID {(void)self.eventPort;return _traceID;}
// Tier 4A intra-process handle backed by a local Mach port registered in gSharedEventPorts.
// Same-process callers (e.g. ANGLE/Dawn/Skia sharing within one GPU process) import it via newSharedEventWithHandle:;
// cross-process ports miss gSharedEventPorts and log gMissing so we observe whether Tier 4B kernel tokens are needed.
static std::atomic<uint64_t> gSharedEventHandleCalls{0};
- (MTLSharedEventHandle *)newSharedEventHandle {
 const uint64_t hits=gSharedEventHandleCalls.fetch_add(1,std::memory_order_relaxed)+1;
 if(gPhase1 && hits==1) os_log(OS_LOG_DEFAULT,"NativeAdrenoMetal phase1 NBSharedEvent::newSharedEventHandle hit");
 Class cls=NSClassFromString(@"MTLSharedEventHandle");
 if(!cls || class_getInstanceSize(cls)!=16 || !self.eventPort) {
  if(gMissing)gMissing("NBSharedEvent","newSharedEventHandle (abi)");
  return nil;
 }
 return [[cls alloc] initWithSharedEvent:self];
}
@end
static void notified(void *context,uint64_t value) {
 NSArray *job=(__bridge_transfer NSArray *)context;
 id<MTLSharedEvent> event=job[0];MTLSharedEventNotificationBlock block=job[2];
 dispatch_async(job[1],^{block(event,value);});
}
@interface NBFence : NBObject
@property(nonatomic) NmbFence *handle;
@end
@implementation NBFence
- (void)dealloc {DetailSpan timing(15,(uintptr_t)_handle);nmb_fence_release(_handle);}
@end

// ---- command buffers and encoders ----
@interface NBQueue : NBObject {NBQueuePriorities::Request _priority;}
@property(nonatomic) NmbQueue *handle;
@property(atomic,strong) dispatch_queue_t completionQueue;   // SPI: where command buffers' handlers run (nil: the runtime's thread)
@end
// Diagnostic, render server only, while /private/var/ngpu/debug/source-race exists when it starts: each small source a command buffer
// samples (a texture over an IOSurface or over a no-copy buffer, at most 1 MiB of rows) is hashed at commit and again at completion.
// One that changed in between was rewritten by its client while the GPU could read it, which puts two frames' rows into one frame
// (garbled labels, the status bar clock). Logged "native-metal: source-race ...", the first 50 of each kind and every 500th.
static const bool gWatchSources=isRenderServer() && access("/private/var/ngpu/debug/source-race",F_OK)==0;
struct WatchedSource {const uint8_t *bytes;size_t length;uint64_t hash;bool surface;uint32_t width,height,row;};
static std::atomic<uint64_t> gSourcesWatched[2],gSourcesRaced[2];
static uint64_t hashSource(const uint8_t *bytes,size_t length) {
 uint64_t hash=1469598103934665603ull,word;size_t at=0;
 for(;at+8<=length;at+=8){memcpy(&word,bytes+at,8);hash=(hash^word)*1099511628211ull;}
 for(;at<length;at++)hash=(hash^bytes[at])*1099511628211ull;
 return hash;
}
// With the texture log on, the 30 commits after /private/var/ngpu/debug/dump-now is touched (its modification time changes;
// the render server may read it but not remove it) list every texture they use in surf/manifest.txt of this process's temporary
// directory, and write the bytes of each IOSurface of at most 1 MiB once, named by the surface's id, the texture's size and
// pixel format and the surface's own size, rows and format: what the client drew, next to how this process reads it.
static void dumpSurfacesOnce(NSSet *textures,NSSet *owners) {
 static std::atomic<int64_t> seen{0};
 static std::atomic<int> left{0};
 static std::mutex lock;
 static NSMutableSet *written;
 struct stat trigger;
 if(stat("/private/var/ngpu/debug/dump-now",&trigger)!=0)return;
 const int64_t stamp=(int64_t)trigger.st_mtimespec.tv_sec*1000000000+trigger.st_mtimespec.tv_nsec;
 if(seen.exchange(stamp)!=stamp)left=30;
 if(left<=0)return;
 left--;
 std::lock_guard<std::mutex> guard(lock);
 if(!written)written=[NSMutableSet new];
 NSString *directory=[NSTemporaryDirectory() stringByAppendingPathComponent:@"surf"];
 [[NSFileManager defaultManager] createDirectoryAtPath:directory withIntermediateDirectories:YES attributes:nil error:nil];
 FILE *manifest=fopen([directory stringByAppendingPathComponent:@"manifest.txt"].fileSystemRepresentation,"a");
 if(manifest)fprintf(manifest,"commit %d: %lu textures\n",30-left.load(),(unsigned long)owners.count);
 for(id object in owners) {
  if(![object isKindOfClass:[NBTexture class]])continue;
  NBTexture *texture=(NBTexture *)object;const NmbTextureDescriptor d=texture.descriptor;IOSurfaceRef surface=texture.surface;
  const uint32_t f=surface?IOSurfaceGetPixelFormat(surface):0;
  char name[200];
  if(surface)snprintf(name,sizeof name,"%u-%llux%llu-f%llu-%zux%zu-r%zu-%c%c%c%c-o%lu",IOSurfaceGetID(surface),(unsigned long long)d.width,
                      (unsigned long long)d.height,(unsigned long long)d.format,IOSurfaceGetWidth(surface),IOSurfaceGetHeight(surface),
                      IOSurfaceGetBytesPerRow(surface),(char)(f>>24),(char)(f>>16),(char)(f>>8),(char)f,(unsigned long)texture.offset);
  else snprintf(name,sizeof name,"texture %llux%llu-f%llu-levels%llu%s",(unsigned long long)d.width,(unsigned long long)d.height,
                (unsigned long long)d.format,(unsigned long long)d.levels,texture.buffer.wrapped?"-nocopy":texture.buffer?"-buffer":"");
  if(manifest)fprintf(manifest,"  %s%s rows %lu offset %lu\n",name,[textures containsObject:texture]?" sampled-or-target":"",
                      (unsigned long)texture.rowBytes,(unsigned long)texture.offset);
  if(!surface && texture.buffer.wrapped && texture.rowBytes) {
   // A texture over a client's memory (a no-copy buffer): its rows as this process reads them, once per place and shape.
   const size_t span=(size_t)texture.rowBytes*(size_t)d.height;
   const uint8_t *start=(const uint8_t *)texture.buffer.wrapped+texture.offset;
   NSString *tag=[NSString stringWithFormat:@"nc-%p-%llux%llu-f%llu-r%lu",start,(unsigned long long)d.width,(unsigned long long)d.height,
                  (unsigned long long)d.format,(unsigned long)texture.rowBytes];
   if(span && span<=(1u<<20) && ![written containsObject:tag]) {
    [written addObject:tag];
    FILE *out=fopen([directory stringByAppendingPathComponent:[tag stringByAppendingString:@".raw"]].fileSystemRepresentation,"wb");
    if(out){fwrite(start,1,span,out);fclose(out);}
   }
   continue;
  }
  const size_t alloc=surface?IOSurfaceGetAllocSize(surface):0;
  NSNumber *key=@(surface?IOSurfaceGetID(surface):0);
  if(!alloc || alloc>(1u<<20) || [written containsObject:key])continue;
  [written addObject:key];
  FILE *out=fopen([directory stringByAppendingPathComponent:[NSString stringWithFormat:@"%s.raw",name]].fileSystemRepresentation,"wb");
  if(!out)continue;
  fwrite(IOSurfaceGetBaseAddress(surface),1,alloc,out);fclose(out);
 }
 if(manifest)fclose(manifest);
}
@interface NBHeap : NBObject
@property(nonatomic) NmbHeap *handle;
@property(nonatomic) MTLResourceOptions options;
@property(nonatomic) MTLHeapType heapType;
@end

@interface NBCommandBuffer : NBObject {
@private
 // Consumers may hold @synchronized(commandBuffer) across a completion wait.
 // Scheduling, completion and surface retirement must not acquire that monitor.
 std::mutex _callbackLock;
 std::mutex _surfaceUseLock;
 std::atomic<bool> _schedulingDelivered;
@public
 EncodedWork encodedWork;   // the command buffer's single encoder thread, not global counter deltas
 uint64_t createdUs;
 uint64_t traceNumber;
 uint32_t createCpu,createTid,commitCpu,commitTid;
 BOOL earlyEligible;   // made by the render server's thread: its completed handlers may run at submission (see fireEarly)
 std::vector<WatchedSource> watched;
}
@property(nonatomic) NmbCommandBuffer *handle;
@property(nonatomic,strong) NBQueue *queue;
@property(atomic,copy) NSString *encodeFailure;
@property(atomic) BOOL committed,failedLocally;
@property(nonatomic) BOOL nativePresentation;
@property(atomic) BOOL submitted;   // the runtime has been given the commit (the encoding thread's half of it, -submit)
@property(nonatomic) uint64_t committedUs;
@property(nonatomic) uint32_t commitIndex;
@property(nonatomic,strong) NSMutableArray *scheduledHandlers,*completedHandlers;
@property(nonatomic,strong) NSMutableSet *surfaces;
// Runtime handles retain GPU storage, but only the Objective-C owner retains
// a no-copy deallocator, its memory owner and texture/heap ancestry.
@property(nonatomic,strong) NSMutableSet *resourceOwners;
// Adds a resource a command names to resourceOwners, and holds it against a discard until the command buffer completed or went
// (purgeHold:). Called on the thread that makes the call, before the command reaches the runtime.
- (void)own:(id)resource;
- (void)noteSurfaceWrite:(NBTexture *)texture;
// The sampled sources watched for a rewrite while the GPU could read them (gWatchSources), kept alive until completion.
@property(nonatomic,strong) NSMutableSet *sampled;
- (void)watchTexture:(NBTexture *)texture;
@property(nonatomic,strong) dispatch_group_t handlers;
@property(nonatomic,strong) dispatch_group_t schedulingHandlers;
@property(nonatomic) BOOL completionDelivered;
// NATIVE_METAL_DUMP_CB: the textures this command buffer wrote, met while it was encoded (dumpTargets), the render pass's attachments
// waiting for their encoder (dumpPending), how many passes and kernels it encoded so far, and whether it is the plugin's own readback.
@property(nonatomic,strong) NSMutableArray *dumpTargets,*dumpPending;
@property(nonatomic,strong) NSMutableArray *dumpPassReads;
@property(nonatomic) uint64_t dumpAppIndex;
@property(nonatomic) uint32_t dumpPasses,dumpKernels;
@property(nonatomic) BOOL dumpReadback,dumpCapture;
@property(nonatomic,strong) NBTexture *wallpaperOutput;
@property(nonatomic,strong) NSMutableArray<NSString *> *dumpLog;   // its passes and first draws, as encoded (NBEncoder dumpDraw:)
- (void)refuse:(NSString *)what;
@end
// Diagnostic isolation: a completed wallpaper output remains visible while later
// commands stay committed but unscheduled. PosterBoard is the manager, not a renderer.
static bool freezeWallpaperOn() {
 static const bool enabled=[] {
  const char *value=getenv("NATIVE_METAL_FREEZE_WALLPAPER"),*name=getprogname();
  return value && !strcmp(value,"1") && name && strstr(name,"Poster") && strcmp(name,"PosterBoard");
 }();
 return enabled;
}
// Serializes admission with the completion transition. Recursive because an empty
// or immediately completed runtime commit may deliver its callback on this thread.
static std::recursive_mutex gWallpaperLock;
static uint64_t gWallpaperFrozenCommand,gWallpaperFrozenAt,gWallpaperAllowed,gWallpaperParked;
static NBTexture *gWallpaperFrozenOutput;
struct SingleSampleCopy {
 NmbTexture *source,*destination;
 uint64_t sourceLevel,sourceSlice,destinationLevel,destinationSlice;
 std::array<uint64_t,3> sourceOrigin,destinationOrigin,size;
 uint8_t slot;
 bool active;
};
struct DrawStateNote;
@interface NBEncoder : NBObject {
@public
 NmbEncoder *_handle;
 std::vector<SingleSampleCopy> *_resolveCopies;
 DrawStateNote *_drawNote;
}
@property(nonatomic) NmbEncoder *handle;
@property(nonatomic,strong) NBCommandBuffer *commandBuffer;
- (bool)check:(bool)ok what:(const char *)what;
@property(nonatomic,strong) NSMutableArray *dumpEntries;   // its NATIVE_METAL_DUMP_CB targets, given its label at endEncoding
// NATIVE_METAL_DUMP_CB: what is bound (stage << 8 | index: an [buffer, offset] pair or the bytes), the pipeline and depth/stencil state
// set, and how many draws so far.
@property(nonatomic,strong) NSMutableDictionary *dumpBound;
@property(nonatomic,strong) id dumpPipeline,dumpDepth;
@property(nonatomic) uint32_t dumpDraws;
@property(nonatomic,strong) NSMutableArray *dumpRuns;
@property(nonatomic) uint32_t drawIndex;   // this encoder's draws so far, for NATIVE_METAL_SKIP_DRAWS   // [pipeline info, depth info, first draw, count] for each run of draws with one state
- (void)noteState:(uint32_t)kind key:(uint32_t)key object:(const void *)object value:(uint64_t)value;
- (void)noteDraw;
@end
// NATIVE_METAL_DUMP_CB=FIRST[:COUNT]: the app's command buffers FIRST..FIRST+COUNT-1 (counted from 1, the plugin's own readbacks left
// out) have what they rendered read back after them, by a command buffer of the plugin's own on the same queue: every render pass's
// attachments and every texture a kernel could write, in the order first met. For each, standard error gets its channels' minimum,
// maximum and mean, its NaNs and infinities, and a 32x8 grid of brightness ('.' exactly black, 0-9, '+' above 1, '!' a NaN), from 64
// rows spread down it: where a frame goes black or wrong, the first texture that does names the pass.
static std::atomic<uint64_t> gAppCommits;
static std::pair<uint32_t,uint32_t> dumpRange() {
 if(__builtin_expect((hotDiagBits() & kHotDiagDump) == 0, 1)) return std::make_pair(0u,0u);
 std::atomic_thread_fence(std::memory_order_acquire);
 return std::make_pair(gDumpFirst, gDumpCount);
}
static __attribute__((noinline)) bool dumpMaybeSlow(NBCommandBuffer *commandBuffer) {
 std::atomic_thread_fence(std::memory_order_acquire);
 if(!gDumpFirst || commandBuffer.dumpReadback)return false;
 if(commandBuffer.dumpCapture)return true;
 const uint64_t next=gAppCommits.load()+1;
 const bool capture=next+16>=gDumpFirst && next<(uint64_t)gDumpFirst+gDumpCount;
 // Keep a selected buffer's complete encoding when other buffers commit before it.
 if(capture)commandBuffer.dumpCapture=YES;
 return capture;
}
// Whether a command buffer being encoded now may be one to dump: its number is not known until it commits, and others may commit first.
static inline bool dumpMaybe(NBCommandBuffer *commandBuffer) {
 if(__builtin_expect((hotDiagBits() & kHotDiagDump) == 0, 1))return false;
 return dumpMaybeSlow(commandBuffer);
}
static bool dumpAtPassEnd() {
 static const bool enabled=getenv("NATIVE_METAL_DUMP_PASS")!=nullptr;
 return enabled;
}
static void dumpPassSnapshot(NBCommandBuffer *commands,NSArray *targets);
// A line of the command buffer's NATIVE_METAL_DUMP_CB log (its passes, first draws and their state), printed before its readback.
// NATIVE_METAL_DUMP_ONLY=1: only the NATIVE_METAL_DUMP_IMAGE targets are read back and written, with no log, so a long range of
// command buffers (a small texture over hundreds of frames) costs little.
static bool dumpOnly() {static const bool only=getenv("NATIVE_METAL_DUMP_ONLY")!=nullptr;return only;}
static void dumpLine(NBCommandBuffer *commandBuffer,NSString *line) {
 if(dumpOnly() || !dumpMaybe(commandBuffer))return;
 if(!commandBuffer.dumpLog)commandBuffer.dumpLog=[NSMutableArray array];
 if(commandBuffer.dumpLog.count<20000)[commandBuffer.dumpLog addObject:line];
}
// The first 16 words of bound data as floats (NATIVE_METAL_DUMP_WORDS=N: N of them), and how many of its first 256 words are zero
// or NaN.
static NSString *dumpWords(const uint8_t *p,size_t n) {
 static const size_t words=[]{const char *v=getenv("NATIVE_METAL_DUMP_WORDS");return v && atoi(v)>0?size_t(atoi(v)):size_t(16);}();
 NSMutableString *s=[NSMutableString string];
 for(size_t i=0;i<std::min<size_t>(n/4,words);i++){float f;memcpy(&f,p+4*i,4);[s appendFormat:@" %.4g",f];}
 [s appendString:@" hex"];
 for(size_t i=0;i<std::min<size_t>(n/4,words);i++){uint32_t v;memcpy(&v,p+4*i,4);[s appendFormat:@" %08x",v];}
 size_t zero=0,nan=0;const size_t all=std::min<size_t>(n/4,256);
 for(size_t i=0;i<all;i++){uint32_t w;memcpy(&w,p+4*i,4);float f;memcpy(&f,&w,4);zero+=!w;nan+=std::isnan(f);}
 [s appendFormat:@" (of %zu words %zu zero, %zu NaN)",all,zero,nan];
 return s;
}
// NATIVE_METAL_DUMP_DRAWS=FIRST:LAST: which draws of each pass (counted from 1) are written in full, with the state set before them
// (default the first 6).
static bool dumpShown(uint32_t draw) {
 static const std::pair<unsigned,unsigned> shown=[]{
  unsigned first=1,last=6;const char *v=getenv("NATIVE_METAL_DUMP_DRAWS");
  if(v && sscanf(v,"%u:%u",&first,&last)!=2){first=1;last=6;}
  return std::make_pair(first,last);
 }();
 return draw>=shown.first && draw<=shown.second;
}
// NATIVE_METAL_DUMP_DRAWS_MATCH=TEXT: also every draw whose pipeline's description holds TEXT (renderDumpInfo, e.g. "c5=f92b" for
// the pipelines that blend into color 5), whatever its number.
static bool dumpMatched(NSString *pipeline) {
 static NSString *const text=[]{const char *v=getenv("NATIVE_METAL_DUMP_DRAWS_MATCH");return v?@(v):nil;}();
 return text.length && [pipeline containsString:text];
}
static void dumpNote(NBCommandBuffer *commandBuffer,NSMutableArray *into,id texture,NSUInteger level,NSUInteger slice,NSString *where) {
 if(!texture || ![texture isKindOfClass:[NBTexture class]])return;
 if(!dumpAtPassEnd())for(NSDictionary *seen in commandBuffer.dumpTargets)
  if(seen[@"texture"]==texture && [seen[@"level"] unsignedIntegerValue]==level && [seen[@"slice"] unsignedIntegerValue]==slice)return;
 for(NSDictionary *seen in commandBuffer.dumpPending)
  if(seen[@"texture"]==texture && [seen[@"level"] unsignedIntegerValue]==level && [seen[@"slice"] unsignedIntegerValue]==slice)return;
 [into addObject:[NSMutableDictionary dictionaryWithDictionary:@{@"texture":texture,@"level":@(level),@"slice":@(slice),@"where":where}]];
}
// The encoding thread, in the render server: the runtime's half of each encoder call -- binding, draws, the end of a pass, an encoder's
// making and a command buffer's submission -- runs on a thread of the process's own, in the order the calls were made, and the caller
// goes on once it has recorded the call. The render server's display thread spent most of a frame in the runtime (a home-screen drag:
// about 60% of a thread busy 90% of the time); split, CoreAnimation's own encoding and the runtime's run on two cores at once (the
// display thread at 34%, the drag 10% faster on as many cycles a frame). What reads a command buffer's state back -- a wait, its status,
// the in-flight use of a resource -- first lets the thread catch up (encodeDrain). Other processes keep each call on the caller's
// thread: where the runtime is nearly all a thread's work the split only adds its cost (GFXBench's Driver Overhead 2: 12% fewer frames
// on 40% more CPU a frame). Switches read when a process starts: /private/var/ngpu/debug/encode-thread puts every process on one,
// no-encode-thread none.
static const bool gEncodeThread=access("/private/var/ngpu/debug/no-encode-thread",F_OK)!=0 &&
                                !(getenv("METAL2VULKAN_INLINE_ENCODE") && strcmp(getenv("METAL2VULKAN_INLINE_ENCODE"),"1")==0) &&
                                (isRenderServer() || access("/private/var/ngpu/debug/encode-thread",F_OK)==0);

// M4.7 Switch S1: Lock-free ulock wait primitives (ChangeWord + UL_UNFAIR_LOCK OwnedWord with RT turnstile donation)
// and lock-free MPSC HandoffQueue (ported from ios-on-switch-lmao TegraGM20BMetal).
namespace m47_sync {
class ChangeWord {
public:
 void changed() {
  word_.fetch_add(1, std::memory_order_seq_cst);
  if (waiters_.load(std::memory_order_seq_cst))
   __ulock_wake(kCompareAndWait | kWakeAll | kNoErrno, &word_, 0);
 }
 template <typename Done> void waitOnce(Done &&done) {
  waiters_.fetch_add(1, std::memory_order_seq_cst);
  const uint32_t seen = word_.load(std::memory_order_seq_cst);
  if (!done())
   __ulock_wait(kCompareAndWait | kNoErrno, &word_, seen, 0);
  waiters_.fetch_sub(1, std::memory_order_relaxed);
 }
private:
 static constexpr uint32_t kCompareAndWait = 1, kWakeAll = 0x100, kNoErrno = 0x1000000;
 std::atomic<uint32_t> word_{0}, waiters_{0};
};

class OwnedWord {
public:
 void setOwner(uint32_t owner) {
  const uint32_t prev = owner_.exchange(owner, std::memory_order_seq_cst);
  if (prev != owner && waiters_.load(std::memory_order_seq_cst))
   __ulock_wake(kUnfairLock | kWakeAll | kWakeAllowNonOwner | kNoErrno, &owner_, 0);
 }
 void clear() { setOwner(0); }
 bool hasOwner() const { return owner_.load(std::memory_order_acquire) != 0; }
 uint32_t owner() const { return owner_.load(std::memory_order_acquire); }
 template <typename Done> bool waitOnce(Done &&done, uint32_t &failedOwner) {
  const uint32_t self = currentOwner();
  waiters_.fetch_add(1, std::memory_order_seq_cst);
  const uint32_t seen = owner_.load(std::memory_order_seq_cst);
  bool waited = false;
  if (!done() && seen != 0 && seen != self && seen != failedOwner) {
   const int r = __ulock_wait(kUnfairLock | kNoErrno, &owner_, seen, 0);
   if (r >= 0 || r == -EINTR) {
    waited = true;
   } else if (r == -EFAULT) {
    (void)owner_.load(std::memory_order_relaxed);
    waited = true;
   } else if (r != -EAGAIN) {
    failedOwner = seen;
   }
  }
  waiters_.fetch_sub(1, std::memory_order_relaxed);
  return waited;
 }
 static uint32_t currentOwner() { return uint32_t(pthread_mach_thread_np(pthread_self())); }
private:
 static constexpr uint32_t kUnfairLock = 2, kWakeAll = 0x100, kWakeAllowNonOwner = 0x400, kNoErrno = 0x1000000;
 std::atomic<uint32_t> owner_{0}, waiters_{0};
};

template <typename T> class HandoffQueue {
 static constexpr uint32_t kNone = ~0u, kFirstChunk = 8, kChunks = 24;
 static constexpr uint32_t kCompareAndWait = 1, kWakeAll = 0x100, kNoErrno = 0x1000000;
 struct Node {
  T item{};
  Node *next = nullptr;
  std::atomic<uint32_t> spareNext{kNone};
  uint32_t index = 0;
 };
public:
 HandoffQueue() = default;
 ~HandoffQueue() {
  for (std::atomic<Node *> &chunk : chunks_) delete[] chunk.load(std::memory_order_relaxed);
 }
 void push(T &&item, bool wake = true) {
  Node *node = spare();
  node->item = std::move(item);
  count_.fetch_add(1, std::memory_order_relaxed);
  node->next = given_.load(std::memory_order_relaxed);
  while (!given_.compare_exchange_weak(node->next, node, std::memory_order_seq_cst, std::memory_order_relaxed)) {}
  if (wake) signal();
 }
 T &front() {
  take();
  while (!head_) {
   waitForever();
   take();
  }
  return head_->item;
 }
 T *peek() {
  take();
  return head_ ? &head_->item : nullptr;
 }
 void pop() {
  Node *node = head_;
  head_ = node->next;
  if (!head_) tail_ = nullptr;
  node->item = T();
  uint64_t h = spare_.load(std::memory_order_relaxed);
  do node->spareNext.store(uint32_t(h), std::memory_order_relaxed);
  while (!spare_.compare_exchange_weak(h, pack(node->index, uint32_t(h >> 32) + 1),
                                       std::memory_order_release, std::memory_order_relaxed));
  count_.fetch_sub(1, std::memory_order_release);
 }
 size_t size() const { return count_.load(std::memory_order_acquire); }
private:
 static uint64_t pack(uint32_t index, uint32_t count) { return (uint64_t(count) << 32) | index; }
 static uint32_t chunkOf(uint32_t index) { return 31u - uint32_t(__builtin_clz(index / kFirstChunk + 1u)); }
 static uint32_t chunkStart(uint32_t chunk) { return kFirstChunk * ((1u << chunk) - 1u); }
 Node *nodeAt(uint32_t index) {
  const uint32_t chunk = chunkOf(index);
  return &chunks_[chunk].load(std::memory_order_acquire)[index - chunkStart(chunk)];
 }
 Node *spare() {
  uint64_t h = spare_.load(std::memory_order_acquire);
  for (;;) {
   const uint32_t index = uint32_t(h);
   if (index == kNone) return made();
   Node *node = nodeAt(index);
   const uint32_t next = node->spareNext.load(std::memory_order_relaxed);
   if (spare_.compare_exchange_weak(h, pack(next, uint32_t(h >> 32) + 1),
                                    std::memory_order_acq_rel, std::memory_order_acquire))
    return node;
  }
 }
 Node *made() {
  const uint32_t index = made_.fetch_add(1, std::memory_order_relaxed);
  const uint32_t chunk = chunkOf(index);
  Node *nodes = chunks_[chunk].load(std::memory_order_acquire);
  if (!nodes) {
   Node *fresh = new Node[kFirstChunk << chunk];
   if (chunks_[chunk].compare_exchange_strong(nodes, fresh, std::memory_order_acq_rel, std::memory_order_acquire))
    nodes = fresh;
   else
    delete[] fresh;
  }
  Node *node = &nodes[index - chunkStart(chunk)];
  node->index = index;
  return node;
 }
 void take() {
  if (!given_.load(std::memory_order_seq_cst)) return;
  Node *given = given_.exchange(nullptr, std::memory_order_acquire);
  Node *first = nullptr, *last = given;
  while (given) {
   Node *next = given->next;
   given->next = first;
   first = given;
   given = next;
  }
  if (tail_) tail_->next = first;
  else head_ = first;
  tail_ = last;
 }
 void signal() {
  if (wakeState_.exchange(1, std::memory_order_seq_cst) == 2)
   __ulock_wake(kCompareAndWait | kWakeAll | kNoErrno, &wakeState_, 0);
 }
 void waitForever() {
  uint32_t expected = 1;
  if (wakeState_.compare_exchange_strong(expected, 0, std::memory_order_seq_cst, std::memory_order_relaxed))
   return;
  for (;;) {
   expected = 0;
   if (!wakeState_.compare_exchange_strong(expected, 2, std::memory_order_seq_cst, std::memory_order_relaxed)) {
    wakeState_.store(0, std::memory_order_seq_cst);
    return;
   }
   (void)__ulock_wait(kCompareAndWait | kNoErrno, &wakeState_, 2, 0);
   if (wakeState_.exchange(0, std::memory_order_seq_cst) == 1)
    return;
  }
 }
 std::atomic<Node *> given_{nullptr};
 std::atomic<uint64_t> spare_{pack(kNone, 0)};
 std::atomic<uint32_t> made_{0};
 std::atomic<Node *> chunks_[kChunks]{};
 std::atomic<size_t> count_{0};
 Node *head_ = nullptr, *tail_ = nullptr;
 std::atomic<uint32_t> wakeState_{0};
};

// M4.7 Switch S2: 64-entry direct-mapped ownership memo inside NBCommandBuffer (0 heap allocs).
struct OwnMemo {
 static constexpr size_t kSize = 64;
 const void *slots[kSize] = {};
 inline void clear() { memset(slots, 0, sizeof slots); }
 inline bool hitOrInsert(const void *p) {
  const uintptr_t k = reinterpret_cast<uintptr_t>(p);
  const size_t idx = ((k >> 4) ^ (k >> 10)) & (kSize - 1);
  if (slots[idx] == p) return true;
  slots[idx] = p;
  return false;
 }
};
} // namespace m47_sync

// M4.7 Switch S5: Runtime-introspected ObjC struct layout parser (ported from ios-on-switch-lmao objc_layout.h)
// to skip nil attachments in MTLRenderPassDescriptorInternal with zero lazy ObjC descriptor allocations.
namespace m47_objc {
struct Field {
 std::string_view name;
 size_t offset, size;
 char kind;
};
struct Cursor {
 std::string_view s;
 size_t at = 0;
 char peek() const { return at < s.size() ? s[at] : '\0'; }
};
static inline size_t alignUp(size_t v, size_t a) { return a ? (v + a - 1) / a * a : v; }
static bool parse(Cursor &c, size_t &size, size_t &align, std::vector<Field> *fields);
static inline bool quoted(Cursor &c, std::string_view &name) {
 if (c.peek() != '"') return false;
 const size_t end = c.s.find('"', c.at + 1);
 if (end == std::string_view::npos) return false;
 name = c.s.substr(c.at + 1, end - c.at - 1);
 c.at = end + 1;
 return true;
}
static inline bool body(Cursor &c, char close, bool isUnion, size_t &size, size_t &align, std::vector<Field> *fields) {
 size = 0; align = 1;
 while (c.peek() != close) {
  if (!c.peek()) return false;
  std::string_view name;
  quoted(c, name);
  size_t fieldSize = 0, fieldAlign = 1;
  const char kind = c.peek();
  if (!parse(c, fieldSize, fieldAlign, nullptr)) return false;
  const size_t offset = isUnion ? 0 : alignUp(size, fieldAlign);
  if (fields) fields->push_back({name, offset, fieldSize, kind});
  size = isUnion ? (fieldSize > size ? fieldSize : size) : offset + fieldSize;
  align = fieldAlign > align ? fieldAlign : align;
 }
 c.at++;
 size = alignUp(size, align);
 return true;
}
static bool parse(Cursor &c, size_t &size, size_t &align, std::vector<Field> *fields) {
 while (c.peek() && std::string_view("rnNoORVA").find(c.peek()) != std::string_view::npos) c.at++;
 const char code = c.peek();
 c.at++;
 switch (code) {
  case 'c': case 'C': case 'B': size = align = 1; return true;
  case 's': case 'S': size = align = 2; return true;
  case 'i': case 'I': case 'l': case 'L': case 'f': size = align = 4; return true;
  case 'q': case 'Q': case 'd': case '*': case '#': case ':': size = align = 8; return true;
  case '@': {
   size = align = 8;
   if (c.peek() == '?') { c.at++; return true; }
   if (c.peek() == '"') {
    const size_t end = c.s.find('"', c.at + 1);
    if (end == std::string_view::npos) return false;
    const char after = end + 1 < c.s.size() ? c.s[end + 1] : '\0';
    if (after == '"' || after == '}' || after == ')' || after == ']' || after == '\0') c.at = end + 1;
   }
   return true;
  }
  case '^': {
   size = align = 8;
   if (c.peek() == '?') { c.at++; return true; }
   if (c.peek() == '{' || c.peek() == '(') {
    int depth = 0;
    do {
     const char ch = c.peek();
     depth += (ch == '{' || ch == '(');
     depth -= (ch == '}' || ch == ')');
     c.at++;
    } while (depth && c.peek());
    return depth == 0;
   }
   size_t s2 = 0, a2 = 1;
   return parse(c, s2, a2, nullptr);
  }
  case '[': {
   size_t count = 0;
   while (c.peek() >= '0' && c.peek() <= '9') { count = count * 10 + size_t(c.peek() - '0'); c.at++; }
   size_t elem = 0, ea = 1;
   if (!parse(c, elem, ea, nullptr) || c.peek() != ']') return false;
   c.at++;
   size = elem * count; align = ea;
   return true;
  }
  case '{': case '(': {
   const char close = code == '{' ? '}' : ')';
   const size_t eq = c.s.find('=', c.at), cl = c.s.find(close, c.at);
   if (eq == std::string_view::npos || (cl != std::string_view::npos && cl < eq)) return false;
   c.at = eq + 1;
   return body(c, close, code == '(', size, align, fields);
  }
  default: return false;
 }
}
static inline bool structFields(std::string_view type, std::vector<Field> &fields, size_t &size) {
 Cursor c{type}; size_t align = 1;
 fields.clear();
 if (c.peek() != '{') return false;
 return parse(c, size, align, &fields) && c.at == type.size();
}
static inline const Field *findField(const std::vector<Field> &fields, std::string_view name, char kind) {
 for (const Field &f : fields) if (f.name == name && (!kind || f.kind == kind)) return &f;
 return nullptr;
}
struct RenderPassLayout {
 bool ok = false;
 Class descriptor = nil, array = nil, attachment[3] = {};
 ptrdiff_t attachmentsAt = 0;
 ptrdiff_t slotAt[10] = {};
 ptrdiff_t textureAt[3] = {};
};
static bool privateFieldAt(Class cls, const char *name, char kind, ptrdiff_t &at) {
 Ivar ivar = class_getInstanceVariable(cls, "_private");
 const char *type = ivar ? ivar_getTypeEncoding(ivar) : nullptr;
 size_t size = 0;
 std::vector<Field> fields;
 if (!type || !structFields(type, fields, size) || size_t(ivar_getOffset(ivar)) + size > class_getInstanceSize(cls))
  return false;
 const Field *f = findField(fields, name, kind);
 if (!f) return false;
 at = ivar_getOffset(ivar) + ptrdiff_t(f->offset);
 return true;
}
static RenderPassLayout probeRenderPassLayout() {
 RenderPassLayout l{};
 @autoreleasepool {
  MTLRenderPassDescriptor *d = [MTLRenderPassDescriptor renderPassDescriptor];
  if (!d) return l;
  id kinds[3] = {d.colorAttachments[0], d.depthAttachment, d.stencilAttachment};
  if (!kinds[0] || !kinds[1] || !kinds[2]) return l;
  l.descriptor = object_getClass(d);
  if (!privateFieldAt(l.descriptor, "attachments", '@', l.attachmentsAt)) return l;
  void *arr = nullptr;
  memcpy(&arr, reinterpret_cast<const uint8_t *>((__bridge const void *)d) + l.attachmentsAt, sizeof arr);
  if (!arr) return l;
  l.array = object_getClass((__bridge id)arr);
  Ivar ivColors = class_getInstanceVariable(l.array, "_color_descriptors");
  Ivar ivDepth = class_getInstanceVariable(l.array, "_depth_descriptor");
  Ivar ivStencil = class_getInstanceVariable(l.array, "_stencil_descriptor");
  if (!ivColors || !ivDepth || !ivStencil) return l;
  const ptrdiff_t cBase = ivar_getOffset(ivColors);
  for (size_t i = 0; i < 8; ++i) l.slotAt[i] = cBase + ptrdiff_t(i * sizeof(void *));
  l.slotAt[8] = ivar_getOffset(ivDepth);
  l.slotAt[9] = ivar_getOffset(ivStencil);
  for (size_t k = 0; k < 3; ++k) {
   void *slot = nullptr;
   memcpy(&slot, static_cast<const uint8_t *>(arr) + l.slotAt[k ? 7 + k : 0], sizeof slot);
   if (slot != (__bridge void *)kinds[k]) return l;
   l.attachment[k] = object_getClass(kinds[k]);
   if (!privateFieldAt(l.attachment[k], "texture", '@', l.textureAt[k])) return l;
  }
  l.ok = true;
 }
 return l;
}
static const RenderPassLayout &renderPassLayout() {
 static const RenderPassLayout l = probeRenderPassLayout();
 return l;
}
} // namespace m47_objc

// M4.7 Switch S3: EncodeBatch with inline bump data allocation (0 std::vector mallocs for setBytes /
// renderPassDescriptor), trivially-destructible closure dispatch, and per-batch deduplicated owner pinning.
class EncodeBatch {
 struct Chunk {std::unique_ptr<uint8_t[]> bytes;size_t capacity=0,used=0;};
 struct Header {void (*run)(void *closure);size_t size;};
 static constexpr size_t kAlign=16,kChunk=16384;
 static constexpr size_t rounded(size_t n) {return (n+kAlign-1)&~(kAlign-1);}
 std::vector<Chunk> chunks;
 size_t at=0;
 __unsafe_unretained id lastPinned=nil;
 std::vector<__strong id> pinned;
 uint8_t *allocRaw(size_t need) {
  while(at<chunks.size() && chunks[at].used+need>chunks[at].capacity)at++;
  if(at==chunks.size()) {
   static_assert(kAlign<=__STDCPP_DEFAULT_NEW_ALIGNMENT__,"operator new aligns a chunk for its slots");
   Chunk chunk;chunk.capacity=std::max(kChunk,need);chunk.bytes.reset(new uint8_t[chunk.capacity]);
   chunks.push_back(std::move(chunk));
  }
  Chunk &chunk=chunks[at];
  uint8_t *slot=chunk.bytes.get()+chunk.used;chunk.used+=need;
  return slot;
 }
public:
 uint64_t serial=0,enqueuedUs=0,enqueuedNs=0;
 size_t count=0;
 std::atomic<bool> *drainSignal=nullptr;
 inline void pin(__unsafe_unretained id obj) {
  if(obj && obj!=lastPinned) {
   lastPinned=obj;
   pinned.push_back(obj);
  }
 }
 void *allocData(const void *src,size_t len) {
  if(!src || !len)return nullptr;
  const size_t need=rounded(sizeof(Header))+rounded(len);
  uint8_t *slot=allocRaw(need);
  new(slot) Header{nullptr,need};
  uint8_t *dst=slot+rounded(sizeof(Header));
  memcpy(dst,src,len);
  return dst;
 }
 template<class F> void add(F &&work) {
  using Closure=std::decay_t<F>;
  static_assert(alignof(Closure)<=kAlign,"an encoder call's closure is aligned beyond its batch's slots");
  const size_t need=rounded(sizeof(Header))+rounded(sizeof(Closure));
  uint8_t *slot=allocRaw(need);
  count++;
  if constexpr (std::is_trivially_destructible_v<Closure>) {
   new(slot) Header{[](void *closure){(*static_cast<Closure *>(closure))();},need};
  } else {
   new(slot) Header{[](void *closure){Closure &call=*static_cast<Closure *>(closure);call();call.~Closure();},need};
  }
  new(slot+rounded(sizeof(Header))) Closure(std::forward<F>(work));
 }
 // Each call in the order added, each destroyed once it ran; pinned owners released once at batch end.
 void run() {
  for(Chunk &chunk:chunks) {
   for(size_t offset=0;offset<chunk.used;) {
    const Header &header=*reinterpret_cast<const Header *>(chunk.bytes.get()+offset);
    if(header.run)header.run(chunk.bytes.get()+offset+rounded(sizeof(Header)));
    offset+=header.size;
   }
   chunk.used=0;
  }
  at=0;count=0;
  lastPinned=nil;
  if(!pinned.empty())pinned.clear();
 }
};

struct EncodeThread {
 m47_sync::HandoffQueue<EncodeBatch *> queue;
 m47_sync::OwnedWord drainWord;
 m47_sync::ChangeWord drainChange;
 os_unfair_lock spareLock = OS_UNFAIR_LOCK_INIT;
 std::vector<EncodeBatch *> spare;
 std::atomic<uint64_t> queued{0}, inFlight{0};
};
static thread_local bool tOnEncodeThread;
static thread_local EncodeBatch *tBatch;
// M4.7 Switch S1: Adopt CoreAnimation's real-time Mach THREAD_TIME_CONSTRAINT_POLICY first
// (pthread_getschedparam reports SCHED_OTHER for Mach RT threads and previously no-op'd!),
// falling back to POSIX schedparam for non-RT fixed-priority threads.
struct RenderSchedulingHost {
 using Thread=thread_t;
 struct Policy {
  bool realtime=false;
  thread_time_constraint_policy_data_t time{};
  thread_extended_policy_data_t extended{};
  thread_precedence_policy_data_t precedence{};
 };
 static Thread current(){return mach_thread_self();}
 static void release(Thread thread){mach_port_deallocate(mach_task_self(),thread);}
 static bool alive(Thread thread){mach_port_type_t type=0;return mach_port_type(mach_task_self(),thread,&type)==KERN_SUCCESS && (type&MACH_PORT_TYPE_SEND);}
 static bool capture(pthread_t reference,Policy &p) {
  const thread_t thread=pthread_mach_thread_np(reference);
  if(thread==MACH_PORT_NULL)return false;
  boolean_t def=FALSE;mach_msg_type_number_t count=THREAD_TIME_CONSTRAINT_POLICY_COUNT;
  if(thread_policy_get(thread,THREAD_TIME_CONSTRAINT_POLICY,(thread_policy_t)&p.time,&count,&def)==KERN_SUCCESS && !def && p.time.period && p.time.computation){p.realtime=true;return true;}
  int scheduling=SCHED_OTHER;sched_param param{};
  if(pthread_getschedparam(reference,&scheduling,&param) || scheduling==SCHED_OTHER)return false;
  count=THREAD_EXTENDED_POLICY_COUNT;def=FALSE;
  if(thread_policy_get(thread,THREAD_EXTENDED_POLICY,(thread_policy_t)&p.extended,&count,&def)!=KERN_SUCCESS)return false;
  count=THREAD_PRECEDENCE_POLICY_COUNT;def=FALSE;
  return thread_policy_get(thread,THREAD_PRECEDENCE_POLICY,(thread_policy_t)&p.precedence,&count,&def)==KERN_SUCCESS;
 }
 static bool apply(Thread thread,const Policy &p) {
  if(p.realtime)return thread_policy_set(thread,THREAD_TIME_CONSTRAINT_POLICY,(thread_policy_t)&p.time,THREAD_TIME_CONSTRAINT_POLICY_COUNT)==KERN_SUCCESS;
  thread_extended_policy_data_t oldExtended{};thread_precedence_policy_data_t oldPrecedence{};
  mach_msg_type_number_t count=THREAD_EXTENDED_POLICY_COUNT;boolean_t def=FALSE;
  if(thread_policy_get(thread,THREAD_EXTENDED_POLICY,(thread_policy_t)&oldExtended,&count,&def)!=KERN_SUCCESS)return false;
  count=THREAD_PRECEDENCE_POLICY_COUNT;def=FALSE;
  if(thread_policy_get(thread,THREAD_PRECEDENCE_POLICY,(thread_policy_t)&oldPrecedence,&count,&def)!=KERN_SUCCESS)return false;
  if(thread_policy_set(thread,THREAD_EXTENDED_POLICY,(thread_policy_t)&p.extended,THREAD_EXTENDED_POLICY_COUNT)!=KERN_SUCCESS)return false;
  if(thread_policy_set(thread,THREAD_PRECEDENCE_POLICY,(thread_policy_t)&p.precedence,THREAD_PRECEDENCE_POLICY_COUNT)==KERN_SUCCESS)return true;
  (void)thread_policy_set(thread,THREAD_EXTENDED_POLICY,(thread_policy_t)&oldExtended,THREAD_EXTENDED_POLICY_COUNT);
  (void)thread_policy_set(thread,THREAD_PRECEDENCE_POLICY,(thread_policy_t)&oldPrecedence,THREAD_PRECEDENCE_POLICY_COUNT);
  return false;
 }
};
static render_scheduling::Workers<RenderSchedulingHost> &renderWorkers() {
 static auto *workers=new render_scheduling::Workers<RenderSchedulingHost>;
 return *workers;
}
static std::atomic<pthread_t> gEncodeReference{nullptr};
static void encodeAdoptReference() {
 static bool adopted=false;
 if(adopted)return;
 const pthread_t reference=gEncodeReference.load(std::memory_order_acquire);
 if(!reference)return;
 adopted=true;
 const thread_t refMach=pthread_mach_thread_np(reference);
 if(refMach!=MACH_PORT_NULL) {
  thread_time_constraint_policy_data_t tc{};
  mach_msg_type_number_t count=THREAD_TIME_CONSTRAINT_POLICY_COUNT;
  boolean_t getDefault=FALSE;
  if(thread_policy_get(refMach,THREAD_TIME_CONSTRAINT_POLICY,(thread_policy_t)&tc,&count,&getDefault)==KERN_SUCCESS &&
     !getDefault && tc.period>0 && tc.computation>0) {
   if(thread_policy_set(mach_thread_self(),THREAD_TIME_CONSTRAINT_POLICY,(thread_policy_t)&tc,
                        THREAD_TIME_CONSTRAINT_POLICY_COUNT)==KERN_SUCCESS)
    return;
  }
 }
 int policy=SCHED_OTHER;sched_param param{};
 if(pthread_getschedparam(reference,&policy,&param) || policy==SCHED_OTHER)return;
 (void)pthread_setschedparam(pthread_self(),policy,&param);
}
static EncodeThread &encodeThread() {
 static EncodeThread *thread=[]{
  EncodeThread *t=new EncodeThread;
  pthread_t id;pthread_attr_t attr;pthread_attr_init(&attr);
  pthread_attr_set_qos_class_np(&attr,QOS_CLASS_USER_INTERACTIVE,0);
  pthread_create(&id,&attr,[](void *arg)->void * {
   EncodeThread &t=*(EncodeThread *)arg;tOnEncodeThread=true;
   pthread_setname_np("native-metal-encode");traceThread(2);
   const uint32_t selfPort=m47_sync::OwnedWord::currentOwner();
   for(;;) {
    EncodeBatch *batch=t.queue.front();
    t.queue.pop();
    t.drainWord.setOwner(selfPort);
    t.drainChange.changed();
    const uint32_t depth=(uint32_t)t.queue.size(),tasks=(uint32_t)batch->count;
    tEncodeBatchId=batch->serial;
    encodeAdoptReference();
    renderWorkers().adopt(pthread_self());
    batchStage(batch->serial,2,batch->enqueuedUs,tasks,depth);
    const bool prof=cpuProfOn();
    const uint64_t wStart=prof?cpuProfNowNs():0;
    const uint64_t cStart=prof?cpuProfThreadCpuNs():0;
    if(prof) {
     if(batch->enqueuedNs && wStart>=batch->enqueuedNs) gEncProf.queueWaitNs+=(wStart-batch->enqueuedNs);
     gEncProf.curBatchWallStartNs=wStart;
     gEncProf.curBatchCpuStartNs=cStart;
    }
    const uint64_t cpuBefore=diagOn()?threadCpuUs():0;
    @autoreleasepool {batch->run();}
    if(prof) {
     const uint64_t wEnd=cpuProfNowNs(),cEnd=cpuProfThreadCpuNs();
     if(gEncProf.curBatchWallStartNs && wEnd>=gEncProf.curBatchWallStartNs) gEncProf.wallNs+=(wEnd-gEncProf.curBatchWallStartNs);
     if(gEncProf.curBatchCpuStartNs && cEnd>=gEncProf.curBatchCpuStartNs) gEncProf.cpuNs+=(cEnd-gEncProf.curBatchCpuStartNs);
     gEncProf.curBatchWallStartNs=0;
     gEncProf.curBatchCpuStartNs=0;
     gEncProf.batches+=1;
    }
    const uint64_t finishedSerial=batch->serial;
    batchStage(finishedSerial,3,batch->enqueuedUs,tasks,depth,diagOn()?(uint32_t)(threadCpuUs()-cpuBefore):0);tEncodeBatchId=0;
    std::atomic<bool> *sig=batch->drainSignal;
    batch->drainSignal=nullptr;
    os_unfair_lock_lock(&t.spareLock);
    t.spare.push_back(batch);
    os_unfair_lock_unlock(&t.spareLock);
    t.inFlight.fetch_sub(1,std::memory_order_release);
    if(sig) sig->store(true,std::memory_order_release);
    t.drainWord.clear();
    t.drainChange.changed();
   }
   return nullptr;
  },t);
  pthread_attr_destroy(&attr);
  return t;
 }();
 return *thread;
}
static bool onEncodeQueue() {return tOnEncodeThread;}
static inline EncodeBatch *ensureBatch() {
 if(!tBatch) {
  EncodeThread &t=encodeThread();
  os_unfair_lock_lock(&t.spareLock);
  if(!t.spare.empty()){tBatch=t.spare.back();t.spare.pop_back();}
  os_unfair_lock_unlock(&t.spareLock);
  if(!tBatch)tBatch=new EncodeBatch;
 }
 return tBatch;
}
static void encodeFlush(bool force=false) {
 if(!tBatch || (!tBatch->count && !force))return;
 const bool prof=cpuProfOn();
 const uint64_t t0=prof?cpuProfNowNs():0;
 EncodeThread &t=encodeThread();
 EncodeBatch *batch=tBatch;tBatch=nullptr;
 const uint64_t serial=t.queued.fetch_add(1,std::memory_order_acq_rel)+1;
 const uint64_t queuedUs=nowUs();
 batch->serial=serial;batch->enqueuedUs=queuedUs;
 batch->enqueuedNs=prof?cpuProfNowNs():0;
 const uint32_t tasks=(uint32_t)batch->count,depth=(uint32_t)t.queue.size();
 t.inFlight.fetch_add(1,std::memory_order_acq_rel);
 t.queue.push(std::move(batch));
 batchStage(serial,1,queuedUs,tasks,depth);
 if(prof) {
  tCpuProfFlushNs+=(cpuProfNowNs()-t0);
  tCpuProfFlushCalls+=1;
 }
}
// A closure takes what it uses by value (C arrays as std::array) or strongly (the objects whose handles it passes), as the call made it.
template<class F> static void encodeLaterRaw(F &&work) {
 if(!gEncodeThread || onEncodeQueue()){work();return;}
 EncodeBatch *b=ensureBatch();
 b->add(std::forward<F>(work));
 if(b->count>=128)encodeFlush();
}
static void encodeDrain() {
 if(!gEncodeThread || onEncodeQueue())return;
 EncodeThread &t=encodeThread();
 if((!tBatch || !tBatch->count) && t.inFlight.load(std::memory_order_acquire)==0)return;
 std::atomic<bool> drained{false};
 EncodeBatch *b=ensureBatch();
 b->drainSignal=&drained;
 encodeFlush(true);
 auto isDone=[&]{return drained.load(std::memory_order_acquire);};
 uint32_t failedOwner=0;
 while(!isDone()) {
  if(!t.drainWord.waitOnce(isDone,failedOwner)) {
   t.drainChange.waitOnce([&]{
    if(isDone())return true;
    const uint32_t cur=t.drainWord.owner();
    return cur!=0 && cur!=failedOwner;
   });
  }
 }
}
template<class F> struct TracedEncodeCall {
 std::optional<F> work;const char *label;uint32_t line;uint64_t id,command,parent,queued;
 void operator()() {
  DetailCommandScope scope(command);const uint64_t began=nowUs();
  (*work)();const uint64_t ran=nowUs();
  if(ran-began>=250) {
   detailDefinition((uintptr_t)label,label);
   detailPoint(id,1,2,command,tEncodeBatchId,(uintptr_t)label,began,parent,queued,line,ran);
  }
  const uint64_t releasing=nowUs();work.reset();
  const uint64_t released=nowUs();
  if(released-releasing>=250)detailPoint(id,2,2,command,tEncodeBatchId,(uintptr_t)label,releasing,parent,queued,line,released);
 }
};
template<class F> static void encodeLater(F &&work,const char *label,uint32_t line,uint64_t command) {
 if(!diagOn()){encodeLaterRaw(std::forward<F>(work));return;}
 using Closure=std::decay_t<F>;
 encodeLaterRaw(TracedEncodeCall<Closure>{std::optional<Closure>(std::forward<F>(work)),label,line,
                ++gDetailSequence,command,0,nowUs()});
}
#define ENCODE(...) encodeLater([=]{__VA_ARGS__;},__func__,__LINE__,diagOn()?encodeCommandOf(self):0)
template<class F> static inline void encodeLaterPinned(__unsafe_unretained id owner,F &&work,const char *label,uint32_t line,uint64_t command) {
 if(!gEncodeThread || onEncodeQueue()){work();return;}
 if(__builtin_expect(diagOn(),0)) {
  __strong id strongOwner=owner;
  using Closure=std::decay_t<F>;
  Closure fn(std::forward<F>(work));
  encodeLater([strongOwner,fn=std::move(fn)]() mutable {(void)strongOwner;fn();},label,line,command);
  return;
 }
 EncodeBatch *b=ensureBatch();
 b->pin(owner);
 b->add(std::forward<F>(work));
 if(b->count>=128)encodeFlush();
}
static inline void encCheck(__unsafe_unretained NBEncoder *enc,bool ok,const char *what) {
 if(__builtin_expect(!ok,0))[enc check:false what:what];
}
static inline void syncSurfaceSeed(__unsafe_unretained NBEncoder *enc,__unsafe_unretained NBTexture *nt) {
 if(!nt)return;
 if(IOSurfaceRef surf=nt.surface) {
  const uint32_t seed=IOSurfaceGetSeed(surf);
  if(!nt.hasSurfaceSeed || nt.lastSurfaceSeed!=seed) {
   nt.hasSurfaceSeed=YES;nt.lastSurfaceSeed=seed;
   NmbTexture *tHandle=nt.handle;
   encodeLaterPinned(enc,[tHandle,seed]{nmb_texture_set_surface_seed(tHandle,seed);},
                     __func__,__LINE__,diagOn()?encodeCommandOf(enc):0);
  }
 }
}
// Held while a resource wait reads an in-flight command buffer's runtime handle and while a locally refused command buffer frees it.
static std::mutex gRuntimeHandleLock;
static void waitForResource(id resource) {
 encodeDrain();   // every committed command buffer's uses recorded
 const uint64_t began=nowUs();
 NSArray *pending;@synchronized(gInFlight){pending=gInFlight.allObjects;}
 for(NBCommandBuffer *commandBuffer in pending) {
  int dependency=-1;
  {
   std::lock_guard<std::mutex> guard(gRuntimeHandleLock);
   if([resource isKindOfClass:[NBBuffer class]])dependency=nmb_command_buffer_uses_buffer(commandBuffer.handle,[(NBBuffer *)resource handle]);
   else if([resource isKindOfClass:[NBTexture class]])dependency=nmb_command_buffer_uses_texture(commandBuffer.handle,[(NBTexture *)resource handle]);
  }
  gResourceChecks++;
  // An unknown result retains the old conservative wait. False means no matching storage
  // (or GPU work already completed), not a fabricated completion for a pending dependency.
  if(dependency!=0)[(id<MTLCommandBuffer>)commandBuffer waitUntilCompleted];else gResourceSkipped++;
 }
 gTimeResourceWait.add(began);
}
// /private/var/ngpu/debug/draw-stats (read when a process starts): for each draw, which kinds of an encoder's state changed since the draw
// before it in the encoder -- a setter that binds what is already bound changes nothing -- tallied per process into
// ngpu-draw-stats-<process>.txt in its temporary directory every 2000 draws (the render server's sandbox refuses /private/var/tmp): how
// often a draw binds what the draw before it bound, which a runtime that kept the last draw's bind work could skip.
// Which pipeline formats draw into which pass targets (telemetry DF rows): a pass key (colour 0 format, load action, a surface, a big target)
// with the bound pipeline's colour 0 format, counted at each pipeline bind. A state format that is not its target's is the case plain Metal
// stores with the target's byte order (BGRA8 exchanges bytes 0 and 2).
static std::mutex gPassFormatLock;
static struct {uint64_t key,n;} gPassFormatRows[32];
static unsigned gPassFormatCount;
static void noteFormats(uint64_t key) {
 if(!diagOn())return;
 const bool prof=cpuProfOn();
 const uint64_t t0=prof?cpuProfNowNs():0;
 {std::lock_guard<std::mutex> lock(gPassFormatLock);
  for(unsigned i=0;i<gPassFormatCount;i++)if(gPassFormatRows[i].key==key){gPassFormatRows[i].n++;goto done;}
  if(gPassFormatCount<32){gPassFormatRows[gPassFormatCount].key=key;gPassFormatRows[gPassFormatCount].n=1;gPassFormatCount++;}
 }
done:
 if(prof) tCpuProfNoteFmtNs+=(cpuProfNowNs()-t0);
}
// drawStatsOn() folded into unified hotDiagBits() / drawStatsOn() (M4.8 R2-4).
enum : uint32_t {kDSPipeline=1,kDSBuffer=2,kDSOffset=4,kDSBytes=8,kDSTexture=16,kDSSampler=32,kDSDepth=64,kDSViewport=128,kDSOther=256,kDSFirst=512};
struct DrawStateNote {std::unordered_map<uint32_t,std::pair<uintptr_t,uint64_t>> bound;uint32_t changed=kDSFirst;};
static std::atomic<uint64_t> gDSMasks[1024],gDSDraws,gDSRebinds;
static uint64_t hashBytes(const void *bytes,size_t length) {return bytes?hashSource((const uint8_t *)bytes,length)^length:0;}
static void writeDrawStats() {
 static std::mutex lock;std::lock_guard<std::mutex> guard(lock);
 std::vector<std::pair<uint64_t,uint32_t>> masks;
 for(uint32_t m=0;m<1024;m++)if(uint64_t n=gDSMasks[m].load())masks.push_back({n,m});
 std::sort(masks.rbegin(),masks.rend());
 NSString *path=[NSTemporaryDirectory() stringByAppendingPathComponent:[NSString stringWithFormat:@"ngpu-draw-stats-%s.txt",getprogname()]];
 FILE *f=fopen(path.fileSystemRepresentation,"w");if(!f)return;
 const uint64_t draws=gDSDraws.load();
 fprintf(f,"draws %llu, setters binding what was bound %llu\n",(unsigned long long)draws,(unsigned long long)gDSRebinds.load());
 static const char *const kinds[]={"pipeline","buffer","offset","bytes","texture","sampler","depth","viewport","other","first"};
 for(auto &[n,m]:masks) {
  std::string what;for(int k=0;k<10;k++)if(m&(1u<<k)){if(!what.empty())what+="+";what+=kinds[k];}
  fprintf(f,"%6.2f%% %llu %s\n",100.0*n/draws,(unsigned long long)n,what.empty()?"(nothing)":what.c_str());
 }
 fclose(f);
}
static uint64_t encodeCommandOf(id object) {
 if([object isKindOfClass:[NBCommandBuffer class]])return ((NBCommandBuffer *)object)->traceNumber;
 if([object isKindOfClass:[NBEncoder class]])return ((NBEncoder *)object).commandBuffer->traceNumber;
 return 0;
}
static inline void nbEncoderCleanup(__unsafe_unretained NBEncoder *e) {
 DetailSpan timing(16,(uintptr_t)e->_handle);
 if(e->_handle){nmb_encoder_discard(e->_handle);e->_handle=nullptr;}
 if(e->_resolveCopies){delete e->_resolveCopies;e->_resolveCopies=nullptr;}
 if(e->_drawNote){delete e->_drawNote;e->_drawNote=nullptr;}
}
@implementation NBEncoder
- (void)dealloc {nbEncoderCleanup(self);}
// A setter of `kind` at `key` (UINT32_MAX: one not compared) binding `object` with `value`, for the draw-stats tally.
- (void)noteState:(uint32_t)kind key:(uint32_t)key object:(const void *)object value:(uint64_t)value {
 if(!_drawNote)_drawNote=new DrawStateNote;
 if(key!=UINT32_MAX) {
  auto &slot=_drawNote->bound[kind<<16|key];
  if(slot.first==(uintptr_t)object && slot.second==value){gDSRebinds++;return;}
  slot={(uintptr_t)object,value};
 }
 _drawNote->changed|=kind;
}
- (void)noteDraw {
 if(!_drawNote)_drawNote=new DrawStateNote;
 gDSMasks[_drawNote->changed&1023]++;_drawNote->changed=0;
 if(++gDSDraws%2000==0)writeDrawStats();
}
- (bool)check:(bool)ok what:(const char *)what {
 if(!ok)[_commandBuffer refuse:[NSString stringWithFormat:@"%s: %@",what,lastError()]];
 return ok;
}
- (BOOL)holdIndirectResource:(id<MTLResource>)resource {
 if(self.commandBuffer.committed){[self.commandBuffer refuse:@"resource declaration after commit"];return NO;}
 if(![(id)resource isKindOfClass:[NBBuffer class]] && ![(id)resource isKindOfClass:[NBTexture class]]) {
  [self.commandBuffer refuse:@"foreign or nil indirect resource"];return NO;
 }
 [self.commandBuffer own:resource];
 if([(id)resource isKindOfClass:[NBTexture class]]) {
  NBTexture *nt=(NBTexture *)resource;
  if(nt.surface) {
   [self.commandBuffer.surfaces addObject:resource];
   syncSurfaceSeed(self,nt);
  }
 }
 return YES;
}
- (void)declareResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages {
 if(![self holdIndirectResource:resource])return;
 if((usage&MTLResourceUsageWrite) && [(id)resource isKindOfClass:[NBTexture class]])
  [self.commandBuffer noteSurfaceWrite:(NBTexture *)resource];
 NBBuffer *buffer=[(id)resource isKindOfClass:[NBBuffer class]]?(NBBuffer *)resource:nil;
 NBTexture *texture=[(id)resource isKindOfClass:[NBTexture class]]?(NBTexture *)resource:nil;
 ENCODE([self check:nmb_encoder_use_resource(self.handle,buffer.handle,texture.handle,usage,stages) what:"useResource"]);
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage {
 [self declareResource:resource usage:usage stages:0];
}
- (void)useResources:(const id<MTLResource> __unsafe_unretained [])resources count:(NSUInteger)count usage:(MTLResourceUsage)usage {
 [self useResources:resources count:count usage:usage stages:0];
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages {
 [self declareResource:resource usage:usage stages:stages];
}
- (void)useResources:(const id<MTLResource> __unsafe_unretained [])resources count:(NSUInteger)count
               usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages {
 if(count && !resources){[self.commandBuffer refuse:@"nil resource array"];return;}
 for(NSUInteger i=0;i<count;++i)[self declareResource:resources[i] usage:usage stages:stages];
}
- (void)useHeap:(id<MTLHeap>)heap {[self useHeap:heap stages:0];}
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained [])heaps count:(NSUInteger)count {[self useHeaps:heaps count:count stages:0];}
- (void)useHeap:(id<MTLHeap>)heap stages:(MTLRenderStages)stages {
 if(self.commandBuffer.committed){[self.commandBuffer refuse:@"heap declaration after commit"];return;}
 if(![(id)heap isKindOfClass:[NBHeap class]]){[self.commandBuffer refuse:@"foreign or nil heap"];return;}
 [self.commandBuffer own:heap];
 ENCODE([self check:nmb_encoder_use_heap(self.handle,self.commandBuffer.handle,[(NBHeap *)heap handle],stages) what:"useHeap"]);
}
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained [])heaps count:(NSUInteger)count stages:(MTLRenderStages)stages {
 if(count && !heaps){[self.commandBuffer refuse:@"nil heap array"];return;}
 for(NSUInteger i=0;i<count;++i)[self useHeap:heaps[i] stages:stages];
}
- (void)barrierAfter:(MTLRenderStages)after before:(MTLRenderStages)before {
 ENCODE([self check:nmb_encoder_memory_barrier(self.handle,after,before) what:"memoryBarrier"]);
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {[self memoryBarrierWithScope:scope afterStages:0 beforeStages:0];}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope afterStages:(MTLRenderStages)after beforeStages:(MTLRenderStages)before {
 static constexpr MTLBarrierScope kRenderTargetsScope=static_cast<MTLBarrierScope>(1u<<2);
 if(scope&~(MTLBarrierScopeBuffers|MTLBarrierScopeTextures|kRenderTargetsScope)) {
  [self.commandBuffer refuse:@"invalid barrier scope"];return;
 }
 [self barrierAfter:after before:before];
}
- (void)memoryBarrierWithResources:(const id<MTLResource> __unsafe_unretained [])resources count:(NSUInteger)count {
 [self memoryBarrierWithResources:resources count:count afterStages:0 beforeStages:0];
}
- (void)memoryBarrierWithResources:(const id<MTLResource> __unsafe_unretained [])resources count:(NSUInteger)count
                      afterStages:(MTLRenderStages)after beforeStages:(MTLRenderStages)before {
 if(count && !resources){[self.commandBuffer refuse:@"nil barrier resource array"];return;}
 for(NSUInteger i=0;i<count;++i)if(![self holdIndirectResource:resources[i]])return;
 [self barrierAfter:after before:before];
}
- (void)endEncoding {
 MetalTimeScope mtlScope;
 if(self.label.length)for(NSMutableDictionary *entry in _dumpEntries)entry[@"encoder"]=self.label;
 if(_dumpDraws)dumpLine(_commandBuffer,[NSString stringWithFormat:@"pass %u: %u draws %@",_commandBuffer.dumpPasses,_dumpDraws,self.label?:@""]);
 if(_dumpRuns.count>1 || _dumpDraws>6)for(NSArray *run in _dumpRuns)
  dumpLine(_commandBuffer,[NSString stringWithFormat:@"pass %u run: draws %@..%lu | %@ | depth %@",_commandBuffer.dumpPasses,run[2],
                           (unsigned long)([run[2] unsignedIntegerValue]+[run[3] unsignedIntegerValue]-1),run[0],run[1]]);
 __unsafe_unretained NBEncoder *enc=self;
 encodeLaterPinned(enc,[enc]{
  NmbEncoder *handle=enc->_handle;enc->_handle=nullptr;
  if(!handle){[enc->_commandBuffer refuse:@"endEncoding twice"];return;}
  if(__builtin_expect(!nmb_encoder_end(handle),0)){[enc check:false what:"endEncoding"];return;}
  if(__builtin_expect(enc->_resolveCopies && !enc->_resolveCopies->empty(),0)) {
   bool anyActive=false;
   for(const auto &c:*enc->_resolveCopies)if(c.active){anyActive=true;break;}
   if(anyActive) {
    NmbEncoder *blit=nmb_blit_encoder_new(enc->_commandBuffer.handle);
    if(!blit){[enc check:false what:"single-sample resolve"];delete enc->_resolveCopies;enc->_resolveCopies=nullptr;return;}
    for(const auto &c:*enc->_resolveCopies)
     if(c.active)
      encCheck(enc,nmb_blit_copy_texture(blit,c.source,c.sourceSlice,c.sourceLevel,c.sourceOrigin.data(),c.size.data(),
        c.destination,c.destinationSlice,c.destinationLevel,c.destinationOrigin.data()),"single-sample resolve");
    encCheck(enc,nmb_encoder_end(blit),"single-sample resolve end");
   }
   delete enc->_resolveCopies;enc->_resolveCopies=nullptr;
  }
 },__func__,__LINE__,diagOn()?encodeCommandOf(self):0);
}
- (void)insertDebugSignpost:(NSString *)s {(void)s;}
- (void)pushDebugGroup:(NSString *)s {(void)s;}
- (void)popDebugGroup {}
// NATIVE_METAL_DUMP_CB: what a stage has bound at an index, for the draws' lines.
- (void)dumpBind:(id)what index:(NSUInteger)index stage:(uint32_t)stage {
 if(!dumpMaybe(_commandBuffer))return;
 if(!_dumpBound)_dumpBound=[NSMutableDictionary dictionary];
 _dumpBound[@(stage<<8|(uint32_t)index)]=what?:[NSNull null];
}
// NATIVE_METAL_DUMP_CB: the first 6 draws of each pass, with the pipeline, the depth/stencil state and every bound buffer's first words.
// A caller builds a dump's text only under dumpMaybe(): without NATIVE_METAL_DUMP_CB the text was made and thrown away on every call
// (a setScissorRect: was a fifth of GFXBench's Driver Overhead 2 thread, and every drawPrimitives: formatted its line).
- (void)dumpDraw:(NSString *)what {
 if(!dumpMaybe(_commandBuffer))return;
 // Runs of draws with one pipeline and depth state, every draw counted: a pass's structure (geometry, then light volumes, ...).
 NSString *pipeline=[_dumpPipeline dumpInfo]?:@"no pipeline",*depth=_dumpDepth?[_dumpDepth dumpInfo]:@"none";
 NSMutableArray *last=_dumpRuns.lastObject;
 if(last && [last[0] isEqualToString:pipeline] && [last[1] isEqualToString:depth])last[3]=@([last[3] unsignedIntegerValue]+1);
 else if(_dumpRuns.count<200) {
  if(!_dumpRuns)_dumpRuns=[NSMutableArray array];
  [_dumpRuns addObject:[NSMutableArray arrayWithObjects:pipeline,depth,@(_dumpDraws+1),@1,nil]];
 }
 if(!dumpShown(++_dumpDraws) && !dumpMatched(pipeline))return;
 dumpLine(_commandBuffer,[NSString stringWithFormat:@"pass %u draw %u: %@ | %@ | depth %@",_commandBuffer.dumpPasses,_dumpDraws,what,
                          [_dumpPipeline dumpInfo]?:@"no pipeline",_dumpDepth?[_dumpDepth dumpInfo]:@"none"]);
 for(NSNumber *key in [_dumpBound.allKeys sortedArrayUsingSelector:@selector(compare:)]) {
  const uint32_t k=key.unsignedIntValue;id value=_dumpBound[key];
  // Key stage << 8 | index: stages 0-2 buffers and bytes, 4-6 textures, 8-10 samplers (compute, vertex, fragment).
  const uint32_t stage=(k>>8)&3,kind=(k>>8)>>2;
  NSString *where=[NSString stringWithFormat:@"  %s %s %u",stage==1?"vertex":stage==2?"fragment":"kernel",kind==1?"texture":kind==2?"sampler":"",
                   k&0xff];
  if(kind==1 && [value isKindOfClass:[NBTexture class]]) {
   NBTexture *t=value;const NmbTextureDescriptor d=t.descriptor;
   dumpLine(_commandBuffer,[NSString stringWithFormat:@"%@: type %llu f%llu %llux%llux%llu array %llu mips %llu%@",where,(unsigned long long)d.type,
                            (unsigned long long)d.format,(unsigned long long)d.width,(unsigned long long)d.height,(unsigned long long)d.depth,
                            (unsigned long long)d.array_length,(unsigned long long)d.levels,t.label.length?[@" " stringByAppendingString:t.label]:@""]);
  } else if(kind==2 && [value isKindOfClass:[NBSampler class]]) {
   const NmbSamplerDescriptor d=[(NBSampler *)value descriptor];
   dumpLine(_commandBuffer,[NSString stringWithFormat:@"%@: min %llu mag %llu mip %llu address %llu,%llu,%llu compare %llu lod %g..%g",where,
                            (unsigned long long)d.min_filter,(unsigned long long)d.mag_filter,(unsigned long long)d.mip_filter,
                            (unsigned long long)d.s_address,(unsigned long long)d.t_address,(unsigned long long)d.r_address,
                            (unsigned long long)d.compare,d.lod_min,d.lod_max]);
  } else if([value isKindOfClass:[NSData class]]) {
   NSData *data=value;
   dumpLine(_commandBuffer,[NSString stringWithFormat:@"%@ bytes %lu:%@",where,(unsigned long)data.length,dumpWords((const uint8_t *)data.bytes,data.length)]);
  } else if([value isKindOfClass:[NSArray class]]) {
   id<MTLBuffer> buffer=value[0];const NSUInteger offset=[value[1] unsignedIntegerValue];const uint8_t *contents=(const uint8_t *)buffer.contents;
   dumpLine(_commandBuffer,[NSString stringWithFormat:@"%@ buffer %lu+%lu%@:%@",where,(unsigned long)buffer.length,(unsigned long)offset,
                            buffer.label.length?[@" " stringByAppendingString:buffer.label]:@"",
                            contents && offset<buffer.length?dumpWords(contents+offset,buffer.length-offset):@" not CPU-visible"]);
  } else dumpLine(_commandBuffer,[where stringByAppendingString:@" nil"]);
 }
}
// Stage 0 compute, 1 vertex, 2 fragment (the bridge's numbering).
- (void)buffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset index:(NSUInteger)index stage:(uint32_t)stage {
 MetalTimeScope mtlScope;
 if(buffer && ![(id)buffer isKindOfClass:[NBBuffer class]]){[_commandBuffer refuse:@"foreign buffer"];return;}
 if(buffer)[_commandBuffer own:buffer];
 if(drawStatsOn())[self noteState:kDSBuffer key:stage<<8|(uint32_t)index object:(__bridge const void *)buffer value:offset];
 if(dumpMaybe(_commandBuffer))[self dumpBind:buffer?@[buffer,@(offset)]:nil index:index stage:stage];
 __unsafe_unretained NBEncoder *enc=self;
 NmbBuffer *bHandle=buffer?((NBBuffer *)buffer).handle:nullptr;
 const uint32_t idx=(uint32_t)index;
 encodeLaterPinned(enc,[enc,stage,bHandle,offset,idx]{
  encCheck(enc,nmb_encoder_set_buffer(enc->_handle,stage,bHandle,offset,idx),"setBuffer");
 },__func__,__LINE__,diagOn()?encodeCommandOf(self):0);
}
- (void)texture:(id<MTLTexture>)texture index:(NSUInteger)index stage:(uint32_t)stage {
 MetalTimeScope mtlScope;
 if(texture && ![(id)texture isKindOfClass:[NBTexture class]]){[_commandBuffer refuse:@"foreign texture"];return;}
 if(drawStatsOn())[self noteState:kDSTexture key:stage<<8|(uint32_t)index object:(__bridge const void *)texture value:0];
 static const bool captureInputs=getenv("NATIVE_METAL_DUMP_INPUTS")!=nullptr;
 const bool captureInput=stage==2 && captureInputs;
 if(texture && ((stage==0 && (texture.usage&MTLTextureUsageShaderWrite)) || captureInput) && dumpMaybe(_commandBuffer)) {
  if(!_dumpEntries)_dumpEntries=[NSMutableArray array];
  if(!_commandBuffer.dumpTargets)_commandBuffer.dumpTargets=[NSMutableArray array];
  const NSUInteger before=_commandBuffer.dumpTargets.count;
  dumpNote(_commandBuffer,_commandBuffer.dumpTargets,texture,0,0,
           captureInput?[NSString stringWithFormat:@"pass %u input texture %lu",_commandBuffer.dumpPasses,(unsigned long)index]:
                        [NSString stringWithFormat:@"kernel %u texture %lu",_commandBuffer.dumpKernels,(unsigned long)index]);
  if(_commandBuffer.dumpTargets.count>before)[_dumpEntries addObject:_commandBuffer.dumpTargets.lastObject];
 }
 NmbTexture *tHandle=nullptr;
 bool sendSeed=false;
 uint32_t newSeed=0;
 if(texture){
  NBTexture *nt=(NBTexture *)texture;
  tHandle=nt.handle;
  [_commandBuffer own:texture];
  if(texture.usage==MTLTextureUsageUnknown || (texture.usage&MTLTextureUsageShaderWrite))
   [_commandBuffer noteSurfaceWrite:nt];
  if(IOSurfaceRef surf=nt.surface) {
   [_commandBuffer.surfaces addObject:texture];
   const uint32_t seed=IOSurfaceGetSeed(surf);
   if(!nt.hasSurfaceSeed || nt.lastSurfaceSeed!=seed) {
    nt.hasSurfaceSeed=YES;nt.lastSurfaceSeed=seed;
    sendSeed=true;newSeed=seed;
   }
  }
  if(gWatchSources)[_commandBuffer watchTexture:nt];
 }
 if(dumpMaybe(_commandBuffer))[self dumpBind:texture index:index stage:stage+4];
 __unsafe_unretained NBEncoder *enc=self;
 const uint32_t idx=(uint32_t)index;
 encodeLaterPinned(enc,[enc,stage,tHandle,idx,sendSeed,newSeed]{
  if(__builtin_expect(sendSeed,0))nmb_texture_set_surface_seed(tHandle,newSeed);
  encCheck(enc,nmb_encoder_set_texture(enc->_handle,stage,tHandle,idx),"setTexture");
 },__func__,__LINE__,diagOn()?encodeCommandOf(self):0);
}
- (void)sampler:(id<MTLSamplerState>)sampler index:(NSUInteger)index stage:(uint32_t)stage {
 MetalTimeScope mtlScope;
 if(sampler && ![(id)sampler isKindOfClass:[NBSampler class]]){[_commandBuffer refuse:@"foreign sampler"];return;}
 if(sampler)[_commandBuffer own:sampler];
 if(dumpMaybe(_commandBuffer))[self dumpBind:sampler index:index stage:stage+8];
 if(drawStatsOn())[self noteState:kDSSampler key:stage<<8|(uint32_t)index object:(__bridge const void *)sampler value:0];
 __unsafe_unretained NBEncoder *enc=self;
 NmbSampler *sHandle=sampler?((NBSampler *)sampler).handle:nullptr;
 const uint32_t idx=(uint32_t)index;
 encodeLaterPinned(enc,[enc,stage,sHandle,idx]{
  encCheck(enc,nmb_encoder_set_sampler(enc->_handle,stage,sHandle,idx),"setSamplerState");
 },__func__,__LINE__,diagOn()?encodeCommandOf(self):0);
}
- (void)sampler:(id<MTLSamplerState>)sampler lodMin:(float)lodMin max:(float)lodMax index:(NSUInteger)index stage:(uint32_t)stage {
 if(sampler && ![(id)sampler isKindOfClass:[NBSampler class]]){[_commandBuffer refuse:@"foreign sampler"];return;}
 NBSampler *clamped=sampler?[(NBSampler *)sampler withLodMin:lodMin max:lodMax]:nil;
 if(sampler && !clamped){[_commandBuffer refuse:@"sampler with LOD clamps refused"];return;}
 [self sampler:(id<MTLSamplerState>)clamped index:index stage:stage];
}
- (void)bytes:(const void *)bytes length:(NSUInteger)length index:(NSUInteger)index stage:(uint32_t)stage {
 MetalTimeScope mtlScope;
 if(dumpMaybe(_commandBuffer))[self dumpBind:[NSData dataWithBytes:bytes length:length] index:index stage:stage];
 if(drawStatsOn())[self noteState:kDSBytes key:stage<<8|(uint32_t)index object:nullptr value:hashBytes(bytes,length)];
 const uint32_t idx=(uint32_t)index;
 if(!gEncodeThread || onEncodeQueue()){encCheck(self,nmb_encoder_set_bytes(_handle,stage,bytes,length,idx),"setBytes");return;}
 if(__builtin_expect(!diagOn(),1)) {
  EncodeBatch *b=ensureBatch();
  b->pin(self);
  const void *copied=b->allocData(bytes,length);
  __unsafe_unretained NBEncoder *enc=self;
  b->add([enc,stage,copied,length,idx]{
   encCheck(enc,nmb_encoder_set_bytes(enc->_handle,stage,copied,length,idx),"setBytes");
  });
  if(b->count>=128)encodeFlush();
  return;
 }
 const std::vector<uint8_t> copy((const uint8_t *)bytes,(const uint8_t *)bytes+(bytes?length:0));
 ENCODE([self check:nmb_encoder_set_bytes(self->_handle,stage,copy.empty()?nullptr:copy.data(),length,idx) what:"setBytes"]);
}
- (void)fence:(id<MTLFence>)fence stages:(uint64_t)stages update:(bool)update {
 if(![(id)fence isKindOfClass:[NBFence class]]){[_commandBuffer refuse:@"foreign fence"];return;}
 ENCODE(NmbFence *handle=[(NBFence *)fence handle];
        [self check:update?nmb_encoder_update_fence(self->_handle,handle,stages):nmb_encoder_wait_fence(self->_handle,handle,stages)
               what:update?"updateFence":"waitForFence"]);
}
- (void)updateFence:(id<MTLFence>)fence {[self fence:fence stages:0 update:true];}
- (void)waitForFence:(id<MTLFence>)fence {[self fence:fence stages:0 update:false];}
- (void)offset:(NSUInteger)offset index:(NSUInteger)index stage:(uint32_t)stage {
 MetalTimeScope mtlScope;
 if(__builtin_expect(_dumpBound!=nil,0)) {
  id bound=_dumpBound[@(stage<<8|(uint32_t)index)];
  if([bound isKindOfClass:[NSArray class]])[self dumpBind:@[bound[0],@(offset)] index:index stage:stage];
 }
 if(drawStatsOn())[self noteState:kDSOffset key:stage<<8|(uint32_t)index object:nullptr value:offset];
 __unsafe_unretained NBEncoder *enc=self;
 const uint32_t idx=(uint32_t)index;
 encodeLaterPinned(enc,[enc,stage,offset,idx]{
  encCheck(enc,nmb_encoder_set_buffer_offset(enc->_handle,stage,offset,idx),"setBufferOffset");
 },__func__,__LINE__,diagOn()?encodeCommandOf(self):0);
}
@end

@interface NBComputeEncoder : NBEncoder
@property(nonatomic) MTLDispatchType dispatch;
@end
@implementation NBComputeEncoder
- (MTLDispatchType)dispatchType {return self.dispatch;}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
 if(![(id)state isKindOfClass:[NBComputePipeline class]]){[self.commandBuffer refuse:@"foreign compute pipeline"];return;}
 [self.commandBuffer own:state];
 ENCODE([self check:nmb_compute_set_pipeline(self.handle,[(NBComputePipeline *)state handle]) what:"setComputePipelineState"]);
}
- (void)setBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {[self buffer:b offset:o index:i stage:0];}
- (void)setBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i {[self offset:o index:i stage:0];}
- (void)setBuffers:(const id<MTLBuffer> __unsafe_unretained [])b offsets:(const NSUInteger [])o withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self buffer:b[k] offset:o[k] index:r.location+k stage:0];
}
- (void)setBytes:(const void *)p length:(NSUInteger)n atIndex:(NSUInteger)i {[self bytes:p length:n index:i stage:0];}
- (void)setTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i {[self texture:t index:i stage:0];}
- (void)setTextures:(const id<MTLTexture> __unsafe_unretained [])t withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self texture:t[k] index:r.location+k stage:0];
}
- (void)setSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i {[self sampler:s index:i stage:0];}
- (void)setSamplerState:(id<MTLSamplerState>)s lodMinClamp:(float)a lodMaxClamp:(float)b atIndex:(NSUInteger)i {[self sampler:s lodMin:a max:b index:i stage:0];}
- (void)setSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])s withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self sampler:s[k] index:r.location+k stage:0];
}
- (void)setSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])s lodMinClamps:(const float [])a lodMaxClamps:(const float [])b withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self sampler:s[k] lodMin:a[k] max:b[k] index:r.location+k stage:0];
}
- (void)setThreadgroupMemoryLength:(NSUInteger)n atIndex:(NSUInteger)i {
 ENCODE([self check:nmb_compute_set_threadgroup_memory(self.handle,(uint32_t)n,(uint32_t)i) what:"setThreadgroupMemoryLength"]);
}
- (void)dispatch:(MTLSize)size group:(MTLSize)group threads:(bool)threads {
 gDispatches++;self.commandBuffer->encodedWork.dispatches++;
 const std::array<uint64_t,3> s={size.width,size.height,size.depth},g={group.width,group.height,group.depth};
 ENCODE([self check:nmb_compute_dispatch(self.handle,s.data(),g.data(),threads) what:"dispatch"]);
}
- (void)dispatchThreads:(MTLSize)t threadsPerThreadgroup:(MTLSize)g {[self dispatch:t group:g threads:true];}
- (void)dispatchThreadgroups:(MTLSize)t threadsPerThreadgroup:(MTLSize)g {[self dispatch:t group:g threads:false];}
- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buffer indirectBufferOffset:(NSUInteger)offset threadsPerThreadgroup:(MTLSize)group {
 if(![(id)buffer isKindOfClass:[NBBuffer class]]){[self.commandBuffer refuse:@"foreign indirect buffer"];return;}
 [self.commandBuffer own:buffer];
 gDispatches++;self.commandBuffer->encodedWork.dispatches++;
 const std::array<uint64_t,3> g={group.width,group.height,group.depth};
 ENCODE([self check:nmb_compute_dispatch_indirect(self.handle,[(NBBuffer *)buffer handle],offset,g.data()) what:"indirect dispatch"]);
}
@end

static inline bool feDedupEnabled() {
 static int cached=-1;
 int val=__atomic_load_n(&cached,__ATOMIC_RELAXED);
 if(val<0) {
  const char *v=getenv("METAL2VULKAN_FE_DEDUP");
  val=(v && strcmp(v,"0")==0)?0:1;
  __atomic_store_n(&cached,val,__ATOMIC_RELAXED);
 }
 return val!=0;
}

@interface NBRenderEncoder : NBEncoder {
 @public
 // The pass's target size, its current scissor (x0, y0, x1, y1; the whole target until set) and the bounding box of the scissors its
 // draws ran under (empty until a draw), for the SA row.
 uint32_t _targetW,_targetH,_scissor[4],_drawn[4];
 uint32_t _tileW,_tileH;   // the pass's tile size (tileWidth, tileHeight)
 // OPT-FE Tier 1: native raster state (zero-init matches MTLCullModeNone=0,
 // MTLWindingClockwise=0, MTLTriangleFillModeFill=0) and per-encoder state dedup cache.
 uint64_t _cullMode,_frontFacingWinding,_triangleFillMode,_depthClipMode;
 uint64_t _lastViewport1[6];
 uint64_t _lastScissor1[4];
 const void *_lastPipeline;
 const void *_lastDepthStencil;
 bool _hasViewport1,_hasScissor1,_hasPipeline,_hasDepthStencil;
}
@property(nonatomic) uint64_t passKey;   // colour 0 format | load << 16 | surface << 18 | big << 19
@end
@implementation NBRenderEncoder
- (void)noteDrawArea {
 if(!_targetW)return;
 if(_drawn[2]<=_drawn[0] || _drawn[3]<=_drawn[1]){memcpy(_drawn,_scissor,sizeof _drawn);return;}
 _drawn[0]=std::min(_drawn[0],_scissor[0]);_drawn[1]=std::min(_drawn[1],_scissor[1]);
 _drawn[2]=std::max(_drawn[2],_scissor[2]);_drawn[3]=std::max(_drawn[3],_scissor[3]);
}
- (void)noteScissor:(const MTLScissorRect *)r count:(NSUInteger)count {
 if(!_targetW)return;
 uint32_t box[4]={UINT32_MAX,UINT32_MAX,0,0};
 for(NSUInteger i=0;i<count;i++) {
  const uint64_t x1=std::min<uint64_t>(r[i].x+r[i].width,_targetW),y1=std::min<uint64_t>(r[i].y+r[i].height,_targetH);
  box[0]=std::min<uint32_t>(box[0],(uint32_t)std::min<uint64_t>(r[i].x,_targetW));box[1]=std::min<uint32_t>(box[1],(uint32_t)std::min<uint64_t>(r[i].y,_targetH));
  box[2]=std::max<uint32_t>(box[2],(uint32_t)x1);box[3]=std::max<uint32_t>(box[3],(uint32_t)y1);
 }
 memcpy(_scissor,box,sizeof _scissor);
}
- (void)endEncoding {
 if(_targetW) {
  const uint64_t target=(uint64_t)_targetW*_targetH;
  const uint64_t drawn=_drawn[2]>_drawn[0] && _drawn[3]>_drawn[1]?(uint64_t)(_drawn[2]-_drawn[0])*(_drawn[3]-_drawn[1]):0;
  gBigPassesEnded++;gBigPassTargetPixels+=target;gBigPassScissorPixels+=drawn;
  if(!drawn)gBigPassesEmpty++;else if(drawn*10>=target*9)gBigPassesWhole++;
  _targetW=0;
 }
 [super endEncoding];
 if(dumpAtPassEnd() && dumpMaybe(self.commandBuffer))dumpPassSnapshot(self.commandBuffer,self.dumpEntries);
}
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)state {
 MetalTimeScope mtlScope;
 if(![(id)state isKindOfClass:[NBRenderPipeline class]]){[self.commandBuffer refuse:@"foreign render pipeline"];return;}
 if(dumpRange().first)self.dumpPipeline=state;
 if(drawStatsOn())[self noteState:kDSPipeline key:0 object:(__bridge const void *)state value:0];
 const void *ptr=(__bridge const void *)state;
 if(feDedupEnabled() && _hasPipeline && _lastPipeline==ptr)return;
 if(__builtin_expect(diagOn(),0))noteFormats(self.passKey|((uint64_t)((NBRenderPipeline *)state).stateFormat<<32));
 _hasPipeline=true;_lastPipeline=ptr;
 [self.commandBuffer own:state];
 __unsafe_unretained NBEncoder *enc=self;
 NmbRenderPipeline *pHandle=((NBRenderPipeline *)state).handle;
 encodeLaterPinned(enc,[enc,pHandle]{
  encCheck(enc,nmb_render_set_pipeline(enc->_handle,pHandle),"setRenderPipelineState");
 },__func__,__LINE__,diagOn()?encodeCommandOf(self):0);
}
- (void)setVertexBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {[self buffer:b offset:o index:i stage:1];}
- (void)setFragmentBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {[self buffer:b offset:o index:i stage:2];}
- (void)setVertexBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i {[self offset:o index:i stage:1];}
- (void)setFragmentBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i {[self offset:o index:i stage:2];}
- (void)setVertexBuffers:(const id<MTLBuffer> __unsafe_unretained [])b offsets:(const NSUInteger [])o withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self buffer:b[k] offset:o[k] index:r.location+k stage:1];
}
- (void)setFragmentBuffers:(const id<MTLBuffer> __unsafe_unretained [])b offsets:(const NSUInteger [])o withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self buffer:b[k] offset:o[k] index:r.location+k stage:2];
}
- (void)setVertexBytes:(const void *)p length:(NSUInteger)n atIndex:(NSUInteger)i {[self bytes:p length:n index:i stage:1];}
- (void)setFragmentBytes:(const void *)p length:(NSUInteger)n atIndex:(NSUInteger)i {[self bytes:p length:n index:i stage:2];}
- (void)setVertexTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i {[self texture:t index:i stage:1];}
- (void)setVertexTextures:(const id<MTLTexture> __unsafe_unretained [])t withRange:(NSRange)r {
 if(r.length && !t){[self.commandBuffer refuse:@"nil vertex texture array"];return;}
 for(NSUInteger k=0;k<r.length;k++)[self texture:t[k] index:r.location+k stage:1];
}
- (void)setFragmentTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i {[self texture:t index:i stage:2];}
- (void)setFragmentTextures:(const id<MTLTexture> __unsafe_unretained [])t withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self texture:t[k] index:r.location+k stage:2];
}
- (void)setVertexSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i {[self sampler:s index:i stage:1];}
- (void)setFragmentSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i {[self sampler:s index:i stage:2];}
- (void)setVertexSamplerState:(id<MTLSamplerState>)s lodMinClamp:(float)a lodMaxClamp:(float)b atIndex:(NSUInteger)i {[self sampler:s lodMin:a max:b index:i stage:1];}
- (void)setFragmentSamplerState:(id<MTLSamplerState>)s lodMinClamp:(float)a lodMaxClamp:(float)b atIndex:(NSUInteger)i {[self sampler:s lodMin:a max:b index:i stage:2];}
- (void)setVertexSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])s withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self sampler:s[k] index:r.location+k stage:1];
}
- (void)setFragmentSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])s withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self sampler:s[k] index:r.location+k stage:2];
}
- (void)setVertexSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])s lodMinClamps:(const float [])a lodMaxClamps:(const float [])b withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self sampler:s[k] lodMin:a[k] max:b[k] index:r.location+k stage:1];
}
- (void)setFragmentSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])s lodMinClamps:(const float [])a lodMaxClamps:(const float [])b withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self sampler:s[k] lodMin:a[k] max:b[k] index:r.location+k stage:2];
}
- (void)setDepthStencilState:(id<MTLDepthStencilState>)state {
 if(state && ![(id)state isKindOfClass:[NBDepthStencil class]]){[self.commandBuffer refuse:@"foreign depth/stencil state"];return;}
 if(dumpRange().first)self.dumpDepth=state;
 if(drawStatsOn())[self noteState:kDSDepth key:0 object:(__bridge const void *)state value:0];
 const void *ptr=(__bridge const void *)state;
 if(feDedupEnabled() && _hasDepthStencil && _lastDepthStencil==ptr)return;
 _hasDepthStencil=true;_lastDepthStencil=ptr;
 if(state)[self.commandBuffer own:state];
 __unsafe_unretained NBEncoder *enc=self;
 NmbDepthStencil *dHandle=state?((NBDepthStencil *)state).handle:nullptr;
 encodeLaterPinned(enc,[enc,dHandle]{
  encCheck(enc,nmb_render_set_depth_stencil(enc->_handle,dHandle),"setDepthStencilState");
 },__func__,__LINE__,diagOn()?encodeCommandOf(self):0);
}
- (void)setViewport:(MTLViewport)v {
 MetalTimeScope mtlScope;
 const std::array<double,6> values={v.originX,v.originY,v.width,v.height,v.znear,v.zfar};
 uint64_t bits[6];memcpy(bits,values.data(),sizeof bits);
 if(dumpMaybe(self.commandBuffer) && dumpShown(self.dumpDraws+1))dumpLine(self.commandBuffer,[NSString stringWithFormat:@"pass %u viewport %g,%g %gx%g depth %g..%g",self.commandBuffer.dumpPasses,
                                                 v.originX,v.originY,v.width,v.height,v.znear,v.zfar]);
 if(drawStatsOn())[self noteState:kDSViewport key:0 object:nullptr value:hashBytes(values.data(),sizeof values)];
 if(feDedupEnabled() && _hasViewport1 && memcmp(_lastViewport1,bits,sizeof bits)==0)return;
 memcpy(_lastViewport1,bits,sizeof bits);_hasViewport1=true;
 __unsafe_unretained NBEncoder *enc=self;
 encodeLaterPinned(enc,[enc,values]{
  encCheck(enc,nmb_render_set_viewport(enc->_handle,values.data()),"setViewport");
 },__func__,__LINE__,diagOn()?encodeCommandOf(self):0);
}
- (void)setViewports:(const MTLViewport *)v count:(NSUInteger)count {
 if(!v || !count || count>16){[self.commandBuffer refuse:@"invalid viewport array"];return;}
 if(count==1){[self setViewport:v[0]];return;}
 _hasViewport1=false;
 std::array<double,16*6> values{};
 for(NSUInteger i=0;i<count;i++) {
  double *dst=values.data()+i*6;
  dst[0]=v[i].originX;dst[1]=v[i].originY;dst[2]=v[i].width;dst[3]=v[i].height;dst[4]=v[i].znear;dst[5]=v[i].zfar;
 }
 ENCODE([self check:nmb_render_set_viewports(self.handle,values.data(),count) what:"setViewports"]);
}
- (void)setScissorRects:(const MTLScissorRect *)r count:(NSUInteger)count {
 if(!r || !count || count>16){[self.commandBuffer refuse:@"invalid scissor array"];return;}
 if(count==1){[self setScissorRect:r[0]];return;}
 _hasScissor1=false;
 [self noteScissor:r count:count];
 std::array<uint64_t,16*4> values{};
 for(NSUInteger i=0;i<count;i++) {
  uint64_t *dst=values.data()+i*4;
  dst[0]=r[i].x;dst[1]=r[i].y;dst[2]=r[i].width;dst[3]=r[i].height;
 }
 ENCODE([self check:nmb_render_set_scissors(self.handle,values.data(),count) what:"setScissorRects"]);
}
- (void)setScissorRect:(MTLScissorRect)r {
 MetalTimeScope mtlScope;
 const std::array<uint64_t,4> values={r.x,r.y,r.width,r.height};
 if(dumpMaybe(self.commandBuffer) && dumpShown(self.dumpDraws+1))dumpLine(self.commandBuffer,[NSString stringWithFormat:@"pass %u scissor %lu,%lu %lux%lu",self.commandBuffer.dumpPasses,
                                                 (unsigned long)r.x,(unsigned long)r.y,(unsigned long)r.width,(unsigned long)r.height]);
 if(drawStatsOn())[self noteState:kDSViewport key:1 object:nullptr value:hashBytes(values.data(),sizeof values)];
 if(feDedupEnabled() && _hasScissor1 && memcmp(_lastScissor1,values.data(),sizeof _lastScissor1)==0)return;
 [self noteScissor:&r count:1];
 memcpy(_lastScissor1,values.data(),sizeof _lastScissor1);_hasScissor1=true;
 __unsafe_unretained NBEncoder *enc=self;
 encodeLaterPinned(enc,[enc,values]{
  encCheck(enc,nmb_render_set_scissor(enc->_handle,values.data()),"setScissorRect");
 },__func__,__LINE__,diagOn()?encodeCommandOf(self):0);
}
// The runtime takes cull mode, winding and fill mode together; native ivars start zeroed matching Metal defaults.
- (void)raster {
 MetalTimeScope mtlScope;
 const uint64_t cull=_cullMode,winding=_frontFacingWinding,fill=_triangleFillMode;
 if(dumpMaybe(self.commandBuffer) && dumpShown(self.dumpDraws+1))dumpLine(self.commandBuffer,[NSString stringWithFormat:@"pass %u cull %llu winding %llu fill %llu",self.commandBuffer.dumpPasses,
                                                 cull,winding,fill]);
 if(drawStatsOn())[self noteState:kDSOther key:UINT32_MAX object:nullptr value:0];
 __unsafe_unretained NBEncoder *enc=self;
 encodeLaterPinned(enc,[enc,cull,winding,fill]{
  encCheck(enc,nmb_render_set_raster(enc->_handle,cull,winding,fill),"raster state");
 },__func__,__LINE__,diagOn()?encodeCommandOf(self):0);
}
- (void)setCullMode:(MTLCullMode)m {
 const uint64_t v=(uint64_t)m;
 if(feDedupEnabled() && v<=MTLCullModeBack && _cullMode==v && !drawStatsOn() && !dumpMaybe(self.commandBuffer))return;
 _cullMode=v;[self raster];
}
- (void)setFrontFacingWinding:(MTLWinding)w {
 const uint64_t v=(uint64_t)w;
 if(feDedupEnabled() && v<=MTLWindingCounterClockwise && _frontFacingWinding==v && !drawStatsOn() && !dumpMaybe(self.commandBuffer))return;
 _frontFacingWinding=v;[self raster];
}
- (void)setTriangleFillMode:(MTLTriangleFillMode)f {
 const uint64_t v=(uint64_t)f;
 if(feDedupEnabled() && v<=MTLTriangleFillModeLines && _triangleFillMode==v && !drawStatsOn() && !dumpMaybe(self.commandBuffer))return;
 _triangleFillMode=v;[self raster];
}
- (void)setDepthBias:(float)bias slopeScale:(float)slope clamp:(float)clamp {
 if(drawStatsOn())[self noteState:kDSOther key:UINT32_MAX object:nullptr value:0];ENCODE([self check:nmb_render_set_depth_bias(self.handle,bias,slope,clamp) what:"setDepthBias"]);
}
- (void)setLineWidth:(float)width {ENCODE([self check:nmb_render_set_line_width(self.handle,width) what:"setLineWidth"]);}
- (void)setDepthClipMode:(MTLDepthClipMode)mode {
 const uint64_t v=(uint64_t)mode;
 if(feDedupEnabled() && v<=MTLDepthClipModeClamp && _depthClipMode==v && !drawStatsOn() && !dumpMaybe(self.commandBuffer))return;
 _depthClipMode=v;
 if(drawStatsOn())[self noteState:kDSOther key:UINT32_MAX object:nullptr value:v];
 __unsafe_unretained NBRenderEncoder *enc=self;
 encodeLaterPinned(enc,[enc,v]{
  encCheck(enc,nmb_render_set_depth_clip_mode(enc->_handle,v),"setDepthClipMode");
 },__func__,__LINE__,diagOn()?encodeCommandOf(self):0);
}
static uint64_t updateSingleSampleStoreAction(__unsafe_unretained NBEncoder *enc,uint8_t slot,uint64_t action) {
 if(!singleSample() || !enc->_resolveCopies)return action;
 bool hasSlot=false;
 for(const auto &c:*enc->_resolveCopies)if(c.slot==slot){hasSlot=true;break;}
 if(!hasSlot)return action;
 const bool wantCopy=(action==MTLStoreActionMultisampleResolve || action==MTLStoreActionStoreAndMultisampleResolve || action==MTLStoreActionUnknown);
 for(auto &c:*enc->_resolveCopies)if(c.slot==slot)c.active=wantCopy;
 return wantCopy?(uint64_t)MTLStoreActionStore:action;
}
- (void)setColorStoreAction:(MTLStoreAction)action atIndex:(NSUInteger)index {
 const uint64_t rawAction=(uint64_t)action;
 const uint32_t slot=(uint32_t)index;
 __unsafe_unretained NBRenderEncoder *enc=self;
 encodeLaterPinned(enc,[enc,rawAction,slot]{
  const uint64_t runtimeAction=slot<8?updateSingleSampleStoreAction(enc,(uint8_t)slot,rawAction):rawAction;
  encCheck(enc,nmb_render_set_color_store_action(enc->_handle,runtimeAction,slot),"setColorStoreAction");
 },__func__,__LINE__,diagOn()?encodeCommandOf(self):0);
}
- (void)setDepthStoreAction:(MTLStoreAction)action {
 const uint64_t rawAction=(uint64_t)action;
 __unsafe_unretained NBRenderEncoder *enc=self;
 encodeLaterPinned(enc,[enc,rawAction]{
  const uint64_t runtimeAction=updateSingleSampleStoreAction(enc,8,rawAction);
  encCheck(enc,nmb_render_set_depth_store_action(enc->_handle,runtimeAction),"setDepthStoreAction");
 },__func__,__LINE__,diagOn()?encodeCommandOf(self):0);
}
- (void)setStencilStoreAction:(MTLStoreAction)action {
 const uint64_t rawAction=(uint64_t)action;
 __unsafe_unretained NBRenderEncoder *enc=self;
 encodeLaterPinned(enc,[enc,rawAction]{
  const uint64_t runtimeAction=updateSingleSampleStoreAction(enc,9,rawAction);
  encCheck(enc,nmb_render_set_stencil_store_action(enc->_handle,runtimeAction),"setStencilStoreAction");
 },__func__,__LINE__,diagOn()?encodeCommandOf(self):0);
}
- (void)setColorStoreActionOptions:(MTLStoreActionOptions)options atIndex:(NSUInteger)index {(void)options;(void)index;}
- (void)setDepthStoreActionOptions:(MTLStoreActionOptions)options {(void)options;}
- (void)setStencilStoreActionOptions:(MTLStoreActionOptions)options {(void)options;}
- (void)setVisibilityResultMode:(MTLVisibilityResultMode)mode offset:(NSUInteger)offset {
 ENCODE([self check:nmb_render_set_visibility_mode(self.handle,mode,offset) what:"setVisibilityResultMode"]);
}
- (void)setFragmentTexture:(id<MTLTexture>)t atTextureIndex:(NSUInteger)ti samplerState:(id<MTLSamplerState>)s atSamplerIndex:(NSUInteger)si {
 [self texture:t index:ti stage:2];[self sampler:s index:si stage:2];
}
// Tile shaders (a render pipeline state made from a tile descriptor, dispatched per tile of the pass) go to the runtime, which runs the
// tile function as a compute dispatch between two instances of the pass. The tile stage is stage 3 of the binders.
// The tile size is the pass descriptor's, or Metal's default for the pass's samples (32, and 16 at 4 samples); it is answered here
// because the runtime's encoder is made later, on the encoding thread.
- (NSUInteger)tileWidth {return _tileW;}
- (NSUInteger)tileHeight {return _tileH;}
- (void)setTileBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {[self buffer:b offset:o index:i stage:3];}
- (void)setTileBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i {[self offset:o index:i stage:3];}
- (void)setTileBuffers:(const id<MTLBuffer> __unsafe_unretained [])b offsets:(const NSUInteger [])o withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self buffer:b[k] offset:o[k] index:r.location+k stage:3];
}
- (void)setTileBytes:(const void *)p length:(NSUInteger)n atIndex:(NSUInteger)i {[self bytes:p length:n index:i stage:3];}
- (void)setTileTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i {[self texture:t index:i stage:3];}
- (void)setTileTextures:(const id<MTLTexture> __unsafe_unretained [])t withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self texture:t[k] index:r.location+k stage:3];
}
- (void)setTileSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i {[self sampler:s index:i stage:3];}
- (void)setTileSamplerState:(id<MTLSamplerState>)s lodMinClamp:(float)a lodMaxClamp:(float)b atIndex:(NSUInteger)i {[self sampler:s lodMin:a max:b index:i stage:3];}
- (void)setTileSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])s withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self sampler:s[k] index:r.location+k stage:3];
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length offset:(NSUInteger)offset atIndex:(NSUInteger)index {
 ENCODE([self check:nmb_render_set_threadgroup_memory_length(self.handle,length,offset,(uint32_t)index) what:"setThreadgroupMemoryLength"]);
}
- (void)dispatchThreadsPerTile:(MTLSize)size {
 const uint64_t threads[3]={size.width,size.height,size.depth};gTileDispatches++;
 ENCODE([self check:nmb_render_dispatch_threads_per_tile(self.handle,threads) what:"dispatchThreadsPerTile"]);
}
- (void)dispatchThreadsPerTile:(MTLSize)size inRegion:(MTLRegion)region {
 const uint64_t threads[3]={size.width,size.height,size.depth};
 const uint64_t words[6]={region.origin.x,region.origin.y,region.origin.z,region.size.width,region.size.height,region.size.depth};gTileDispatches++;
 ENCODE([self check:nmb_render_dispatch_threads_per_tile_in_region(self.handle,threads,words) what:"dispatchThreadsPerTile"]);
}
- (void)setStencilReferenceValue:(uint32_t)v {if(drawStatsOn())[self noteState:kDSOther key:UINT32_MAX object:nullptr value:0];ENCODE([self check:nmb_render_set_stencil_reference(self.handle,v,v) what:"setStencilReferenceValue"]);}
- (void)setStencilFrontReferenceValue:(uint32_t)f backReferenceValue:(uint32_t)b {
 if(drawStatsOn())[self noteState:kDSOther key:UINT32_MAX object:nullptr value:0];ENCODE([self check:nmb_render_set_stencil_reference(self.handle,f,b) what:"setStencilReferenceValues"]);
}
- (void)setBlendColorRed:(float)r green:(float)g blue:(float)b alpha:(float)a {
 const std::array<float,4> c={r,g,b,a};if(drawStatsOn())[self noteState:kDSOther key:UINT32_MAX object:nullptr value:0];ENCODE([self check:nmb_render_set_blend_color(self.handle,c.data()) what:"setBlendColor"]);
}
// NATIVE_METAL_SKIP_DRAWS=PASS:FIRST:LAST: every command buffer's render pass PASS (counted from 1) leaves out its draws FIRST..LAST
// (counted from 1), to find which draws make what a frame shows.
- (BOOL)skipDraw {
 struct Skip {unsigned pass,first,last;};
 static const Skip skip=[]{
  Skip s={};const char *v=getenv("NATIVE_METAL_SKIP_DRAWS");
  if(v && sscanf(v,"%u:%u:%u",&s.pass,&s.first,&s.last)!=3)s.pass=0;
  return s;
 }();
 const uint32_t index=++self.drawIndex;
 return skip.pass && self.commandBuffer.dumpPasses==skip.pass && index>=skip.first && index<=skip.last;
}
- (void)drawPrimitives:(MTLPrimitiveType)t vertexStart:(NSUInteger)s vertexCount:(NSUInteger)n instanceCount:(NSUInteger)i baseInstance:(NSUInteger)b {
 MetalTimeScope mtlScope;
 if([self skipDraw])return;
 gDraws++;self.commandBuffer->encodedWork.draws++;if(drawStatsOn())[self noteDraw];[self noteDrawArea];
 if(dumpMaybe(self.commandBuffer))[self dumpDraw:[NSString stringWithFormat:@"prim %lu start %lu count %lu instances %lu base %lu",(unsigned long)t,(unsigned long)s,(unsigned long)n,
                 (unsigned long)i,(unsigned long)b]];
 __unsafe_unretained NBEncoder *enc=self;
 const uint32_t su=(uint32_t)s,nu=(uint32_t)n,iu=(uint32_t)i,bu=(uint32_t)b;
 encodeLaterPinned(enc,[enc,t,su,nu,iu,bu]{
  encCheck(enc,nmb_render_draw(enc->_handle,t,su,nu,iu,bu),"drawPrimitives");
 },__func__,__LINE__,diagOn()?encodeCommandOf(self):0);
}
- (void)drawPrimitives:(MTLPrimitiveType)t vertexStart:(NSUInteger)s vertexCount:(NSUInteger)n instanceCount:(NSUInteger)i {
 [self drawPrimitives:t vertexStart:s vertexCount:n instanceCount:i baseInstance:0];
}
- (void)drawPrimitives:(MTLPrimitiveType)t vertexStart:(NSUInteger)s vertexCount:(NSUInteger)n {
 [self drawPrimitives:t vertexStart:s vertexCount:n instanceCount:1 baseInstance:0];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t indexCount:(NSUInteger)n indexType:(MTLIndexType)k indexBuffer:(id<MTLBuffer>)b indexBufferOffset:(NSUInteger)o
                instanceCount:(NSUInteger)i baseVertex:(NSInteger)v baseInstance:(NSUInteger)bi {
 MetalTimeScope mtlScope;
 if(![(id)b isKindOfClass:[NBBuffer class]]){[self.commandBuffer refuse:@"foreign index buffer"];return;}
 [self.commandBuffer own:b];
 if([self skipDraw])return;
 gDraws++;self.commandBuffer->encodedWork.draws++;if(drawStatsOn())[self noteDraw];[self noteDrawArea];
 if(dumpMaybe(self.commandBuffer)) {
  if(dumpShown(self.dumpDraws+1)) {
   const uint8_t *indices=(const uint8_t *)b.contents;const unsigned size=k==MTLIndexTypeUInt16?2:4;
   NSMutableString *first=[NSMutableString string];
   for(NSUInteger j=0;indices && j<4 && o+(j+1)*size<=b.length;j++) {
    uint32_t index=0;memcpy(&index,indices+o+j*size,size);[first appendFormat:@" %u",index];
   }
   [self dumpDraw:[NSString stringWithFormat:@"indexed prim %lu count %lu type %lu offset %lu of %lu (first%@) instances %lu baseVertex %ld base %lu",
                   (unsigned long)t,(unsigned long)n,(unsigned long)k,(unsigned long)o,(unsigned long)b.length,first.length?first:@" unseen",
                   (unsigned long)i,(long)v,(unsigned long)bi]];
  } else [self dumpDraw:@"indexed"];
 }
 __unsafe_unretained NBEncoder *enc=self;
 NmbBuffer *bHandle=((NBBuffer *)b).handle;
 const uint32_t nu=(uint32_t)n,iu=(uint32_t)i,biu=(uint32_t)bi;
 const int32_t vi=(int32_t)v;
 encodeLaterPinned(enc,[enc,t,nu,k,bHandle,o,iu,vi,biu]{
  encCheck(enc,nmb_render_draw_indexed(enc->_handle,t,nu,k,bHandle,o,iu,vi,biu),"drawIndexedPrimitives");
 },__func__,__LINE__,diagOn()?encodeCommandOf(self):0);
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t indexCount:(NSUInteger)n indexType:(MTLIndexType)k indexBuffer:(id<MTLBuffer>)b indexBufferOffset:(NSUInteger)o
                instanceCount:(NSUInteger)i {
 [self drawIndexedPrimitives:t indexCount:n indexType:k indexBuffer:b indexBufferOffset:o instanceCount:i baseVertex:0 baseInstance:0];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t indexCount:(NSUInteger)n indexType:(MTLIndexType)k indexBuffer:(id<MTLBuffer>)b indexBufferOffset:(NSUInteger)o {
 [self drawIndexedPrimitives:t indexCount:n indexType:k indexBuffer:b indexBufferOffset:o instanceCount:1 baseVertex:0 baseInstance:0];
}
- (void)drawPrimitives:(MTLPrimitiveType)t indirectBuffer:(id<MTLBuffer>)ib indirectBufferOffset:(NSUInteger)io {
 MetalTimeScope mtlScope;
 if(![(id)ib isKindOfClass:[NBBuffer class]]){[self.commandBuffer refuse:@"foreign indirect buffer"];return;}
 [self.commandBuffer own:ib];
 if([self skipDraw])return;
 gDraws++;self.commandBuffer->encodedWork.draws++;if(drawStatsOn())[self noteDraw];[self noteDrawArea];
 if(dumpMaybe(self.commandBuffer))[self dumpDraw:[NSString stringWithFormat:@"prim %lu indirect offset %lu",(unsigned long)t,(unsigned long)io]];
 __unsafe_unretained NBEncoder *enc=self;
 NmbBuffer *ibHandle=((NBBuffer *)ib).handle;
 encodeLaterPinned(enc,[enc,t,ibHandle,io]{
  encCheck(enc,nmb_render_draw_indirect(enc->_handle,t,ibHandle,io),"drawPrimitives:indirectBuffer:");
 },__func__,__LINE__,diagOn()?encodeCommandOf(self):0);
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t indexType:(MTLIndexType)k indexBuffer:(id<MTLBuffer>)b indexBufferOffset:(NSUInteger)o
               indirectBuffer:(id<MTLBuffer>)ib indirectBufferOffset:(NSUInteger)io {
 MetalTimeScope mtlScope;
 if(![(id)b isKindOfClass:[NBBuffer class]]){[self.commandBuffer refuse:@"foreign index buffer"];return;}
 if(![(id)ib isKindOfClass:[NBBuffer class]]){[self.commandBuffer refuse:@"foreign indirect buffer"];return;}
 [self.commandBuffer own:b];
 [self.commandBuffer own:ib];
 if([self skipDraw])return;
 gDraws++;self.commandBuffer->encodedWork.draws++;if(drawStatsOn())[self noteDraw];[self noteDrawArea];
 if(dumpMaybe(self.commandBuffer))[self dumpDraw:[NSString stringWithFormat:@"indexed prim %lu type %lu idxOff %lu indirectOff %lu",
                 (unsigned long)t,(unsigned long)k,(unsigned long)o,(unsigned long)io]];
 __unsafe_unretained NBEncoder *enc=self;
 NmbBuffer *bHandle=((NBBuffer *)b).handle,*ibHandle=((NBBuffer *)ib).handle;
 encodeLaterPinned(enc,[enc,t,k,bHandle,o,ibHandle,io]{
  encCheck(enc,nmb_render_draw_indexed_indirect(enc->_handle,t,k,bHandle,o,ibHandle,io),"drawIndexedPrimitives:indirectBuffer:");
 },__func__,__LINE__,diagOn()?encodeCommandOf(self):0);
}
- (void)textureBarrier {
 [self memoryBarrierWithScope:MTLBarrierScopeTextures afterStages:MTLRenderStageFragment beforeStages:MTLRenderStageFragment];
}
// ---- tessellation ----
// A buffer a patch draw reads, kept alive with the command buffer; NO (refused) for one this frontend did not make.
- (BOOL)own:(id<MTLBuffer>)b what:(NSString *)what {
 if(!b)return YES;
 if(![(id)b isKindOfClass:[NBBuffer class]]){[self.commandBuffer refuse:[@"foreign " stringByAppendingString:what]];return NO;}
 [self.commandBuffer own:b];return YES;
}
- (void)setTessellationFactorBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o instanceStride:(NSUInteger)stride {
 if(![self own:b what:@"tessellation factor buffer"])return;
 ENCODE([self check:nmb_render_set_tessellation_factor_buffer(self.handle,b?[(NBBuffer *)b handle]:nullptr,o,stride) what:"setTessellationFactorBuffer"]);
}
- (void)setTessellationFactorScale:(float)scale {
 ENCODE([self check:nmb_render_set_tessellation_factor_scale(self.handle,scale) what:"setTessellationFactorScale"]);
}
- (void)patches:(NSUInteger)points start:(NSUInteger)start count:(NSUInteger)count patchIndex:(id<MTLBuffer>)pi offset:(NSUInteger)po
          points:(id<MTLBuffer>)ci offset:(NSUInteger)co instances:(NSUInteger)instances base:(NSUInteger)base indirect:(id<MTLBuffer>)ib offset:(NSUInteger)io {
 if(![self own:pi what:@"patch index buffer"] || ![self own:ci what:@"control point index buffer"] || ![self own:ib what:@"indirect buffer"])return;
 if([self skipDraw])return;
 gDraws++;self.commandBuffer->encodedWork.draws++;if(drawStatsOn())[self noteDraw];[self noteDrawArea];
 if(dumpMaybe(self.commandBuffer))[self dumpDraw:[NSString stringWithFormat:@"patches %lu start %lu count %lu instances %lu base %lu%@",(unsigned long)points,(unsigned long)start,
                 (unsigned long)count,(unsigned long)instances,(unsigned long)base,ib?@" indirect":@""]];
 ENCODE([self check:nmb_render_draw_patches(self.handle,(uint32_t)points,(uint32_t)start,(uint32_t)count,pi?[(NBBuffer *)pi handle]:nullptr,po,
     ci?[(NBBuffer *)ci handle]:nullptr,co,(uint32_t)instances,(uint32_t)base,ib?[(NBBuffer *)ib handle]:nullptr,io) what:"drawPatches"]);
}
- (void)drawPatches:(NSUInteger)n patchStart:(NSUInteger)s patchCount:(NSUInteger)c patchIndexBuffer:(id<MTLBuffer>)pi patchIndexBufferOffset:(NSUInteger)po
      instanceCount:(NSUInteger)i baseInstance:(NSUInteger)b {
 [self patches:n start:s count:c patchIndex:pi offset:po points:nil offset:0 instances:i base:b indirect:nil offset:0];
}
- (void)drawPatches:(NSUInteger)n patchIndexBuffer:(id<MTLBuffer>)pi patchIndexBufferOffset:(NSUInteger)po indirectBuffer:(id<MTLBuffer>)ib
 indirectBufferOffset:(NSUInteger)io {
 if(!ib){[self.commandBuffer refuse:@"nil indirect buffer"];return;}
 [self patches:n start:0 count:0 patchIndex:pi offset:po points:nil offset:0 instances:0 base:0 indirect:ib offset:io];
}
- (void)drawIndexedPatches:(NSUInteger)n patchStart:(NSUInteger)s patchCount:(NSUInteger)c patchIndexBuffer:(id<MTLBuffer>)pi
    patchIndexBufferOffset:(NSUInteger)po controlPointIndexBuffer:(id<MTLBuffer>)ci controlPointIndexBufferOffset:(NSUInteger)co
             instanceCount:(NSUInteger)i baseInstance:(NSUInteger)b {
 if(!ci){[self.commandBuffer refuse:@"nil control point index buffer"];return;}
 [self patches:n start:s count:c patchIndex:pi offset:po points:ci offset:co instances:i base:b indirect:nil offset:0];
}
- (void)drawIndexedPatches:(NSUInteger)n patchIndexBuffer:(id<MTLBuffer>)pi patchIndexBufferOffset:(NSUInteger)po
   controlPointIndexBuffer:(id<MTLBuffer>)ci controlPointIndexBufferOffset:(NSUInteger)co indirectBuffer:(id<MTLBuffer>)ib
      indirectBufferOffset:(NSUInteger)io {
 if(!ci || !ib){[self.commandBuffer refuse:@"nil control point index or indirect buffer"];return;}
 [self patches:n start:0 count:0 patchIndex:pi offset:po points:ci offset:co instances:0 base:0 indirect:ib offset:io];
}
- (void)updateFence:(id<MTLFence>)fence afterStages:(MTLRenderStages)stages {[self fence:fence stages:stages update:true];}
- (void)waitForFence:(id<MTLFence>)fence beforeStages:(MTLRenderStages)stages {[self fence:fence stages:stages update:false];}
@end

@interface NBBlitEncoder : NBEncoder
@end
@implementation NBBlitEncoder
// The arguments are passed as a plain array: an NSArray literal raises on a nil element, and a nil resource (a refused allocation) must fail the
// command buffer like any invalid argument, not abort the host process.
#define NB_OBJECTS(...) ((__unsafe_unretained id[]){__VA_ARGS__})
- (bool)buffers:(__unsafe_unretained id *)objects count:(size_t)count {
 for(size_t i=0;i<count;i++)if(![objects[i] isKindOfClass:[NBBuffer class]]){[self.commandBuffer refuse:@"missing or foreign blit buffer"];return false;}
 for(size_t i=0;i<count;i++)[self.commandBuffer own:objects[i]];
 return true;
}
- (bool)textures:(__unsafe_unretained id *)objects count:(size_t)count {
 for(size_t i=0;i<count;i++) {
  id o=objects[i];
  if(![o isKindOfClass:[NBTexture class]]){[self.commandBuffer refuse:@"missing or foreign blit texture"];return false;}
  [self.commandBuffer own:o];
  if([(NBTexture *)o surface]) {
   [self.commandBuffer.surfaces addObject:o];
   syncSurfaceSeed(self,(NBTexture *)o);
  }
 }
 return true;
}
- (void)copyFromBuffer:(id<MTLBuffer>)s sourceOffset:(NSUInteger)so toBuffer:(id<MTLBuffer>)d destinationOffset:(NSUInteger)dO size:(NSUInteger)n {
 if(![self buffers:NB_OBJECTS(s,d) count:2])return;
 ENCODE([self check:nmb_blit_copy_buffer(self.handle,[(NBBuffer *)s handle],so,[(NBBuffer *)d handle],dO,n) what:"copyFromBuffer:toBuffer:"]);
}
- (void)fillBuffer:(id<MTLBuffer>)b range:(NSRange)r value:(uint8_t)v {
 if(![self buffers:NB_OBJECTS(b) count:1])return;
 ENCODE([self check:nmb_blit_fill_buffer(self.handle,[(NBBuffer *)b handle],r.location,r.location+r.length,v) what:"fillBuffer"]);
}
- (void)copyFromTexture:(id<MTLTexture>)s sourceSlice:(NSUInteger)ss sourceLevel:(NSUInteger)sl sourceOrigin:(MTLOrigin)so sourceSize:(MTLSize)z
              toTexture:(id<MTLTexture>)d destinationSlice:(NSUInteger)ds destinationLevel:(NSUInteger)dl destinationOrigin:(MTLOrigin)dO {
 if(![self textures:NB_OBJECTS(s,d) count:2])return;
 [self.commandBuffer noteSurfaceWrite:(NBTexture *)d];
 const std::array<uint64_t,3> a={so.x,so.y,so.z},size={z.width,z.height,z.depth},b={dO.x,dO.y,dO.z};
 ENCODE([self check:nmb_blit_copy_texture(self.handle,[(NBTexture *)s handle],ss,sl,a.data(),size.data(),[(NBTexture *)d handle],ds,dl,b.data())
                what:"copyFromTexture:toTexture:"]);
}
- (void)copyFromTexture:(id<MTLTexture>)s sourceSlice:(NSUInteger)ss sourceLevel:(NSUInteger)sl toTexture:(id<MTLTexture>)d
 destinationSlice:(NSUInteger)ds destinationLevel:(NSUInteger)dl sliceCount:(NSUInteger)ns levelCount:(NSUInteger)nl {
 if(![self textures:NB_OBJECTS(s,d) count:2])return;
 auto slices=[](id<MTLTexture> t)->NSUInteger {return t.arrayLength*((t.textureType==MTLTextureTypeCube || t.textureType==MTLTextureTypeCubeArray)?6:1);};
 if(sl>s.mipmapLevelCount || nl>s.mipmapLevelCount-sl || dl>d.mipmapLevelCount || nl>d.mipmapLevelCount-dl ||
    ss>slices(s) || ns>slices(s)-ss || ds>slices(d) || ns>slices(d)-ds) {[self.commandBuffer refuse:@"texture copy range out of bounds"];return;}
 for(NSUInteger slice=0;slice<ns;slice++)for(NSUInteger level=0;level<nl;level++) {
  const NSUInteger mip=sl+level;
  MTLSize size=MTLSizeMake(MAX(s.width>>mip,(NSUInteger)1),MAX(s.height>>mip,(NSUInteger)1),MAX(s.depth>>mip,(NSUInteger)1));
  [self copyFromTexture:s sourceSlice:ss+slice sourceLevel:mip sourceOrigin:MTLOriginMake(0,0,0) sourceSize:size
    toTexture:d destinationSlice:ds+slice destinationLevel:dl+level destinationOrigin:MTLOriginMake(0,0,0)];
 }
}
- (void)copyFromTexture:(id<MTLTexture>)s toTexture:(id<MTLTexture>)d {
 if(![self textures:NB_OBJECTS(s,d) count:2])return;
 const NSUInteger levels=MIN(s.mipmapLevelCount,d.mipmapLevelCount),slices=MIN(s.arrayLength,d.arrayLength);
 for(NSUInteger slice=0;slice<slices;slice++)for(NSUInteger level=0;level<levels;level++) {
  MTLSize size=MTLSizeMake(MAX(s.width>>level,(NSUInteger)1),MAX(s.height>>level,(NSUInteger)1),MAX(s.depth>>level,(NSUInteger)1));
  [self copyFromTexture:s sourceSlice:slice sourceLevel:level sourceOrigin:MTLOriginMake(0,0,0) sourceSize:size toTexture:d destinationSlice:slice
       destinationLevel:level destinationOrigin:MTLOriginMake(0,0,0)];
 }
}
- (void)copyFromBuffer:(id<MTLBuffer>)s sourceOffset:(NSUInteger)o sourceBytesPerRow:(NSUInteger)row sourceBytesPerImage:(NSUInteger)image
            sourceSize:(MTLSize)z toTexture:(id<MTLTexture>)d destinationSlice:(NSUInteger)slice destinationLevel:(NSUInteger)level
     destinationOrigin:(MTLOrigin)dO options:(MTLBlitOption)options {
 if(![self buffers:NB_OBJECTS(s) count:1] || ![self textures:NB_OBJECTS(d) count:1])return;
 const uint64_t opt=(uint64_t)options;
 if(gLogTextures && textureLogTurn()) {
  const NmbTextureDescriptor t=[(NBTexture *)d descriptor];
  GLOG(@"native-metal: texture-log %llu bufferToTexture size %lux%lu origin %lu,%lu level %lu slice %lu | rows %lu image %lu offset %lu "
        @"buffer %lu%s | texture %llux%llu fmt %llu options %llx blitOpt %llx",(unsigned long long)gTexturesLogged.load(),(unsigned long)z.width,
        (unsigned long)z.height,(unsigned long)dO.x,(unsigned long)dO.y,(unsigned long)level,(unsigned long)slice,(unsigned long)row,
        (unsigned long)image,(unsigned long)o,(unsigned long)[s length],[(NBBuffer *)s wrapped]?" no-copy":"",
        (unsigned long long)t.width,(unsigned long long)t.height,(unsigned long long)t.format,(unsigned long long)t.options,(unsigned long long)opt);
 }
 if([(NBTexture *)d pvrtc]) {   // PVRTC blocks: decoded from the buffer's contents now, as the copy is encoded
  constexpr uint64_t kRowLinearPVRTC=1ull<<2;
  if(opt && opt!=kRowLinearPVRTC){[self.commandBuffer refuse:@"unsupported blit option on PVRTC texture"];return;}
  const uint8_t *contents=(const uint8_t *)[s contents];
  if(!contents){[self.commandBuffer refuse:@"a PVRTC copy from a buffer with no CPU contents"];return;}
  const uint32_t f=[(NBTexture *)d pvrtc];const bool twoBit=f==160 || f==161 || f==164 || f==165;
  const size_t want=pvrtcLevelBytes((uint32_t)z.width,(uint32_t)z.height,twoBit),have=[s length]>o?[s length]-o:0;
  [(NBTexture *)d replacePvrtcRegion:MTLRegionMake2D(dO.x,dO.y,z.width,z.height) mipmapLevel:level slice:slice withBytes:contents+o length:std::min(want,have)];
  return;
 }
 const std::array<uint64_t,3> size={z.width,z.height,z.depth},b={dO.x,dO.y,dO.z};
 [self.commandBuffer noteSurfaceWrite:(NBTexture *)d];
 ENCODE([self check:nmb_blit_buffer_to_texture_options(self.handle,[(NBBuffer *)s handle],o,row,image,size.data(),[(NBTexture *)d handle],slice,level,b.data(),opt)
                what:"copyFromBuffer:toTexture:options:"]);
}
- (void)copyFromBuffer:(id<MTLBuffer>)s sourceOffset:(NSUInteger)o sourceBytesPerRow:(NSUInteger)row sourceBytesPerImage:(NSUInteger)image
            sourceSize:(MTLSize)z toTexture:(id<MTLTexture>)d destinationSlice:(NSUInteger)slice destinationLevel:(NSUInteger)level
     destinationOrigin:(MTLOrigin)dO {
 [self copyFromBuffer:s sourceOffset:o sourceBytesPerRow:row sourceBytesPerImage:image sourceSize:z toTexture:d
     destinationSlice:slice destinationLevel:level destinationOrigin:dO options:MTLBlitOptionNone];
}
- (void)copyFromTexture:(id<MTLTexture>)s sourceSlice:(NSUInteger)slice sourceLevel:(NSUInteger)level sourceOrigin:(MTLOrigin)so sourceSize:(MTLSize)z
               toBuffer:(id<MTLBuffer>)d destinationOffset:(NSUInteger)o destinationBytesPerRow:(NSUInteger)row destinationBytesPerImage:(NSUInteger)image
                options:(MTLBlitOption)options {
 if(![self textures:NB_OBJECTS(s) count:1] || ![self buffers:NB_OBJECTS(d) count:1])return;
 const std::array<uint64_t,3> a={so.x,so.y,so.z},size={z.width,z.height,z.depth};
 const uint64_t opt=(uint64_t)options;
 ENCODE([self check:nmb_blit_texture_to_buffer_options(self.handle,[(NBTexture *)s handle],slice,level,a.data(),size.data(),[(NBBuffer *)d handle],o,row,image,opt)
                what:"copyFromTexture:toBuffer:options:"]);
}
- (void)copyFromTexture:(id<MTLTexture>)s sourceSlice:(NSUInteger)slice sourceLevel:(NSUInteger)level sourceOrigin:(MTLOrigin)so sourceSize:(MTLSize)z
               toBuffer:(id<MTLBuffer>)d destinationOffset:(NSUInteger)o destinationBytesPerRow:(NSUInteger)row destinationBytesPerImage:(NSUInteger)image {
 [self copyFromTexture:s sourceSlice:slice sourceLevel:level sourceOrigin:so sourceSize:z toBuffer:d destinationOffset:o
 destinationBytesPerRow:row destinationBytesPerImage:image options:MTLBlitOptionNone];
}
- (void)generateMipmapsForTexture:(id<MTLTexture>)t {
 if(![self textures:NB_OBJECTS(t) count:1])return;
 // A refusal names the texture's pixel format, type and levels: what decides whether the runtime can filter it.
 const std::string what=[NSString stringWithFormat:@"generateMipmapsForTexture: (pixel format %lu, type %lu, %lu levels)",
                         (unsigned long)t.pixelFormat,(unsigned long)t.textureType,(unsigned long)t.mipmapLevelCount].UTF8String;
 ENCODE([self check:nmb_blit_generate_mipmaps(self.handle,[(NBTexture *)t handle]) what:what.c_str()]);
}
- (void)synchronizeResource:(id<MTLResource>)r {(void)r;}
- (void)synchronizeTexture:(id<MTLTexture>)t slice:(NSUInteger)slice level:(NSUInteger)level {(void)t;(void)slice;(void)level;}
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)t {(void)t;}
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)t slice:(NSUInteger)slice level:(NSUInteger)level {(void)t;(void)slice;(void)level;}
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)t {(void)t;}
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)t slice:(NSUInteger)slice level:(NSUInteger)level {(void)t;(void)slice;(void)level;}
@end

static void completed(void *context);
static void scheduled(void *context);
// Early completed handlers. The render server starts its next frame from the completed handler of the previous one, so a frame's encoding
// waited for the GPU of the frame before it (interval = GPU time + encode time). The handlers of the server's own render buffers run at submission
// instead; the swap offered by them is held back by the scanout client until the GPU finished everything committed before the offer
// (NBWaitInFlight), and waitUntilCompleted, the resource waits and the real completion work (surface flushes, release) are unchanged.
static bool earlyOn() {return false;}   // reverted: with the handlers early the blur passes read frames that were not finished (i343, i344)
static bool onRenderServerThread() {
 char name[32]={};pthread_getname_np(pthread_self(),name,sizeof name);
 return !strncmp(name,"com.apple.coreanimation",23);
}
extern "C" void NBWaitInFlight(uint64_t beforeUs);
// ---- NATIVE_METAL_DUMP_CB ----
static float dumpHalf(const uint8_t *p) {__fp16 h;memcpy(&h,p,2);return (float)h;}
// A packed unsigned float of `mantissa` mantissa bits and 5 exponent bits (RG11B10Float's channels).
static float dumpSmallFloat(uint32_t bits,int mantissa) {
 const uint32_t m=bits&((1u<<mantissa)-1),e=bits>>mantissa;
 if(e==31)return m?NAN:INFINITY;
 if(!e)return ldexpf((float)m,-14-mantissa);
 return ldexpf(1.0f+(float)m/(float)(1u<<mantissa),(int)e-15);
}
// A texel of `format` as up to four floats (red first); returns its bytes, 0 for a format not decoded here.
static unsigned dumpTexel(uint32_t format,const uint8_t *p,float c[4],unsigned *channels) {
 uint32_t v=0;
 switch(format) {
  case MTLPixelFormatR8Unorm: case MTLPixelFormatR8Unorm_sRGB: *channels=1;c[0]=p[0]/255.f;return 1;
  case MTLPixelFormatR8Uint: *channels=1;c[0]=p[0];return 1;
  case MTLPixelFormatRG8Unorm: case MTLPixelFormatRG8Unorm_sRGB: *channels=2;c[0]=p[0]/255.f;c[1]=p[1]/255.f;return 2;
  case MTLPixelFormatRGBA8Unorm: case MTLPixelFormatRGBA8Unorm_sRGB: *channels=4;for(int i=0;i<4;i++)c[i]=p[i]/255.f;return 4;
  case MTLPixelFormatBGRA8Unorm: case MTLPixelFormatBGRA8Unorm_sRGB:
   *channels=4;c[0]=p[2]/255.f;c[1]=p[1]/255.f;c[2]=p[0]/255.f;c[3]=p[3]/255.f;return 4;
  case MTLPixelFormatR16Unorm: *channels=1;c[0]=*(const uint16_t *)p/65535.f;return 2;
  case MTLPixelFormatR16Uint: *channels=1;c[0]=*(const uint16_t *)p;return 2;
  case MTLPixelFormatRG16Unorm: *channels=2;for(int i=0;i<2;i++)c[i]=((const uint16_t *)p)[i]/65535.f;return 4;
  case MTLPixelFormatRGBA16Unorm: *channels=4;for(int i=0;i<4;i++)c[i]=((const uint16_t *)p)[i]/65535.f;return 8;
  case MTLPixelFormatR16Float: *channels=1;c[0]=dumpHalf(p);return 2;
  case MTLPixelFormatRG16Float: *channels=2;for(int i=0;i<2;i++)c[i]=dumpHalf(p+2*i);return 4;
  case MTLPixelFormatRGBA16Float: *channels=4;for(int i=0;i<4;i++)c[i]=dumpHalf(p+2*i);return 8;
  case MTLPixelFormatR32Float: case MTLPixelFormatDepth32Float: *channels=1;memcpy(c,p,4);return 4;
  case MTLPixelFormatR32Uint: *channels=1;memcpy(&v,p,4);c[0]=(float)v;return 4;
  case MTLPixelFormatRG32Float: *channels=2;memcpy(c,p,8);return 8;
  case MTLPixelFormatRGBA32Float: *channels=4;memcpy(c,p,16);return 16;
  case MTLPixelFormatRGB10A2Unorm: case MTLPixelFormatBGR10A2Unorm: {
   memcpy(&v,p,4);*channels=4;const bool bgr=format==MTLPixelFormatBGR10A2Unorm;
   c[bgr?2:0]=(v&1023)/1023.f;c[1]=((v>>10)&1023)/1023.f;c[bgr?0:2]=((v>>20)&1023)/1023.f;c[3]=(v>>30)/3.f;return 4;
  }
  case MTLPixelFormatRG11B10Float:
   memcpy(&v,p,4);*channels=3;c[0]=dumpSmallFloat(v&0x7ff,6);c[1]=dumpSmallFloat((v>>11)&0x7ff,6);c[2]=dumpSmallFloat(v>>22,5);return 4;
  case MTLPixelFormatRGB9E5Float: {
   memcpy(&v,p,4);*channels=3;const int e=(int)(v>>27)-24;
   c[0]=ldexpf((float)(v&511),e);c[1]=ldexpf((float)((v>>9)&511),e);c[2]=ldexpf((float)((v>>18)&511),e);return 4;
  }
  default: return 0;
 }
}
static void dumpWrite(const char *format,...) {
 va_list args;va_start(args,format);char *text=nullptr;
 const int length=vasprintf(&text,format,args);va_end(args);
 if(length<0 || !text)return;
 fwrite(text,1,(size_t)length,stderr);
 static const bool file=getenv("NATIVE_METAL_DUMP_FILE")!=nullptr;
 if(file && !gCacheRoot.empty()) {
  static std::mutex lock;
  static int fd=-1;
  static size_t written=0;
  static bool stopped=false;
  std::lock_guard<std::mutex> hold(lock);
  if(!stopped) {
   if(fd<0)fd=open((gCacheRoot+"/command-buffer.log").c_str(),O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC|O_NOFOLLOW,0600);
   constexpr size_t limit=2*1024*1024;
   const char capped[]="native-metal dump capture limit reached\n";
   const bool fits=(size_t)length<=limit-sizeof capped-written;
   const char *data=fits?text:capped;
   size_t left=fits?(size_t)length:sizeof capped-1;
   while(fd>=0 && left) {
    const ssize_t n=write(fd,data,left);
    if(n<0 && errno==EINTR)continue;
    if(n<=0){close(fd);fd=-1;stopped=true;break;}
    written+=(size_t)n;data+=n;left-=(size_t)n;
   }
   if(!fits && fd>=0){close(fd);fd=-1;stopped=true;}
  }
 }
 static const bool unified=[]{const char *value=getenv("NATIVE_METAL_DUMP_LOG");return value && !strcmp(value,"1");}();
 if(unified) {
  static std::atomic<uint64_t> sequence;
  const uint64_t entry=sequence.fetch_add(1)+1;
  const size_t parts=((size_t)length+511)/512;
  for(size_t part=0;part<parts;++part) {
   const size_t at=part*512;
   std::string chunk(text+at,std::min<size_t>(512,(size_t)length-at));
   os_log(OS_LOG_DEFAULT,"NativeAdrenoMetal CB dump %llu %zu/%zu: %{public}s",(unsigned long long)entry,part+1,parts,chunk.c_str());
  }
 }
 free(text);
}
static void dumpShaderFunction(NBFunction *function) {
 static NSArray<NSString *> *wanted=[]{
  const char *value=getenv("NATIVE_METAL_DUMP_FUNCTIONS");
  return value?[@(value) componentsSeparatedByString:@","]:@[];
 }();
 NSString *name=function.sourceName?:function.name;
 bool selected=false;
 for(NSString *prefix in wanted)if(prefix.length && ([prefix isEqualToString:@"all"] || [name containsString:prefix])){selected=true;break;}
 if(!selected)return;
 static std::mutex lock;static std::unordered_set<std::string> seen;static uint64_t sequence;
 const std::string key=std::to_string((uintptr_t)function.library.bytes)+":"+(name.UTF8String?:"");
 uint64_t entry;
 {std::lock_guard<std::mutex> guard(lock);if(!seen.insert(key).second)return;entry=++sequence;}
 NSData *data=functionBitcode(function);
 if(!data.length || data.length>512*1024){dumpWrite("native-metal dump function %llu %s: unavailable (%lu bytes)\n",
     (unsigned long long)entry,name.UTF8String,(unsigned long)data.length);return;}
 NSString *encoded=[data base64EncodedStringWithOptions:0];
 dumpWrite("native-metal dump function %llu %s: %s\n",(unsigned long long)entry,name.UTF8String,encoded.UTF8String);
}
static void dumpPrint(uint64_t appIndex,NSDictionary *read) {
 NSDictionary *t=read[@"target"];NBTexture *texture=t[@"texture"];const NmbTextureDescriptor d=texture.descriptor;
 NSString *encoder=t[@"encoder"];
 char head[400];
 snprintf(head,sizeof head,"native-metal dump cb %llu: %s%s%s%s texture %s@%p %llux%llu f%llu L%lu S%lu",(unsigned long long)appIndex,
          [t[@"where"] UTF8String],encoder?" (":"",encoder?encoder.UTF8String:"",encoder?")":"",texture.label.length?texture.label.UTF8String:"-",
          (__bridge void *)texture,
          (unsigned long long)d.width,(unsigned long long)d.height,(unsigned long long)d.format,
          (unsigned long)[t[@"level"] unsignedIntegerValue],(unsigned long)[t[@"slice"] unsignedIntegerValue]);
 if(read[@"skip"]){dumpWrite("%s: %s\n",head,[read[@"skip"] UTF8String]);return;}
 const unsigned w=[read[@"w"] unsignedIntValue],rows=[read[@"rows"] unsignedIntValue],bpp=[read[@"bpp"] unsignedIntValue];
 const uint32_t format=[read[@"format"] unsignedIntValue];
 const uint8_t *bytes=(const uint8_t *)[(id<MTLBuffer>)read[@"buffer"] contents];
 if(!bytes){dumpWrite("%s: no readback contents\n",head);return;}
 double sum[4]={},lo[4]={INFINITY,INFINITY,INFINITY,INFINITY},hi[4]={-INFINITY,-INFINITY,-INFINITY,-INFINITY};
 uint64_t finite[4]={},nans=0,infs=0,black=0,texels=0;unsigned channels=1;
 double cell[8][32]={};uint32_t cellCount[8][32]={},cellNan[8][32]={},cellLit[8][32]={};
 for(unsigned r=0;r<rows;r++)for(unsigned x=0;x<w;x++) {
  float c[4]={};dumpTexel(format,bytes+((size_t)r*w+x)*bpp,c,&channels);
  bool nan=false,zero=true;double light=0;unsigned lit=0;
  for(unsigned i=0;i<channels;i++) {
   if(std::isnan(c[i])){nan=true;continue;}
   if(std::isinf(c[i])){infs++;continue;}
   sum[i]+=c[i];finite[i]++;lo[i]=std::min(lo[i],(double)c[i]);hi[i]=std::max(hi[i],(double)c[i]);
   if(c[i]!=0)zero=false;
   if(i<3){light+=c[i];lit++;}
  }
  nans+=nan;texels++;black+=zero && !nan;
  const unsigned gy=std::min(7u,r*8/rows),gx=std::min(31u,x*32/w);
  cellCount[gy][gx]++;cellNan[gy][gx]+=nan;
  if(lit){cell[gy][gx]+=light/lit;if(!zero)cellLit[gy][gx]++;}
 }
 std::string line=head;char part[120];
 for(unsigned i=0;i<channels;i++) {
  if(!finite[i]){snprintf(part,sizeof part," c%u none finite",i);line+=part;continue;}
  snprintf(part,sizeof part," c%u %.4g..%.4g mean %.4g",i,lo[i],hi[i],sum[i]/finite[i]);line+=part;
 }
 snprintf(part,sizeof part,"; nan %llu inf %llu black %.1f%% of %llu",(unsigned long long)nans,(unsigned long long)infs,
          texels?100.0*black/texels:0.0,(unsigned long long)texels);line+=part;
 dumpWrite("%s\n",line.c_str());
 for(unsigned gy=0;gy<8;gy++) {
  char grid[33]={};
  for(unsigned gx=0;gx<32;gx++) {
   const uint32_t n=cellCount[gy][gx];const double mean=n?cell[gy][gx]/n:0;
   grid[gx]=!n?' ':cellNan[gy][gx]?'!':!cellLit[gy][gx]?'.':mean>1?'+':mean<0?'-':(char)('0'+std::min(9,(int)(mean*10)));
  }
  dumpWrite("native-metal dump cb %llu:   |%s|\n",(unsigned long long)appIndex,grid);
 }
 // NATIVE_METAL_DUMP_IMAGE: the whole texture, its rows top down as the format stores them, in base64 lines of 6 KiB.
 if([read[@"image"] boolValue]) {
  NSString *text=[[NSData dataWithBytesNoCopy:(void *)bytes length:(NSUInteger)rows*w*bpp freeWhenDone:NO] base64EncodedStringWithOptions:0];
  const NSUInteger part=8192,parts=(text.length+part-1)/part;
  for(NSUInteger i=0;i<parts;i++)
   dumpWrite("native-metal dump image cb %llu: %s|%ux%u f%u bpp %u|%lu/%lu|%s\n",(unsigned long long)appIndex,[t[@"where"] UTF8String],w,rows,format,bpp,
           (unsigned long)i+1,(unsigned long)parts,[text substringWithRange:NSMakeRange(i*part,std::min(part,text.length-i*part))].UTF8String);
 }
}
// NATIVE_METAL_DUMP_IMAGE=WHERE[,WHERE...]: the NATIVE_METAL_DUMP_CB targets whose place ("pass 7 color 0", "kernel 2 texture 1")
// contains one of these are read back whole and written out (dumpPrint); "all" names every one.
static bool dumpImageWanted(NSString *where) {
 static NSArray<NSString *> *wanted=[]{
  const char *v=getenv("NATIVE_METAL_DUMP_IMAGE");
  return v?[@(v) componentsSeparatedByString:@","]:@[];
 }();
 for(NSString *w in wanted)if(w.length && ([w isEqualToString:@"all"] || [where containsString:w]))return true;
 return false;
}
static NSArray *dumpEncodeReads(NBCommandBuffer *commands,NSArray *targets) {
 id<MTLBlitCommandEncoder> blit=[(id<MTLCommandBuffer>)commands blitCommandEncoder];
 NSMutableArray *reads=[NSMutableArray array];
 for(NSDictionary *t in targets) {
  NBTexture *texture=t[@"texture"];const NmbTextureDescriptor d=texture.descriptor;
  const NSUInteger level=[t[@"level"] unsignedIntegerValue],slice=[t[@"slice"] unsignedIntegerValue];
  float c[4];unsigned channels=0;const uint8_t zero[16]={};
  const unsigned bpp=texture.pvrtc?0:dumpTexel((uint32_t)d.format,zero,c,&channels);
  NSString *skip=!bpp?@"format not read back":d.samples>1?@"multisampled":d.type==MTLTextureType3D?@"3D":
                 texture.storageMode==MTLStorageModeMemoryless?@"memoryless":
                 dumpAtPassEnd() && t[@"store"] && [t[@"store"] unsignedIntegerValue]==MTLStoreActionDontCare?@"store action DontCare":nil;
  if(skip){[reads addObject:@{@"target":t,@"skip":skip}];continue;}
  const NSUInteger w=std::max<NSUInteger>(1,(NSUInteger)d.width>>level),h=std::max<NSUInteger>(1,(NSUInteger)d.height>>level);
  const bool image=dumpImageWanted(t[@"where"]);
  const NSUInteger rows=image?h:std::min<NSUInteger>(h,64),rowBytes=w*bpp;
  id<MTLBuffer> buffer=[gDeviceObject newBufferWithLength:rowBytes*rows options:MTLResourceStorageModeShared];
  if(!buffer){[reads addObject:@{@"target":t,@"skip":@"no readback buffer"}];continue;}
  for(NSUInteger r=0;r<rows;r++)
   [blit copyFromTexture:(id<MTLTexture>)texture sourceSlice:slice sourceLevel:level sourceOrigin:MTLOriginMake(0,(2*r+1)*h/(2*rows),0)
              sourceSize:MTLSizeMake(w,1,1) toBuffer:buffer destinationOffset:r*rowBytes destinationBytesPerRow:rowBytes
              destinationBytesPerImage:rowBytes];
  [reads addObject:@{@"target":t,@"buffer":buffer,@"w":@(w),@"rows":@(rows),@"bpp":@(bpp),@"format":@((uint32_t)d.format),@"image":@(image)}];
 }
 [blit endEncoding];
 return reads;
}
// Snapshot a stored attachment immediately after its encoder, before heap reuse or a later pass can overwrite it.
static void dumpPassSnapshot(NBCommandBuffer *commands,NSArray *targets) {
 if(dumpOnly())targets=[targets filteredArrayUsingPredicate:[NSPredicate predicateWithBlock:^BOOL(NSDictionary *t,NSDictionary *bindings){(void)bindings;
  return dumpImageWanted(t[@"where"]);
 }]];
 if(!targets.count)return;
 if(!commands.dumpPassReads)commands.dumpPassReads=[NSMutableArray array];
 [commands.dumpPassReads addObjectsFromArray:dumpEncodeReads(commands,targets)];
}
// The readback of `source`'s targets, by a command buffer of the plugin's own committed after it on its queue.
static void dumpReadback(NBCommandBuffer *source,uint64_t appIndex) {
 NSArray *targets=[source.dumpTargets copy];
 if(dumpOnly())targets=[targets filteredArrayUsingPredicate:[NSPredicate predicateWithBlock:^BOOL(NSDictionary *t,NSDictionary *bindings){(void)bindings;
  return dumpImageWanted(t[@"where"]);
 }]];
 else dumpWrite("native-metal dump cb %llu: %lu targets, %u passes, %u kernels%s\n",(unsigned long long)appIndex,
              (unsigned long)targets.count,source.dumpPasses,source.dumpKernels,dumpAtPassEnd()?"; pass snapshots":"");
 for(NSString *line in source.dumpLog)dumpWrite("native-metal dump cb %llu: %s\n",(unsigned long long)appIndex,line.UTF8String);
 if(dumpAtPassEnd() || !targets.count)return;
 NBCommandBuffer *readback=(NBCommandBuffer *)[(id<MTLCommandQueue>)source.queue commandBuffer];
 if(!readback)return;
 readback.dumpReadback=YES;
 NSArray *reads=dumpEncodeReads(readback,targets);
 [(id<MTLCommandBuffer>)readback addCompletedHandler:^(id<MTLCommandBuffer> done) {
  if(done.error){dumpWrite("native-metal dump cb %llu: readback failed: %s\n",(unsigned long long)appIndex,
                         done.error.localizedDescription.UTF8String);return;}
  for(NSDictionary *read in reads)dumpPrint(appIndex,read);
 }];
 [(id<MTLCommandBuffer>)readback commit];
}

// Retain the surface's colour-space description and serialized-property hash with each sample.
// M4.7 Switch S4: POD-clean NBRenderEncoder object pool (dlsym objc_constructInstance/objc_destructInstance,
// thread-local 1-slot fast cache + 256-slot shared pool, void* ABI to bypass ARC retain/super-dealloc).
namespace m47_pool {
using ConstructFn = void *(*)(Class, void *);
using DestructFn = void *(*)(void *);
static ConstructFn gConstruct = nullptr;
static DestructFn gDestruct = nullptr;
static Class gEncClass = nil;
static size_t gEncSize = 0;
static os_unfair_lock gLock = OS_UNFAIR_LOCK_INIT;
static void *gFree[256] = {};
static uint32_t gFreeCount = 0;
static std::atomic<uint64_t> gMade{0}, gHits{0};
struct TlsSlot {
 void *block = nullptr;
 ~TlsSlot() {
  if (!block) return;
  os_unfair_lock_lock(&gLock);
  if (gFreeCount < 256) gFree[gFreeCount++] = block;
  else free(block);
  os_unfair_lock_unlock(&gLock);
  block = nullptr;
 }
};
static thread_local TlsSlot tSlot;
static void *pooledAlloc(void *self, SEL, void *) {
 Class cls = (__bridge Class)self;
 if (__builtin_expect(cls != gEncClass, 0)) {
  void *raw = calloc(1, class_getInstanceSize(cls));
  return raw ? gConstruct(cls, raw) : nullptr;
 }
 void *block = tSlot.block;
 if (block) {
  tSlot.block = nullptr;
  gHits.fetch_add(1, std::memory_order_relaxed);
  memset(block, 0, gEncSize);
  return gConstruct(cls, block);
 }
 os_unfair_lock_lock(&gLock);
 if (gFreeCount > 0) block = gFree[--gFreeCount];
 os_unfair_lock_unlock(&gLock);
 if (block) {
  gHits.fetch_add(1, std::memory_order_relaxed);
  memset(block, 0, gEncSize);
 } else {
  block = calloc(1, gEncSize);
  if (!block) return nullptr;
  gMade.fetch_add(1, std::memory_order_relaxed);
 }
 return gConstruct(cls, block);
}
static void pooledDealloc(void *self, SEL) {
 __unsafe_unretained NBEncoder *e = (__bridge NBEncoder *)self;
 nbEncoderCleanup(e);
 Class cls = object_getClass((__bridge id)self);
 gDestruct(self);
 if (__builtin_expect(cls != gEncClass, 0)) { free(self); return; }
 if (!tSlot.block) { tSlot.block = self; return; }
 os_unfair_lock_lock(&gLock);
 if (gFreeCount < 256) { gFree[gFreeCount++] = self; os_unfair_lock_unlock(&gLock); return; }
 os_unfair_lock_unlock(&gLock);
 free(self);
}
static void initOnce() {
 static std::once_flag once;
 std::call_once(once, [] {
  auto cFn = reinterpret_cast<ConstructFn>(dlsym(RTLD_DEFAULT, "objc_constructInstance"));
  auto dFn = reinterpret_cast<DestructFn>(dlsym(RTLD_DEFAULT, "objc_destructInstance"));
  Class cls = [NBRenderEncoder class];
  if (!cFn || !dFn || !cls) return;
  gConstruct = cFn;
  gDestruct = dFn;
  gEncClass = cls;
  gEncSize = class_getInstanceSize(cls);
  class_addMethod(cls, sel_registerName("dealloc"), reinterpret_cast<IMP>(pooledDealloc), "v@:");
  class_addMethod(object_getClass((id)cls), sel_registerName("allocWithZone:"),
                  reinterpret_cast<IMP>(pooledAlloc), "@@:^{_NSZone=}");
 });
}
} // namespace m47_pool

@implementation NBCommandBuffer {
 std::vector<IOSurfaceRef> _countedSurfaces;
 m47_sync::OwnMemo _ownMemo;
 CpuProfFront _cpuProf;
}
- (void)setLabel:(NSString *)label {
 [super setLabel:label];
 if(gPhase1 && self.handle && label.length>=6) {
  const char *s=label.UTF8String;
  unsigned sid=0, fid=0;
  if(s && sscanf(s,"OBS5:%u:%u",&sid,&fid)==2)
   nmb_command_buffer_set_obs5_context(self.handle,(uint32_t)sid,(uint32_t)fid);
 }
}
- (void)noteSurfaceWrite:(NBTexture *)texture {
 if(texture.surface)self.nativePresentation=YES;
}
// IOGPUMetalCommandBuffer's userDictionary: a mutable dictionary per command buffer, which MPS keeps its per-buffer state in (nil lost it).
static char kUserDictionaryKey;
- (id)userDictionary {
 std::lock_guard<std::mutex> lock(_callbackLock);
 NSMutableDictionary *dictionary=objc_getAssociatedObject(self,&kUserDictionaryKey);
 if(!dictionary){dictionary=[NSMutableDictionary dictionary];objc_setAssociatedObject(self,&kUserDictionaryKey,dictionary,OBJC_ASSOCIATION_RETAIN_NONATOMIC);}
 return dictionary;
}
// iPadOS 27: QuartzCore names the tasks a command buffer works for (GPU time attribution), on every buffer; there is no such accounting here.
- (void)setResponsibleTaskIDs:(const void *)ids count:(NSUInteger)count {(void)ids;(void)count;}
- (instancetype)init {
 if((self=[super init])){_schedulingDelivered=false;_scheduledHandlers=[NSMutableArray array];_completedHandlers=[NSMutableArray array];_surfaces=[NSMutableSet set];_resourceOwners=[NSMutableSet set];_handlers=dispatch_group_create();_schedulingHandlers=dispatch_group_create();}
 if(self){traceNumber=++gFrameNumber;createdUs=nowUs();createCpu=threadCpuUs();createTid=threadIdLow();earlyEligible=onRenderServerThread();if(earlyEligible){pthread_t none=nullptr;gEncodeReference.compare_exchange_strong(none,pthread_self());traceThread(1);}frontStage(traceNumber,0,1);}
 if(self && cpuProfOn()) {
  _cpuProf.active=true;
  _cpuProf.callerStartNs=cpuProfNowNs();
  _cpuProf.callerCpuStartNs=cpuProfThreadCpuNs();
  _cpuProf.metalStartNs=tCpuProfMetalNs;
  _cpuProf.noteFmtStartNs=tCpuProfNoteFmtNs;
  _cpuProf.flushStartNs=tCpuProfFlushNs;
  _cpuProf.flushCallsStart=tCpuProfFlushCalls;
  _cpuProf.endEncFlushStart=tCpuProfEndEncFlushes;
 }
 return self;
}
- (void)dealloc {DetailSpan timing(17,(uintptr_t)_handle);[self disown];nmb_command_buffer_release(_handle);}
- (void)own:(id)resource {
 const bool prof=_cpuProf.active;
 const uint64_t t0=prof?cpuProfNowNs():0;
 if(__builtin_expect(_ownMemo.hitOrInsert((__bridge const void *)resource),1)) {
  if(prof) {
   _cpuProf.objcOwnNs+=(cpuProfNowNs()-t0);
   _cpuProf.objcOwnCalls+=1;
  }
  return;
 }
 const NSUInteger before=_resourceOwners.count;
 [_resourceOwners addObject:resource];
 if(_resourceOwners.count!=before) {
  if(gCountsSurfaceUse && surfaceUseCmdbufEnabled() && [resource isKindOfClass:[NBTexture class]]) {
   IOSurfaceRef s=((NBTexture *)resource).surface;
   if(s) {
    IOSurfaceIncrementUseCount(s);
    CFRetain(s);
    {std::lock_guard<std::mutex> lock(_surfaceUseLock);_countedSurfaces.push_back(s);}
   }
  }
  if([(NBObject *)resource purgeHold:YES])noteLateUse();
  if(![(NBObject *)resource keepForCommand:_handle])[self refuse:lastError()];
 }
 if(prof) {
  _cpuProf.objcOwnNs+=(cpuProfNowNs()-t0);
  _cpuProf.objcOwnCalls+=1;
 }
}
// The resources go: the command buffer completed, was refused, or was released without a commit.
- (void)disown {
 _ownMemo.clear();
 for(NBObject *resource in _resourceOwners)[resource purgeHold:NO];
 [_resourceOwners removeAllObjects];
 std::vector<IOSurfaceRef> releaseSurfaces;
 {std::lock_guard<std::mutex> lock(_surfaceUseLock);releaseSurfaces.swap(_countedSurfaces);}
 for(IOSurfaceRef s : releaseSurfaces){IOSurfaceDecrementUseCount(s);CFRelease(s);}
}
- (void)watchTexture:(NBTexture *)texture {
 const uint8_t *bytes=texture.surface?(const uint8_t *)IOSurfaceGetBaseAddress(texture.surface):(const uint8_t *)texture.buffer.wrapped;
 const size_t length=(size_t)texture.rowBytes*(size_t)texture.descriptor.height;
 if(!bytes || !length || length>(1u<<20) || self.committed)return;
 if(!_sampled)_sampled=[NSMutableSet set];
 if([_sampled containsObject:texture])return;
 [_sampled addObject:texture];
 watched.push_back({bytes+texture.offset,length,0,texture.surface!=nullptr,(uint32_t)texture.descriptor.width,
                    (uint32_t)texture.descriptor.height,(uint32_t)texture.rowBytes});
}
- (id<MTLCommandQueue>)commandQueue {return (id<MTLCommandQueue>)_queue;}
- (BOOL)retainedReferences {return YES;}
// Protected content is not supported (the runtime's AppleOnlyCall::SetProtectionOptions takes Metal's default only): any other option fails
// the command buffer.
- (uint64_t)protectionOptions {return 0;}
- (void)setProtectionOptions:(uint64_t)options {if(options)[self refuse:[NSString stringWithFormat:@"protection options 0x%llx",options]];}
- (void)refuse:(NSString *)what {
 if(!self.encodeFailure){self.encodeFailure=what;NBLOG(@"native-metal: command buffer refused: %@",what);}
 // Recovery creates a new runtime device; launchd restarts a render server whose retained objects belong to the previous device.
 if([what rangeOfString:@"MadeBeforeRecovery"].location!=NSNotFound)endRenderServerAfterGpuLoss();
}
- (MTLCommandBufferStatus)status {
 if(self.failedLocally)return MTLCommandBufferStatusError;
 // The runtime submits on the committing thread: a commit that submits its own last batch runs the scheduled handlers before
 // nmb_command_buffer_commit returns, and Metal's status reads Scheduled inside them (as its wait returns after them); the frontend's
 // own `submitted` is only set after the call, so the runtime's status answers once scheduling has been delivered.
 if(self.committed && !self.submitted && !_schedulingDelivered)return MTLCommandBufferStatusCommitted;
 return (MTLCommandBufferStatus)nmb_command_buffer_status(_handle);
}
- (NSError *)error {
 if(self.failedLocally)return nbError(self.encodeFailure);
 if(!self.submitted)return nil;
 if(self.status!=MTLCommandBufferStatusError)return nil;
 char text[512]={};nmb_command_buffer_error(_handle,text,sizeof text);
 uint64_t code=nmb_command_buffer_metal_error_code(_handle);
#if TARGET_OS_IPHONE
 // The runtime uses Metal's macOS code 11 for Vulkan DeviceLost. iOS has no
 // removable GPU: this is revoked access after the process's context fault,
 // represented by AccessRevoked (4), not the unavailable DeviceRemoved code.
 if(code==11)code=MTLCommandBufferErrorAccessRevoked;
#endif
 if(code)return [NSError errorWithDomain:MTLCommandBufferErrorDomain code:(NSInteger)code
                              userInfo:@{NSLocalizedDescriptionKey:[NSString stringWithUTF8String:text]}];
 return nbError([NSString stringWithUTF8String:text]);
}
// Debug groups and cache hints name work for tools and the driver's caches; they change nothing the GPU computes here.
- (void)pushDebugGroup:(NSString *)name {(void)name;}
- (void)popDebugGroup {}
- (void)encodeCacheHintTag:(uint64_t)tag resourceGroups:(const id __unsafe_unretained [])groups count:(NSUInteger)count {(void)tag;(void)groups;(void)count;}
- (void)encodeCacheHintFinalize:(uint64_t)tag resourceGroups:(const id __unsafe_unretained [])groups count:(NSUInteger)count {(void)tag;(void)groups;(void)count;}
// The kernel driver's own submission times are not recorded: 0 is Metal's answer where they are unavailable.
- (CFTimeInterval)kernelStartTime {return 0;}
- (CFTimeInterval)kernelEndTime {return 0;}
- (BOOL)commitAndWaitUntilSubmitted {[(id<MTLCommandBuffer>)self commit];[self waitUntilScheduled];return !self.failedLocally;}
- (CFTimeInterval)GPUStartTime {return self.submitted && !self.failedLocally?nmb_command_buffer_gpu_time(_handle,false):0;}
- (CFTimeInterval)GPUEndTime {return self.submitted && !self.failedLocally?nmb_command_buffer_gpu_time(_handle,true):0;}
// An encoder whose runtime half `make` makes, on the encoding thread when that is on. A refused encoder is still an object: its calls
// fail on the null handle and the buffer completes with an error. RenderBox caches the encoder's IMPs with methodForSelector:, and on
// nil it called address 0 (i568: WidgetRenderer_Default crashed eight launches running, then hit its open cap and lost the device).
- (id)encoder:(NBEncoder *)encoder make:(NmbEncoder *(^)(void))make what:(NSString *)what {
 if(self.committed){[self refuse:[what stringByAppendingString:@" after commit"]];return nil;}
 encoder.commandBuffer=self;
 make=[make copy];   // the caller's block literal is on its stack; the encoding thread calls it later
 ENCODE(NmbEncoder *handle=make();
        if(!handle)[self refuse:[NSString stringWithFormat:@"%@: %@",what,lastError()]];
        encoder.handle=handle);
 if([encoder isKindOfClass:[NBComputeEncoder class]])_dumpKernels++;
 if(_dumpPending.count) {
  if(!_dumpTargets)_dumpTargets=[NSMutableArray array];
  [_dumpTargets addObjectsFromArray:_dumpPending];encoder.dumpEntries=_dumpPending;_dumpPending=nil;
 }
 return encoder;
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoder {
 NmbCommandBuffer *handle=_handle;
 return [self encoder:[NBComputeEncoder new] make:^{return nmb_compute_encoder_new(handle);} what:@"computeCommandEncoder"];
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)type {
 NmbCommandBuffer *handle=_handle;
 NBComputeEncoder *encoder=[NBComputeEncoder new];encoder.dispatch=type;
 return [self encoder:encoder make:^{return nmb_compute_encoder_with_dispatch(handle,type);} what:@"computeCommandEncoderWithDispatchType"];
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDescriptor:(MTLComputePassDescriptor *)d {
 return [self computeCommandEncoderWithDispatchType:d?d.dispatchType:MTLDispatchTypeSerial];
}
- (id<MTLBlitCommandEncoder>)blitCommandEncoder {
 gBlits++;encodedWork.blits++;
 NmbCommandBuffer *handle=_handle;
 return [self encoder:[NBBlitEncoder new] make:^{return nmb_blit_encoder_new(handle);} what:@"blitCommandEncoder"];
}
- (id<MTLBlitCommandEncoder>)blitCommandEncoderWithDescriptor:(MTLBlitPassDescriptor *)d {
 (void)d;
 return [self blitCommandEncoder];
}
- (id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)d {
 MetalTimeScope mtlScope;
 NmbRenderPassDescriptor pass={};
 std::vector<SingleSampleCopy> resolveCopies;
 _dumpPasses++;
 if(dumpMaybe(self)) {
  if(!_dumpTargets)_dumpTargets=[NSMutableArray array];
  _dumpPending=[NSMutableArray array];
  for(unsigned i=0;i<8;i++) {
   MTLRenderPassColorAttachmentDescriptor *c=d.colorAttachments[i];
   const NSUInteger before=_dumpPending.count;
   if(c.resolveTexture)dumpNote(self,_dumpPending,c.resolveTexture,c.resolveLevel,c.resolveSlice,
                                [NSString stringWithFormat:@"pass %u resolve %u",_dumpPasses,i]);
   else dumpNote(self,_dumpPending,c.texture,c.level,c.slice,[NSString stringWithFormat:@"pass %u color %u",_dumpPasses,i]);
   if(_dumpPending.count>before)_dumpPending.lastObject[@"store"]=@(c.storeAction);
  }
  dumpNote(self,_dumpPending,d.depthAttachment.texture,d.depthAttachment.level,d.depthAttachment.slice,
           [NSString stringWithFormat:@"pass %u depth",_dumpPasses]);
  // Load 0 don't care, 1 load, 2 clear; store 0 don't care, 1 store, 2 resolve, 3 store and resolve.
  NSMutableString *line=[NSMutableString stringWithFormat:@"pass %u %lux%lu",_dumpPasses,(unsigned long)d.renderTargetWidth,(unsigned long)d.renderTargetHeight];
  auto describe=[&](NSString *name,MTLRenderPassAttachmentDescriptor *a,NSString *clear) {
   if(!a.texture)return;
   [line appendFormat:@"; %@ f%lu %lux%lu%@ load %lu store %lu%@%@",name,(unsigned long)a.texture.pixelFormat,(unsigned long)a.texture.width,
    (unsigned long)a.texture.height,a.texture.storageMode==MTLStorageModeMemoryless?@" memoryless":@"",(unsigned long)a.loadAction,
    (unsigned long)a.storeAction,a.loadAction==MTLLoadActionClear?clear:@"",a.resolveTexture?@" resolve":@""];
  };
  for(unsigned i=0;i<8;i++) {
   MTLClearColor c=d.colorAttachments[i].clearColor;
   describe([NSString stringWithFormat:@"c%u",i],d.colorAttachments[i],[NSString stringWithFormat:@" clear %g,%g,%g,%g",c.red,c.green,c.blue,c.alpha]);
  }
  describe(@"depth",d.depthAttachment,[NSString stringWithFormat:@" clear %g",d.depthAttachment.clearDepth]);
  describe(@"stencil",d.stencilAttachment,[NSString stringWithFormat:@" clear %u",d.stencilAttachment.clearStencil]);
  dumpLine(self,line);
 }
 {
  id<MTLTexture> first=d.colorAttachments[0].texture;
  if(first) {
   const uint64_t pixels=(uint64_t)first.width*first.height;
   gPasses++;gPassPixels+=pixels;encodedWork.passes++;encodedWork.pixels+=pixels;
   uint64_t seen=gBiggestPass.load();while(pixels>seen && !gBiggestPass.compare_exchange_weak(seen,pixels)){}
   if(pixels>=2000000)gFullScreenPasses++;
  }
 }
 auto attachment=[&](MTLRenderPassAttachmentDescriptor *a,NmbPassAttachment &out,unsigned attachmentIndex)->bool {
  if(!a.texture)return true;
  if(![(id)a.texture isKindOfClass:[NBTexture class]])return false;
  NBTexture *texture=(NBTexture *)a.texture;
  if(IOSurfaceRef surf=texture.surface) {
   [_surfaces addObject:texture];
   const uint32_t seed=IOSurfaceGetSeed(surf);
   if(!texture.hasSurfaceSeed || texture.lastSurfaceSeed!=seed) {
    texture.hasSurfaceSeed=YES;texture.lastSurfaceSeed=seed;
    NmbTexture *tHandle=texture.handle;
    if(!gEncodeThread || onEncodeQueue()) nmb_texture_set_surface_seed(tHandle,seed);
    else encodeLater([tHandle,seed]{nmb_texture_set_surface_seed(tHandle,seed);},__func__,__LINE__,0);
   }
  }
  [self own:texture];[self noteSurfaceWrite:texture];
  const size_t copiesBefore=resolveCopies.size();
  out.texture=texture.handle;out.level=a.level;out.slice=a.slice;out.depth_plane=a.depthPlane;out.load=a.loadAction;out.store=a.storeAction;
  if(a.resolveTexture) {
   if(![(id)a.resolveTexture isKindOfClass:[NBTexture class]])return false;
   NBTexture *resolve=(NBTexture *)a.resolveTexture;
   [self own:resolve];[self noteSurfaceWrite:resolve];if(resolve.surface)[_surfaces addObject:resolve];
   const bool resolves=a.storeAction==MTLStoreActionMultisampleResolve || a.storeAction==MTLStoreActionStoreAndMultisampleResolve;
   const bool unknown=a.storeAction==MTLStoreActionUnknown;
   if(singleSample()) {
    if(resolves || unknown) {
     if(resolves && a.loadAction!=MTLLoadActionLoad && a.storeAction==MTLStoreActionMultisampleResolve) {
      // The source is discarded, so draw into the final attachment directly.
      out.texture=resolve.handle;out.level=a.resolveLevel;out.slice=a.resolveSlice;out.depth_plane=a.resolveDepthPlane;
     } else {
      // Load, StoreAndResolve, and deferred StoreActionUnknown retain the source and copy at endEncoding.
      const uint64_t width=std::max<uint64_t>(1,texture.width>>a.level),height=std::max<uint64_t>(1,texture.height>>a.level);
      const uint64_t layers=d.renderTargetArrayLength?d.renderTargetArrayLength:1;
      for(uint64_t layer=0;layer<layers;layer++)
       resolveCopies.push_back({texture.handle,resolve.handle,a.level,a.slice+layer,a.resolveLevel,a.resolveSlice+layer,
          {0,0,a.depthPlane},{0,0,a.resolveDepthPlane},{width,height,1},(uint8_t)attachmentIndex,true});
     }
     out.store=MTLStoreActionStore;
    }
   } else {
    out.resolve_texture=resolve.handle;out.resolve_level=a.resolveLevel;
    out.resolve_slice=a.resolveSlice;out.resolve_depth_plane=a.resolveDepthPlane;
   }
  }
  if(diagOn()) {
   TraceRec rec{};rec.type=16;rec.t0=nowUs();rec.t1=traceNumber;rec.t2=(uintptr_t)out.texture;rec.t3=(uintptr_t)out.resolve_texture;
   rec.a=_dumpPasses;rec.b=attachmentIndex;rec.c=(uint32_t)out.load|((uint32_t)out.store<<8)|((uint32_t)texture.descriptor.samples<<16);
   rec.d=(uint32_t)a.texture.pixelFormat;rec.tid=(uint32_t)texture.width;rec.cpu0=texture.height;
   rec.cpu1=texture.surface?IOSurfaceGetID(texture.surface):0;rec.tid2=(uint32_t)a.texture.sampleCount;tracePush(rec);
  }
  if(freezeWallpaperOn() && attachmentIndex<8) {
   auto output=[&](NBTexture *written) {
    if(written.surface && written.width*written.height>=2000000 &&
       (!self.wallpaperOutput || written.width*written.height>self.wallpaperOutput.width*self.wallpaperOutput.height))
     self.wallpaperOutput=written;
   };
   if(out.store==MTLStoreActionStore || out.store==MTLStoreActionStoreAndMultisampleResolve)
    output(out.texture==texture.handle?texture:(NBTexture *)a.resolveTexture);
   if(out.resolve_texture || resolveCopies.size()>copiesBefore)output((NBTexture *)a.resolveTexture);
  }
  return true;
 };
 // M4.7 Switch S5: Direct ivar read of MTLRenderPassDescriptorInternal skips nil attachment slots
 // without lazily allocating up to 9 MTLRenderPass*AttachmentDescriptorInternal ObjC objects per pass.
 id<MTLTexture> t0=nil;
 uint64_t color0Load=0;
 const m47_objc::RenderPassLayout &rl=m47_objc::renderPassLayout();
 bool usedFastLayout=false;
 if(rl.ok && d && object_getClass(d)==rl.descriptor) {
  void *arr=nullptr;
  memcpy(&arr,reinterpret_cast<const uint8_t *>((__bridge const void *)d)+rl.attachmentsAt,sizeof arr);
  if(arr && object_getClass((__bridge id)arr)==rl.array) {
   usedFastLayout=true;
   for(unsigned i=0;i<8;i++) {
    void *obj=nullptr;
    memcpy(&obj,static_cast<const uint8_t *>(arr)+rl.slotAt[i],sizeof obj);
    if(!obj)continue;
    if(object_getClass((__bridge id)obj)==rl.attachment[0]) {
     void *tex=nullptr;
     memcpy(&tex,static_cast<const uint8_t *>(obj)+rl.textureAt[0],sizeof tex);
     if(!tex)continue;
    }
    MTLRenderPassColorAttachmentDescriptor *c=(__bridge MTLRenderPassColorAttachmentDescriptor *)obj;
    if(!attachment(c,pass.colors[i],i)){[self refuse:@"foreign color attachment"];return nil;}
    if(pass.colors[i].texture) {
     const MTLClearColor cc=c.clearColor;
     pass.colors[i].clear[0]=cc.red;pass.colors[i].clear[1]=cc.green;pass.colors[i].clear[2]=cc.blue;pass.colors[i].clear[3]=cc.alpha;
     if(i==0){t0=c.texture;color0Load=pass.colors[0].load;}
    }
   }
   void *dObj=nullptr,*sObj=nullptr;
   memcpy(&dObj,static_cast<const uint8_t *>(arr)+rl.slotAt[8],sizeof dObj);
   if(dObj) {
    bool skip=false;
    if(object_getClass((__bridge id)dObj)==rl.attachment[1]) {
     void *tex=nullptr;
     memcpy(&tex,static_cast<const uint8_t *>(dObj)+rl.textureAt[1],sizeof tex);
     if(!tex)skip=true;
    }
    if(!skip) {
     MTLRenderPassDepthAttachmentDescriptor *da=(__bridge MTLRenderPassDepthAttachmentDescriptor *)dObj;
     if(!attachment(da,pass.depth,8)){[self refuse:@"foreign depth/stencil attachment"];return nil;}
     if(pass.depth.texture){pass.depth.clear[0]=da.clearDepth;pass.depth.resolve_filter=da.depthResolveFilter;}
    }
   }
   memcpy(&sObj,static_cast<const uint8_t *>(arr)+rl.slotAt[9],sizeof sObj);
   if(sObj) {
    bool skip=false;
    if(object_getClass((__bridge id)sObj)==rl.attachment[2]) {
     void *tex=nullptr;
     memcpy(&tex,static_cast<const uint8_t *>(sObj)+rl.textureAt[2],sizeof tex);
     if(!tex)skip=true;
    }
    if(!skip) {
     MTLRenderPassStencilAttachmentDescriptor *sa=(__bridge MTLRenderPassStencilAttachmentDescriptor *)sObj;
     if(!attachment(sa,pass.stencil,9)){[self refuse:@"foreign depth/stencil attachment"];return nil;}
     if(pass.stencil.texture){pass.stencil.clear[0]=sa.clearStencil;pass.stencil.resolve_filter=sa.stencilResolveFilter;}
    }
   }
  }
 }
 if(!usedFastLayout) {
  for(unsigned i=0;i<8;i++) {
   MTLRenderPassColorAttachmentDescriptor *c=d.colorAttachments[i];
   if(!attachment(c,pass.colors[i],i)){[self refuse:@"foreign color attachment"];return nil;}
   if(pass.colors[i].texture) {
    const MTLClearColor cc=c.clearColor;
    pass.colors[i].clear[0]=cc.red;pass.colors[i].clear[1]=cc.green;pass.colors[i].clear[2]=cc.blue;pass.colors[i].clear[3]=cc.alpha;
    if(i==0){t0=c.texture;color0Load=pass.colors[0].load;}
   }
  }
  MTLRenderPassDepthAttachmentDescriptor *da=d.depthAttachment;
  MTLRenderPassStencilAttachmentDescriptor *sa=d.stencilAttachment;
  if(!attachment(da,pass.depth,8) || !attachment(sa,pass.stencil,9)){[self refuse:@"foreign depth/stencil attachment"];return nil;}
  if(pass.depth.texture){pass.depth.clear[0]=da.clearDepth;pass.depth.resolve_filter=da.depthResolveFilter;}
  if(pass.stencil.texture){pass.stencil.clear[0]=sa.clearStencil;pass.stencil.resolve_filter=sa.stencilResolveFilter;}
 }
 pass.width=d.renderTargetWidth;pass.height=d.renderTargetHeight;pass.array_length=d.renderTargetArrayLength;pass.samples=singleSample() && d.defaultRasterSampleCount?1:d.defaultRasterSampleCount;
 pass.tile_width=d.tileWidth;pass.tile_height=d.tileHeight;pass.imageblock_sample_length=d.imageblockSampleLength;pass.threadgroup_memory_length=d.threadgroupMemoryLength;
 if(d.visibilityResultBuffer) {
  if(![(id)d.visibilityResultBuffer isKindOfClass:[NBBuffer class]]){[self refuse:@"foreign visibility result buffer"];return nil;}
  [self own:d.visibilityResultBuffer];
  pass.visibility=[(NBBuffer *)d.visibilityResultBuffer handle];
 }
 if(self.committed){[self refuse:@"renderCommandEncoder after commit"];return nil;}
 NmbCommandBuffer *handle=_handle;
 const uint64_t mkT0=_cpuProf.active?cpuProfNowNs():0;
 m47_pool::initOnce();
 NBRenderEncoder *encoder=[NBRenderEncoder new];
 encoder.commandBuffer=self;
 if(!resolveCopies.empty())encoder->_resolveCopies=new std::vector<SingleSampleCopy>(std::move(resolveCopies));
 if(!gEncodeThread || onEncodeQueue()) {
  NmbEncoder *eh=nmb_render_encoder_new(handle,&pass);
  if(!eh)[self refuse:[NSString stringWithFormat:@"renderCommandEncoder: %@",lastError()]];
  encoder->_handle=eh;
 } else if(__builtin_expect(!diagOn(),1)) {
  EncodeBatch *b=ensureBatch();
  b->pin(encoder);
  const NmbRenderPassDescriptor *passCopy=(const NmbRenderPassDescriptor *)b->allocData(&pass,sizeof pass);
  __unsafe_unretained NBCommandBuffer *cb=self;
  __unsafe_unretained NBRenderEncoder *enc=encoder;
  b->add([cb,enc,handle,passCopy]{
   NmbEncoder *eh=nmb_render_encoder_new(handle,passCopy);
   if(__builtin_expect(!eh,0))[cb refuse:[NSString stringWithFormat:@"renderCommandEncoder: %@",lastError()]];
   enc->_handle=eh;
  });
  if(b->count>=128)encodeFlush();
 } else {
  ENCODE(NmbEncoder *eh=nmb_render_encoder_new(handle,&pass);
         if(!eh)[self refuse:[NSString stringWithFormat:@"renderCommandEncoder: %@",lastError()]];
         encoder->_handle=eh);
 }
 if(_dumpPending.count) {
  if(!_dumpTargets)_dumpTargets=[NSMutableArray array];
  [_dumpTargets addObjectsFromArray:_dumpPending];encoder.dumpEntries=_dumpPending;_dumpPending=nil;
 }
 if(_cpuProf.active && mkT0) _cpuProf.objcMakeEncNs+=(cpuProfNowNs()-mkT0);
 {
  const NSUInteger samples=t0?t0.sampleCount:(NSUInteger)pass.samples;
  const uint32_t fallback=samples>=4?16:32;
  encoder->_tileW=pass.tile_width?(uint32_t)pass.tile_width:fallback;
  encoder->_tileH=pass.tile_height?(uint32_t)pass.tile_height:fallback;
 }
 const uint64_t big=t0 && (uint64_t)t0.width*t0.height>=2000000;
 if(big) {
  encoder->_targetW=(uint32_t)t0.width;encoder->_targetH=(uint32_t)t0.height;
  encoder->_scissor[0]=encoder->_scissor[1]=0;encoder->_scissor[2]=encoder->_targetW;encoder->_scissor[3]=encoder->_targetH;
 }
 encoder.passKey=(t0?(uint64_t)t0.pixelFormat:0)|(color0Load<<16)|
  (uint64_t)([(id)t0 isKindOfClass:[NBTexture class]] && ((NBTexture *)t0).surface?1:0)<<18|big<<19;
 return (id<MTLRenderCommandEncoder>)encoder;
}
- (void)addScheduledHandler:(MTLCommandBufferHandler)block {
 if(!block)return;
 MTLCommandBufferHandler copy=[block copy];
 bool already=false;
 {
  std::lock_guard<std::mutex> lock(_callbackLock);
  if(_schedulingDelivered)already=true;
  else [_scheduledHandlers addObject:copy];
 }
 if(already)dispatch_async(dispatch_get_global_queue(QOS_CLASS_DEFAULT,0),^{copy((id<MTLCommandBuffer>)self);});
}
- (void)addCompletedHandler:(MTLCommandBufferHandler)block {
 if(!block)return;
 MTLCommandBufferHandler copy=[block copy];
 bool already=false;
 {
  std::lock_guard<std::mutex> lock(_callbackLock);
  if(_completionDelivered)already=true;
  else [_completedHandlers addObject:copy];
 }
 if(already){
  dispatch_queue_t queue=_queue.completionQueue?:dispatch_get_global_queue(QOS_CLASS_DEFAULT,0);
  dispatch_async(queue,^{copy((id<MTLCommandBuffer>)self);});
 }
}
// A drawable (RenderBox's CAMetalLayer path) is presented once the GPU has written it: this runtime's scheduling comes before completion.
- (void)presentDrawable:(id<MTLDrawable>)drawable {[self addCompletedHandler:^(id<MTLCommandBuffer>){[drawable present];}];}
- (void)presentDrawable:(id<MTLDrawable>)drawable atTime:(CFTimeInterval)time {[self addCompletedHandler:^(id<MTLCommandBuffer>){[drawable presentAtTime:time];}];}
- (void)presentDrawable:(id<MTLDrawable>)drawable afterMinimumDuration:(CFTimeInterval)duration {
 [self addCompletedHandler:^(id<MTLCommandBuffer>){[drawable presentAfterMinimumDuration:duration];}];
}
- (void)enqueue {
 if(self.committed){[self refuse:@"enqueue after commit"];return;}
 encodeDrain();
 if(!nmb_command_buffer_enqueue(_handle))[self refuse:[@"enqueue: " stringByAppendingString:lastError()]];
}
- (void)event:(id<MTLEvent>)event value:(uint64_t)value signal:(bool)signal {
 if(![(id)event isKindOfClass:[NBEvent class]]){[self refuse:@"foreign event"];return;}
 if(self.committed){[self refuse:@"event encoded after commit"];return;}
 ENCODE(NmbEvent *handle=[(NBEvent *)event handle];
        if(!(signal?nmb_command_buffer_signal_event(self->_handle,handle,value):nmb_command_buffer_wait_event(self->_handle,handle,value)))
         [self refuse:[NSString stringWithFormat:@"%s: %@",signal?"encodeSignalEvent":"encodeWaitForEvent",lastError()]]);
}
- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value {[self event:event value:value signal:true];}
- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value {[self event:event value:value signal:false];}
// The runtime has submitted the work. Deliver scheduling without waiting for GPU completion.
- (void)didSchedule {
 {
  const uint64_t took=nowUs()-self.committedUs;
  std::lock_guard<std::mutex> lock(gCommitLock);
  CommitRecord &r=gCommitRing[self.commitIndex%32];
  if(r.index==self.commitIndex)r.scheduledUs=took;
 }
 NSArray *handlers=nil;
 bool leave=false;
 {
  std::lock_guard<std::mutex> lock(_callbackLock);
  if(!_schedulingDelivered){_schedulingDelivered=YES;leave=true;handlers=[_scheduledHandlers copy];[_scheduledHandlers removeAllObjects];}
 }
 // Run on the runtime's scheduled-handler thread, preserving its ordering and own-wait
 // deadlock checks. The queue's completionQueue routes completed handlers only.
 if(leave){
  for(MTLCommandBufferHandler block in handlers)block((id<MTLCommandBuffer>)self);
  dispatch_group_leave(self->_schedulingHandlers);
 }
}
// After completion (or a refusal): invalidate the CPU's view of imported surfaces, then completed handlers, once.
- (void)finish {
 DetailCommandScope commandScope(traceNumber);
 traceThread(3);
 frontStage(traceNumber,self.commitIndex,8);
 const uint64_t flushed=flushSurfaces(_surfaces);
 frontStage(traceNumber,self.commitIndex,9,flushed,(uint32_t)_surfaces.count);
 if(_dumpAppIndex) {
  if(self.status==MTLCommandBufferStatusCompleted)for(NSDictionary *read in _dumpPassReads)dumpPrint(_dumpAppIndex,read);
  else dumpWrite("native-metal dump cb %llu: pass snapshots failed: %s\n",(unsigned long long)_dumpAppIndex,self.error.localizedDescription.UTF8String?:"command refused");
  _dumpPassReads=nil;
 }
 if(freezeWallpaperOn() && !self.failedLocally && self.status==MTLCommandBufferStatusCompleted &&
    self.wallpaperOutput && encodedWork.draws) {
  std::lock_guard<std::recursive_mutex> guard(gWallpaperLock);
  if(!gWallpaperFrozenCommand) {
   gWallpaperFrozenOutput=self.wallpaperOutput;gWallpaperFrozenCommand=traceNumber;gWallpaperFrozenAt=nowUs();
   GLOG(@"native-metal: wallpaper frozen after completed command %llu surface %u; later GPU commits remain pending",
        (unsigned long long)traceNumber,IOSurfaceGetID(gWallpaperFrozenOutput.surface));
  }
 }
 if(_cpuProf.active && !self.failedLocally && _handle) {
  uint64_t m2vProf[24]={};
  if(nmb_command_buffer_cpu_prof(_handle,m2vProf) && m2vProf[23]) {
   cpuProfRecordCompleted(_cpuProf,m2vProf);
  }
 }
 // Actual GPU completion (or a local refusal that never submitted) is the
 // release point. A retained completed command must not pin every old frame.
 frontStage(traceNumber,self.commitIndex,10);
 [_surfaces removeAllObjects];[self disown];
 self.wallpaperOutput=nil;
 @synchronized(gInFlight){[gInFlight removeObject:self];}
 // Surfaces this command buffer kept alive may now have no other owner: their held imports go.
 trimHeldImports(false);
 frontStage(traceNumber,self.commitIndex,11);
 // A local refusal never reaches the runtime's completion: its runtime command buffer, which holds every resource its encoders
 // recorded, goes now, as Metal releases a failed command buffer's resources once it completes with its error, however long the
 // caller keeps the command buffer object. Every later answer of it is the frontend's (failedLocally).
 if(self.failedLocally) {
  std::lock_guard<std::mutex> guard(gRuntimeHandleLock);
  NmbCommandBuffer *handle=_handle;_handle=nullptr;
  nmb_command_buffer_release(handle);
 }
 NSArray *scheduledHandlers=nil;
 bool leaveScheduling=false;
 NSArray *completedHandlers;
 {
  std::lock_guard<std::mutex> lock(_callbackLock);
  // Metal guarantees scheduled handlers run (ordered before completed handlers) even when a command buffer
  // fails with MTLCommandBufferStatusError: ANGLE Metal (Electron/QQ) advances mScheduledSerial inside
  // addScheduledHandler: and blocks EGL_ClientWaitSyncKHR on it.
  if(!_schedulingDelivered){
   _schedulingDelivered=YES;leaveScheduling=true;
   scheduledHandlers=[_scheduledHandlers copy];[_scheduledHandlers removeAllObjects];
  }
  _completionDelivered=YES;
  completedHandlers=[_completedHandlers copy];[_completedHandlers removeAllObjects];
 }
 if(leaveScheduling){
  for(MTLCommandBufferHandler block in scheduledHandlers)block((id<MTLCommandBuffer>)self);
  dispatch_group_leave(self->_schedulingHandlers);
 }
 if(!watched.empty()) {
  // A command buffer refused before its commit never hashed its sources.
  for(const WatchedSource &source:watched)
   if(!self.failedLocally && hashSource(source.bytes,source.length)!=source.hash) {
    const uint64_t raced=++gSourcesRaced[source.surface];
    if(raced<=50 || raced%500==0)
     GLOG(@"native-metal: source-race %s %ux%u, rows %u bytes: rewritten while the GPU could read it (%llu of %llu such sources)",
           source.surface?"IOSurface":"no-copy buffer",source.width,source.height,source.row,(unsigned long long)raced,
           (unsigned long long)gSourcesWatched[source.surface].load());
   }
  watched.clear();[_sampled removeAllObjects];
 }
 // The runtime reports Vulkan's DeviceLost as Metal's code 11 (see -error).
 const bool lost=!self.failedLocally && nmb_command_buffer_metal_error_code(_handle)==11;
 void (^run)(void)=^{
  frontStage(self->traceNumber,self.commitIndex,12);
  DetailCommandScope commandScope(self->traceNumber);
  for(MTLCommandBufferHandler block in completedHandlers){DetailSpan timing(3,(uintptr_t)(__bridge void *)block,blockInvoke(block),true);block((id<MTLCommandBuffer>)self);}
  frontStage(self->traceNumber,self.commitIndex,13);
  dispatch_group_leave(self->_handlers);
  if(lost)endRenderServerAfterGpuLoss();
 };
 dispatch_queue_t queue=_queue.completionQueue;
 if(queue)dispatch_async(queue,run);else run();
 frontStage(traceNumber,self.commitIndex,14);
}
- (void)commit {
 MetalTimeScope mtlScope;
 if(self.committed){NBLOG(@"native-metal: commit twice");return;}
 self.committed=YES;
 self.committedUs=nowUs();
 commitCpu=threadCpuUs();commitTid=threadIdLow();
 {
  std::lock_guard<std::mutex> lock(gCommitLock);
  // Assign once under the same lock as publication. A concurrent commit cannot reuse this index.
  const uint32_t index=(uint32_t)(gCommits.fetch_add(1)+1);self.commitIndex=index;
  CommitRecord &r=gCommitRing[index%32];
  r={};r.index=index;r.committedUs=self.committedUs;r.ageUs=self.committedUs-createdUs;r.work=encodedWork;
 }
 dispatch_group_enter(_handlers);
 dispatch_group_enter(_schedulingHandlers);
 @synchronized(gInFlight){[gInFlight addObject:self];}
 frontStage(traceNumber,self.commitIndex,2);
 if(_cpuProf.active) {
  _cpuProf.callerCommitNs=cpuProfNowNs();
  _cpuProf.callerCpuCommitNs=cpuProfThreadCpuNs();
  _cpuProf.callerMetalNs=tCpuProfMetalNs-_cpuProf.metalStartNs;
  _cpuProf.objcNoteFmtNs=tCpuProfNoteFmtNs-_cpuProf.noteFmtStartNs;
  _cpuProf.objcFlushNs=tCpuProfFlushNs-_cpuProf.flushStartNs;
  _cpuProf.objcFlushCalls=tCpuProfFlushCalls-_cpuProf.flushCallsStart;
  _cpuProf.objcEndEncFlushes=tCpuProfEndEncFlushes-_cpuProf.endEncFlushStart;
 }
 ENCODE([self submit]);
 encodeFlush();
}
// The runtime's half of a commit, on the encoding thread after the command buffer's encoders.
- (void)submit {
 DetailCommandScope commandScope(traceNumber);
 frontStage(traceNumber,self.commitIndex,3);
 std::unique_lock<std::recursive_mutex> wallpaperLock(gWallpaperLock,std::defer_lock);
 if(freezeWallpaperOn()) {
  wallpaperLock.lock();
  if(gWallpaperFrozenCommand) {
   ++gWallpaperParked;
   // gInFlight and the runtime queue lease retain this pending command and its
   // resources. No GPU commit, scheduled callback or completed callback is made.
   return;
  }
  ++gWallpaperAllowed;
 }
 if(self.nativePresentation && !self.encodeFailure && !nmb_command_buffer_native_presentation(_handle))
  [self refuse:[@"native presentation: " stringByAppendingString:lastError()]];
 if(!self.encodeFailure) {
  frontStage(traceNumber,self.commitIndex,4);
  const uint64_t fsT0=_cpuProf.active?cpuProfNowNs():0;
  const uint64_t flushed=flushSurfaces(_surfaces);
  if(_cpuProf.active) {
   _cpuProf.flushSurfacesNs+=(cpuProfNowNs()-fsT0);
   if(onEncodeQueue()) {
    const uint64_t wNow=cpuProfNowNs(),cNow=cpuProfThreadCpuNs();
    if(gEncProf.curBatchWallStartNs && wNow>=gEncProf.curBatchWallStartNs) {
     gEncProf.wallNs+=(wNow-gEncProf.curBatchWallStartNs);
     gEncProf.curBatchWallStartNs=wNow;
    }
    if(gEncProf.curBatchCpuStartNs && cNow>=gEncProf.curBatchCpuStartNs) {
     gEncProf.cpuNs+=(cNow-gEncProf.curBatchCpuStartNs);
     gEncProf.curBatchCpuStartNs=cNow;
    }
    _cpuProf.encQueueWaitNs=gEncProf.queueWaitNs-gEncProf.snapQueueWaitNs;
    _cpuProf.encWallNs=gEncProf.wallNs-gEncProf.snapWallNs;
    _cpuProf.encCpuNs=gEncProf.cpuNs-gEncProf.snapCpuNs;
    _cpuProf.encBatches=(gEncProf.batches-gEncProf.snapBatches)+1;
    gEncProf.snapQueueWaitNs=gEncProf.queueWaitNs;
    gEncProf.snapWallNs=gEncProf.wallNs;
    gEncProf.snapCpuNs=gEncProf.cpuNs;
    gEncProf.snapBatches=gEncProf.batches+1;
   }
  }
  frontStage(traceNumber,self.commitIndex,5,flushed,(uint32_t)_surfaces.count);
  if(gLogTextures)dumpSurfacesOnce(_surfaces,_resourceOwners);
  for(WatchedSource &source:watched){source.hash=hashSource(source.bytes,source.length);gSourcesWatched[source.surface]++;}
  // Completion owns this reference; the runtime orders the non-owning scheduled callback before it.
  void *context=(__bridge_retained void *)self;
  const uint64_t appIndex=self.dumpReadback?0:gAppCommits.fetch_add(1)+1;
  const auto range=dumpRange();
  const bool capture=appIndex && range.first && appIndex>=range.first && appIndex<(uint64_t)range.first+range.second;
  if(capture && dumpAtPassEnd()){self.dumpAppIndex=appIndex;dumpReadback(self,appIndex);}
  frontStage(traceNumber,self.commitIndex,6);
  if(nmb_command_buffer_on_completed(_handle,completed,context) &&
     nmb_command_buffer_on_scheduled(_handle,scheduled,context) && nmb_command_buffer_commit(_handle)) {
   frontStage(traceNumber,self.commitIndex,7);
   self.submitted=YES;
   if(capture && !dumpAtPassEnd())dumpReadback(self,appIndex);
   [self fireEarly];return;
  }
  (void)CFBridgingRelease(context);   // refused registration/commit cannot call the registered handlers
  [self refuse:[@"commit: " stringByAppendingString:lastError()]];
 }
 self.failedLocally=YES;gCommitFailures++;
 self.submitted=YES;
 dispatch_async(dispatch_get_global_queue(QOS_CLASS_DEFAULT,0),^{[self finish];});
}
- (void)fireEarly {
 if(!earlyEligible || encodedWork.passes==0 || !earlyOn())return;
 NSArray *handlers;
 {std::lock_guard<std::mutex> lock(_callbackLock);handlers=[_completedHandlers copy];[_completedHandlers removeAllObjects];}
 if(!handlers.count)return;
 dispatch_queue_t queue=_queue.completionQueue?:dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE,0);
 dispatch_async(queue,^{for(MTLCommandBufferHandler block in handlers)block((id<MTLCommandBuffer>)self);});
}
- (void)waitUntilCompleted {
 if(!self.committed)return;
 encodeDrain();
 const uint64_t began=nowUs();
 // As Metal's waitUntilCompleted: until the command buffer completes, with an error when the GPU was restarted under it (the kernel's
 // hangcheck ends a hang and the client whose work hung sees its device lost), never after a fixed time.
 if(!self.failedLocally && nmb_command_buffer_wait(_handle,0)!=0) {
  gWaitTimeouts++;
  NBLOG(@"native-metal: completion wait failed (status %llu)",(unsigned long long)nmb_command_buffer_status(_handle));
 }
 const uint32_t cpuStart=threadCpuUs();
 dispatch_group_wait(_handlers,DISPATCH_TIME_FOREVER);
 {
  TraceRec rec={};rec.type=2;rec.t0=began;rec.t1=nowUs();rec.tid=threadIdLow();rec.a=(uint32_t)(uintptr_t)__builtin_return_address(0);
  rec.cpu0=cpuStart;rec.cpu1=threadCpuUs();traceNote(rec.tid);tracePush(rec);
 }
 noteWaitCaller((uint64_t)__builtin_return_address(0)&0xfffffffffull,(uint64_t)__builtin_return_address(0),nowUs()-began);
 gTimeWaitCompleted.add(began);
}
- (void)waitUntilScheduled {
 if(!self.committed)return;
 encodeDrain();
 const uint64_t began=nowUs();
 if(!self.failedLocally && !nmb_command_buffer_wait_scheduled(_handle)){
  NBLOG(@"native-metal: waitUntilScheduled refused: %@",lastError());return;
 }
 const uint32_t cpuStart=threadCpuUs();
 dispatch_group_wait(_schedulingHandlers,DISPATCH_TIME_FOREVER);
 if(!self.failedLocally && waitSchedSurfaceEnabled() && !isRenderServer() && self.nativePresentation) {
  // Non-WS command buffer wrote an IOSurface (e.g. CAMetalLayer presentsWithTransaction=YES).
  // Wait for GPU completion directly via nmb_command_buffer_wait() so WindowServer (ring=0)
  // cannot sample an in-flight ring=1 IOSurface, without blocking on _handlers.
  if(nmb_command_buffer_wait(_handle,0)!=0)
   NBLOG(@"native-metal: waitUntilScheduled(surface) wait refused: %@",lastError());
 }
 {
  TraceRec rec={};rec.type=3;rec.t0=began;rec.t1=nowUs();rec.tid=threadIdLow();rec.a=(uint32_t)(uintptr_t)__builtin_return_address(0);
  rec.cpu0=cpuStart;rec.cpu1=threadCpuUs();traceNote(rec.tid);tracePush(rec);
 }
 gTimeWaitScheduled.add(began);
}
@end
// The scanout client: before it copies an offered frame, the GPU work committed up to then must be done.
extern "C" void NBWaitInFlight(uint64_t beforeUs) {
 if(!earlyOn())return;
 NSArray *pending;@synchronized(gInFlight){pending=gInFlight.allObjects;}
 for(NBCommandBuffer *commandBuffer in pending)
  if(commandBuffer.committed && !commandBuffer.failedLocally && commandBuffer.committedUs<=beforeUs)nmb_command_buffer_wait(commandBuffer.handle,0);
}
static void scheduled(void *context) {[(__bridge NBCommandBuffer *)context didSchedule];}
// The runtime's completion: the command buffer's own reference, taken at commit, is given back here.
static void completed(void *context) {
 gCompleted++;
 NBCommandBuffer *commandBuffer=(__bridge_transfer NBCommandBuffer *)context;
 if(iconMetalTrace() && !commandBuffer.failedLocally &&
    (commandBuffer->encodedWork.draws || commandBuffer->encodedWork.dispatches)) {
  static std::atomic<unsigned> sampled{0};
  if(sampled.load(std::memory_order_relaxed)<8 && sampled.fetch_add(1,std::memory_order_relaxed)<8) {
   const auto &work=commandBuffer->encodedWork;
   char text[88];
   snprintf(text,sizeof(text),"metal-work cb=%u st=%llu pass=%u draw=%u dispatch=%u px=%llu",
     (unsigned)commandBuffer.commitIndex,(unsigned long long)nmb_command_buffer_status(commandBuffer.handle),
     work.passes,work.draws,work.dispatches,(unsigned long long)work.pixels);
   iconMetalText(text);
  }
 }
 {
  const uint64_t took=nowUs()-commandBuffer.committedUs;
  {
   const bool frame=commandBuffer->encodedWork.pixels>=2000000;
   histAdd(frame?gHistFrameGpu:gHistOtherGpu,took);
   if(frame)histAdd(gHistFrameEncode,commandBuffer.committedUs-commandBuffer->createdUs);
  }
  gTimeEncodeToCommit.count++;gTimeEncodeToCommit.total+=took;
  uint64_t seen=gTimeEncodeToCommit.slowest.load();while(took>seen && !gTimeEncodeToCommit.slowest.compare_exchange_weak(seen,took)){}
  std::lock_guard<std::mutex> lock(gCommitLock);
  CommitRecord &r=gCommitRing[commandBuffer.commitIndex%32];
  if(r.index==commandBuffer.commitIndex) {
   r.callbackUs=took;
   {
    traceStartWriter();traceNote(commandBuffer->createTid);
    if(commandBuffer->commitTid!=commandBuffer->createTid)traceNote(commandBuffer->commitTid);
    TraceRec rec={};rec.type=1;rec.idx=r.index;rec.t0=commandBuffer->createdUs;rec.t1=r.committedUs;rec.t2=r.scheduledUs>=0?r.committedUs+(uint64_t)r.scheduledUs:0;
    rec.t3=r.committedUs+took;rec.a=r.work.passes;rec.b=r.work.draws;rec.c=(uint32_t)(r.work.pixels>>10);rec.d=r.work.blits;
    rec.tid=commandBuffer->createTid;rec.cpu0=commandBuffer->createCpu;rec.cpu1=commandBuffer->commitCpu;rec.tid2=commandBuffer->commitTid;
    tracePush(rec);
   }
   if(r.work.passes>0 && r.work.pixels>0) {
    FrameAttribution &a=gAttribution;
    const uint64_t interval=a.prevCommitUs?r.committedUs-a.prevCommitUs:0;
    if(interval && interval<200000) {
     FrameAttribution::Bin &b=a.bins[interval<11000?0:interval<16700?1:interval<33000?2:3];
     b.n++;b.sumI+=interval;b.sumPg+=a.prevCtcUs;b.sumEnc+=r.ageUs;b.sumKpx+=a.prevKpx;
     b.sumRes+=(int64_t)interval-(int64_t)a.prevCtcUs-(int64_t)r.ageUs;
     if(a.prevKpx>30000)b.heavy++;
    }
    a.prevCommitUs=r.committedUs;a.prevCtcUs=took;a.prevKpx=r.work.pixels>>10;
   }
  }
 }
 [commandBuffer finish];
}

@implementation NBQueue
- (instancetype)init {
 if((self=[super init])) {
  std::lock_guard<std::mutex> lock(gPriorityLock);
  gQueuePriorities.add(_priority);auto p=gQueuePriorities.aggregate();nbForwardPriority(p.foreground,p.background);
 }
 return self;
}
- (void)dealloc {
 DetailSpan timing(18,(uintptr_t)_handle);
 nmb_queue_release(_handle);
 std::lock_guard<std::mutex> lock(gPriorityLock);
 gQueuePriorities.remove(_priority);auto p=gQueuePriorities.aggregate();nbForwardPriority(p.foreground,p.background);
}
- (id<MTLCommandBuffer>)commandBuffer {
 NmbCommandBuffer *handle=nmb_command_buffer_new(_handle);
 if(!handle){NBLOG(@"native-metal: commandBuffer refused: %@",lastError());return nil;}
 NBCommandBuffer *commandBuffer=[NBCommandBuffer new];commandBuffer.handle=handle;commandBuffer.queue=self;return (id<MTLCommandBuffer>)commandBuffer;
}
- (id<MTLCommandBuffer>)commandBufferWithUnretainedReferences {return [self commandBuffer];}
- (void)setSubmissionQueue:(dispatch_queue_t)queue {(void)queue;}   // submission happens on the caller's thread here
// setCompletionQueue: is the property's setter.
// Forward the current aggregate for this process's shared Vulkan queue.
- (BOOL)updatePriority:(NSUInteger)value background:(BOOL)background {
 if(value>5 || !NBQueuePriorities::valid((uint32_t)value,background))return NO;
 std::lock_guard<std::mutex> lock(gPriorityLock);
 const auto old=_priority;gQueuePriorities.remove(old);
 if(background)_priority.background=(uint32_t)value;else _priority.foreground=(uint32_t)value;
 gQueuePriorities.add(_priority);const auto effective=gQueuePriorities.aggregate();
 const bool accepted=nbForwardPriority(effective.foreground,effective.background);
 if(accepted)return YES;
 gQueuePriorities.remove(_priority);_priority=old;gQueuePriorities.add(old);return NO;
}
- (BOOL)setGPUPriority:(NSUInteger)priority {return [self updatePriority:priority background:NO];}
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority {return [self updatePriority:priority background:YES];}
- (NSUInteger)getGPUPriority {std::lock_guard<std::mutex> lock(gPriorityLock);return _priority.foreground;}
- (NSUInteger)getBackgroundGPUPriority {std::lock_guard<std::mutex> lock(gPriorityLock);return _priority.background;}
- (id<MTLCommandBuffer>)commandBufferWithDescriptor:(MTLCommandBufferDescriptor *)d {(void)d;return [self commandBuffer];}
@end

// ---- the device ----
template <typename T> static T failWith(NSError **error,NSString *what,T value) {
 static std::atomic<int> told{0};
 if(told.fetch_add(1)<64)NBLOG(@"native-metal: %@ refused: %@",what,lastError());else noteProblem([NSString stringWithFormat:@"%@: %@",what,lastError()]);
 if(error)*error=nbError([NSString stringWithFormat:@"%@: %@",what,lastError()]);
 return value;
}
// Which of QuartzCore's paths asked for a pipeline (int-153: every one was made synchronously on its render thread and no generic pipeline
// was ever asked for): its return addresses as offsets from its image header (header 0x189429000 in the 21H461 cache, so offset +
// 0x189429000 is the address in that image's disassembly), the global feature flags it ORs into every context's flags, and its
// CA_DISABLE_GENERIC_SHADERS, CA_FORCE_GENERIC_SHADERS and CA_DISABLE_PRECOMPILED_PIPELINES debug options (ca_debug_options +0x55..0x57,
// read only where dladdr places that address in QuartzCore).
static std::string quartzCoreCallers() {
 void *frames[24];const int n=backtrace(frames,24);
 std::string out="qc";char item[32];unsigned kept=0;uintptr_t header=0;
 for(int i=0;i<n && kept<8;i++) {
  Dl_info info{};
  if(!dladdr(frames[i],&info) || !info.dli_fname || !strstr(info.dli_fname,"/QuartzCore"))continue;
  header=(uintptr_t)info.dli_fbase;
  snprintf(item,sizeof item," %lx",(unsigned long)((uintptr_t)frames[i]-header));out+=item;++kept;
 }
 // The context's own flags (int-154: the draws never took the generic path, which only bit 18 of MetalContext +0x1a0 or the debug byte
 // can cause, and the debug byte was 0). MetalContext::create_pipeline_state (header +0x143000) saves its caller's x19 at fp-8, and its
 // caller MetalContext::draw keeps `this` in x19: the frame record whose return address is +0x143214 links to that frame. Read with
 // vm_read so a different stack layout reports ctx=? instead of faulting.
 if(header) {
  uintptr_t fp=(uintptr_t)__builtin_frame_address(0),ctx=0;
  for(unsigned depth=0;fp && depth<24;++depth) {
   uintptr_t record[2]={};vm_size_t got=0;
   if(vm_read_overwrite(mach_task_self(),fp,sizeof record,(vm_address_t)record,&got)!=KERN_SUCCESS || got!=sizeof record)break;
   if(record[1]-header==0x143214) {
    uintptr_t saved=0;
    if(record[0] && vm_read_overwrite(mach_task_self(),record[0]-8,sizeof saved,(vm_address_t)&saved,&got)==KERN_SUCCESS)ctx=saved;
    break;
   }
   if(record[0]<=fp)break;
   fp=record[0];
  }
  uint32_t flags[2]={};vm_size_t got=0;
  if(ctx && vm_read_overwrite(mach_task_self(),ctx+0x1a0,4,(vm_address_t)&flags[0],&got)==KERN_SUCCESS &&
     vm_read_overwrite(mach_task_self(),ctx+0xb3c,4,(vm_address_t)&flags[1],&got)==KERN_SUCCESS) {
   snprintf(item,sizeof item," ctx=%x/%x",flags[0],flags[1]);out+=item;
  } else out+=" ctx=?";
 }
 static auto global=(uint32_t (*)(void))dlsym(RTLD_DEFAULT,"CARenderGetGlobalFeatureFlags");
 snprintf(item,sizeof item," global=%x",global?global():0xffffffffu);out+=item;
 if(header) {
  const uintptr_t options=header+(0x1f491b3c5ull-0x189429000ull);
  Dl_info info{};
  if(dladdr((void *)options,&info) && info.dli_fname && strstr(info.dli_fname,"/QuartzCore") && (uintptr_t)info.dli_fbase==header) {
   const volatile uint8_t *b=(const volatile uint8_t *)options;
   snprintf(item,sizeof item," dbg=%u%u%u",b[0],b[1],b[2]);out+=item;
  } else out+=" dbg=?";
 }
 return out;
}
// What a creation cost beyond its wall time (int-156: a translation the host does in 6 ms took 665 ms on the tablet, whose single core is
// as fast): this thread's CPU time (user and system, microseconds) and the task's page faults, page-ins and context switches. A creation
// whose CPU time is near its wall time computed; one whose faults are many paid the 4 KiB fault path; one far below it waited.
struct NBCost {
 uint64_t user=0,system=0;int64_t faults=0,pageins=0,switches=0;
 static NBCost now() {
  NBCost c;thread_basic_info_data_t t{};mach_msg_type_number_t n=THREAD_BASIC_INFO_COUNT;mach_port_t self=mach_thread_self();
  if(thread_info(self,THREAD_BASIC_INFO,(thread_info_t)&t,&n)==KERN_SUCCESS) {
   c.user=(uint64_t)t.user_time.seconds*1000000+t.user_time.microseconds;c.system=(uint64_t)t.system_time.seconds*1000000+t.system_time.microseconds;
  }
  mach_port_deallocate(mach_task_self(),self);
  task_events_info_data_t e{};n=TASK_EVENTS_INFO_COUNT;
  if(task_info(mach_task_self(),TASK_EVENTS_INFO,(task_info_t)&e,&n)==KERN_SUCCESS){c.faults=e.faults;c.pageins=e.pageins;c.switches=e.csw;}
  return c;
 }
 std::string since(const NBCost &b) const {
  char text[128];snprintf(text,sizeof text," cpu=%llu sys=%llu flt=%lld pin=%lld csw=%lld",(unsigned long long)(user+system-b.user-b.system),
      (unsigned long long)(system-b.system),(long long)(faults-b.faults),(long long)(pageins-b.pageins),(long long)(switches-b.switches));
  return text;
 }
};
// One journal line of a render pipeline creation begun at `began` (microseconds), `refused` its refusal or null. The label is the
// caller's name for the pipeline (QuartzCore's: its spec's encoded name).
static void journalRenderPipeline(MTLRenderPipelineDescriptor *d,uint64_t began,const char *refused,const std::string &cost) {
 if(gJournalPath.empty())return;
 const uint64_t ended=nowUs();uint64_t tid=0;pthread_threadid_np(nullptr,&tid);
 char head[256];
 snprintf(head,sizeof head,"R t=%llu tid=%llu main=%d us=%llu ok=%d samples=%lu topo=%lu ds=%lu/%lu",(unsigned long long)((began-gJournalBegan)/1000),
     (unsigned long long)tid,pthread_main_np(),(unsigned long long)(ended-began),refused?0:1,(unsigned long)d.rasterSampleCount,
     (unsigned long)d.inputPrimitiveTopology,(unsigned long)d.depthAttachmentPixelFormat,(unsigned long)d.stencilAttachmentPixelFormat);
 std::string line=head;
 line+=cost;
 line+=" label=";line+=d.label.length?d.label.UTF8String:"-";
 for(unsigned i=0;i<8;i++) {
  MTLRenderPipelineColorAttachmentDescriptor *a=d.colorAttachments[i];if(a.pixelFormat==MTLPixelFormatInvalid)continue;
  snprintf(head,sizeof head," c%u=%lu:%lu:%d:%lu:%lu:%lu:%lu:%lu:%lu",i,(unsigned long)a.pixelFormat,(unsigned long)a.writeMask,(int)a.blendingEnabled,
      (unsigned long)a.sourceRGBBlendFactor,(unsigned long)a.destinationRGBBlendFactor,(unsigned long)a.rgbBlendOperation,(unsigned long)a.sourceAlphaBlendFactor,
      (unsigned long)a.destinationAlphaBlendFactor,(unsigned long)a.alphaBlendOperation);
  line+=head;
 }
 if(MTLVertexDescriptor *v=d.vertexDescriptor)for(unsigned i=0;i<31;i++) {
  MTLVertexAttributeDescriptor *a=v.attributes[i];if(a.format==MTLVertexFormatInvalid)continue;
  MTLVertexBufferLayoutDescriptor *l=v.layouts[a.bufferIndex<31?a.bufferIndex:0];
  snprintf(head,sizeof head," a%u=%lu:%lu:%lu:%lu:%lu:%lu",i,(unsigned long)a.format,(unsigned long)a.offset,(unsigned long)a.bufferIndex,(unsigned long)l.stride,
      (unsigned long)l.stepFunction,(unsigned long)l.stepRate);
  line+=head;
 }
 NBFunction *vf=[(id)d.vertexFunction isKindOfClass:[NBFunction class]]?(NBFunction *)d.vertexFunction:nil;
 NBFunction *ff=[(id)d.fragmentFunction isKindOfClass:[NBFunction class]]?(NBFunction *)d.fragmentFunction:nil;
 line+=" | v ";line+=vf?vf.name.UTF8String:"-";line+=" ";line+=vf?vf.constantsText:"";
 line+=" | f ";line+=ff?ff.name.UTF8String:"-";line+=" ";line+=ff?ff.constantsText:"";
 if(refused){line+=" | refused ";line+=refused;}
 line+=" | ";line+=quartzCoreCallers();
 for(char &c:line)if(c=='\n')c=' ';
 journal(line);
}
static void journalComputePipeline(NBFunction *fn,NSString *label,uint64_t began,const char *refused,const std::string &cost) {
 if(gJournalPath.empty())return;
 const uint64_t ended=nowUs();uint64_t tid=0;pthread_threadid_np(nullptr,&tid);
 char head[256];
 snprintf(head,sizeof head,"C t=%llu tid=%llu main=%d us=%llu ok=%d",
     (unsigned long long)((began-gJournalBegan)/1000),(unsigned long long)tid,pthread_main_np(),
     (unsigned long long)(ended-began),refused?0:1);
 std::string line=head;
 line+=cost;
 line+=" label=";line+=(label && label.length)?label.UTF8String:"-";
 line+=" | k ";line+=(fn && fn.name.length)?fn.name.UTF8String:"-";line+=" ";line+=fn?fn.constantsText:"";
 if(refused){line+=" | refused ";line+=refused;}
 line+=" | ";line+=quartzCoreCallers();
 for(char &c:line)if(c=='\n')c=' ';
 journal(line);
}
// A render pipeline descriptor in the bridge's form; false, with the error, for a function of another device.
// A render descriptor with the storage its linked-function arrays point into (it outlives every call that reads the descriptor).
struct NBRenderDescriptor : NmbRenderPipelineDescriptor {std::vector<NmbFunction *> linked[4];};
static bool linkedHandles(NSArray<id<MTLFunction>> *functions,std::vector<NmbFunction *> &out);
static bool renderDescriptor(MTLRenderPipelineDescriptor *d,NBRenderDescriptor *p,NSError **error) {
 if(![(id)d.vertexFunction isKindOfClass:[NBFunction class]] || (d.fragmentFunction && ![(id)d.fragmentFunction isKindOfClass:[NBFunction class]])) {
  if(error)*error=nbError(@"foreign function");return false;
 }
 if(![(NBFunction *)d.vertexFunction handle] || (d.fragmentFunction && ![(NBFunction *)d.fragmentFunction handle])) {
  if(error)*error=nbError(@"a Core Image kernel function is only stitched");return false;
 }
 p->vertex=[(NBFunction *)d.vertexFunction handle];p->fragment=d.fragmentFunction?[(NBFunction *)d.fragmentFunction handle]:nullptr;
 // Each stage's visible functions (MTLRenderPipelineDescriptor vertexLinkedFunctions/fragmentLinkedFunctions): RenderBox's fragment
 // functions call custom_blend through them; without them the runtime refused the pipeline (MissingInput LinkedFunction) and the render
 // server aborted in CA::OGL::MetalContext::create_pipeline_state.
 MTLLinkedFunctions *stages[2]={d.vertexLinkedFunctions,d.fragmentLinkedFunctions};
 for(unsigned stage=0;stage<2;++stage) {
  MTLLinkedFunctions *linked=stages[stage];
  if(linked.binaryFunctions.count || linked.groups.count) {
   if(error)*error=nbError(@"render binary/grouped linked functions are not implemented");return false;
  }
  if(!linkedHandles(linked.functions,p->linked[stage*2]) || !linkedHandles(linked.privateFunctions,p->linked[stage*2+1])) {
   if(error)*error=nbError(@"foreign linked function");return false;
  }
 }
 p->vertex_linked=p->linked[0].data();p->vertex_linked_count=p->linked[0].size();
 p->vertex_private_linked=p->linked[1].data();p->vertex_private_linked_count=p->linked[1].size();
 p->fragment_linked=p->linked[2].data();p->fragment_linked_count=p->linked[2].size();
 p->fragment_private_linked=p->linked[3].data();p->fragment_private_linked_count=p->linked[3].size();
 for(unsigned i=0;i<8;i++) {
  MTLRenderPipelineColorAttachmentDescriptor *a=d.colorAttachments[i];
  const uint64_t fmt=isXr10Format((uint64_t)a.pixelFormat)?xr10Carrier((uint64_t)a.pixelFormat):(uint64_t)a.pixelFormat;
  p->colors[i]={fmt,(uint64_t)a.writeMask,(uint64_t)a.blendingEnabled,(uint64_t)a.sourceRGBBlendFactor,(uint64_t)a.destinationRGBBlendFactor,
      (uint64_t)a.rgbBlendOperation,(uint64_t)a.sourceAlphaBlendFactor,(uint64_t)a.destinationAlphaBlendFactor,(uint64_t)a.alphaBlendOperation};
 }
 p->depth_format=d.depthAttachmentPixelFormat;p->stencil_format=d.stencilAttachmentPixelFormat;p->samples=singleSample()?1:d.rasterSampleCount;
 p->topology=d.inputPrimitiveTopology;p->rasterization=d.rasterizationEnabled;
 if(MTLVertexDescriptor *v=d.vertexDescriptor) {
  for(unsigned i=0;i<31;i++) {
   MTLVertexAttributeDescriptor *a=v.attributes[i];if(a.format==MTLVertexFormatInvalid)continue;
   p->vertex_inputs=1;p->attributes[i]={(uint64_t)a.format,a.offset,a.bufferIndex};
   if(a.bufferIndex<31){MTLVertexBufferLayoutDescriptor *l=v.layouts[a.bufferIndex];p->layouts[a.bufferIndex]={l.stride,(uint64_t)l.stepFunction,l.stepRate};}
  }
 }
 // A post-tessellation vertex function's pipeline draws patches with the descriptor's tessellation state (GFXBench's Car Chase).
 if(nmb_function_patch_type(p->vertex)!=MTLPatchTypeNone)
  p->tessellation={1,d.maxTessellationFactor,(uint64_t)d.tessellationPartitionMode,(uint64_t)d.tessellationFactorFormat,
      (uint64_t)d.tessellationFactorStepFunction,(uint64_t)d.tessellationOutputWindingOrder,(uint64_t)d.tessellationControlPointIndexType,
      (uint64_t)d.tessellationFactorScaleEnabled};
 if(gDumpTessellation && p->tessellation.tessellates) {
  NSMutableString *line=[NSMutableString stringWithFormat:@"=== native-metal tessellation pipeline %@: vertex %@ fragment %@ patch type %llu control points %llu "
   @"max factor %lu partition %lu factor format %lu step %lu winding %lu index type %lu scale %d\n",d.label,d.vertexFunction.name,d.fragmentFunction.name,
   (unsigned long long)nmb_function_patch_type(p->vertex),(unsigned long long)nmb_function_patch_control_point_count(p->vertex),
   (unsigned long)d.maxTessellationFactor,(unsigned long)d.tessellationPartitionMode,(unsigned long)d.tessellationFactorFormat,
   (unsigned long)d.tessellationFactorStepFunction,(unsigned long)d.tessellationOutputWindingOrder,(unsigned long)d.tessellationControlPointIndexType,
   d.tessellationFactorScaleEnabled];
  if(MTLVertexDescriptor *v=d.vertexDescriptor)for(unsigned i=0;i<31;i++) {
   MTLVertexAttributeDescriptor *a=v.attributes[i];if(a.format==MTLVertexFormatInvalid)continue;
   MTLVertexBufferLayoutDescriptor *l=v.layouts[a.bufferIndex];
   [line appendFormat:@"    attribute %u format %lu offset %lu buffer %lu stride %lu step %lu rate %lu\n",i,(unsigned long)a.format,(unsigned long)a.offset,
    (unsigned long)a.bufferIndex,(unsigned long)l.stride,(unsigned long)l.stepFunction,(unsigned long)l.stepRate];
  }
  dumpText(line);
 }
 return true;
}
// NATIVE_METAL_DUMP_CB: a render pipeline's functions, color formats (b blends, m its write mask), depth format and vertex layout
// (attribute=format@offset/buffer, layout=stride/step/rate), for its draws' lines.
static NSString *renderDumpInfo(MTLRenderPipelineDescriptor *d) {
 if(dumpRange().first) {
  NBFunction *vertex=[(id)d.vertexFunction isKindOfClass:[NBFunction class]]?(NBFunction *)d.vertexFunction:nil;
  NBFunction *fragment=[(id)d.fragmentFunction isKindOfClass:[NBFunction class]]?(NBFunction *)d.fragmentFunction:nil;
  dumpWrite("native-metal dump pipeline %s | v %s source %s %s | f %s source %s %s\n",d.label.UTF8String?:"-",
      vertex.name.UTF8String?:"-",vertex.sourceName.UTF8String?:"-",vertex?vertex.constantsText.c_str():"",
      fragment.name.UTF8String?:"-",fragment.sourceName.UTF8String?:"-",fragment?fragment.constantsText.c_str():"");
  if(vertex)dumpShaderFunction(vertex);if(fragment)dumpShaderFunction(fragment);
 }
 NSMutableString *s=[NSMutableString stringWithFormat:@"%@ v=%@ f=%@",d.label?:@"-",d.vertexFunction.name?:@"-",d.fragmentFunction.name?:@"-"];
 for(unsigned i=0;i<8;i++) {
  MTLRenderPipelineColorAttachmentDescriptor *a=d.colorAttachments[i];if(a.pixelFormat==MTLPixelFormatInvalid)continue;
  [s appendFormat:@" c%u=f%lu%@",i,(unsigned long)a.pixelFormat,a.blendingEnabled?@"b":@""];
  if(a.writeMask!=MTLColorWriteMaskAll)[s appendFormat:@"m%lu",(unsigned long)a.writeMask];
 }
 if(d.depthAttachmentPixelFormat)[s appendFormat:@" d=f%lu",(unsigned long)d.depthAttachmentPixelFormat];
 if(d.stencilAttachmentPixelFormat)[s appendFormat:@" s=f%lu",(unsigned long)d.stencilAttachmentPixelFormat];
 if(d.rasterSampleCount>1)[s appendFormat:@" samples %lu",(unsigned long)d.rasterSampleCount];
 if(!d.rasterizationEnabled)[s appendString:@" no rasterization"];
 if(MTLVertexDescriptor *v=d.vertexDescriptor)for(unsigned i=0;i<31;i++) {
  MTLVertexAttributeDescriptor *a=v.attributes[i];if(a.format==MTLVertexFormatInvalid)continue;
  MTLVertexBufferLayoutDescriptor *l=v.layouts[a.bufferIndex];
  [s appendFormat:@" a%u=%lu@%lu/b%lu=%lu/%lu/%lu",i,(unsigned long)a.format,(unsigned long)a.offset,(unsigned long)a.bufferIndex,
   (unsigned long)l.stride,(unsigned long)l.stepFunction,(unsigned long)l.stepRate];
 }
 return s;
}

// ---- pipeline reflection ----
// The `reflection:` of a pipeline's creation, from the runtime's JSON (nmb_*_pipeline_reflection): subclasses of Metal's own reflection
// classes (MTLArgument, which also answers MTLBinding's selectors, MTLStructType, MTLStructMember, MTLArrayType, MTLPointerType,
// MTLTextureReferenceType and the pipeline reflections), so a caller's class checks pass and a getter not answered here is the base
// class's. GFXBench's NGL engine (Aztec Ruins) reads every uniform's offset and every texture's index from it: without it, it binds
// nothing and every draw reads zeros.
@class NBStructType,NBArrayType,NBPointerType,NBTextureReferenceType;
static NSUInteger reflectionValue(NSDictionary *json,NSString *key) {return [json[key] unsignedIntegerValue];}
static NBStructType *reflectionStruct(NSDictionary *json);
static NBArrayType *reflectionArray(NSDictionary *json);
static NBPointerType *reflectionPointer(NSDictionary *json);
static NBTextureReferenceType *reflectionTexture(NSDictionary *json);
@interface NBTextureReferenceType : MTLTextureReferenceType
@property(nonatomic,strong) NSDictionary *json;
@end
@implementation NBTextureReferenceType
- (MTLDataType)dataType {return MTLDataTypeTexture;}
- (MTLDataType)textureDataType {return (MTLDataType)reflectionValue(_json,@"dataType");}
- (MTLTextureType)textureType {return (MTLTextureType)reflectionValue(_json,@"textureType");}
- (MTLBindingAccess)access {return (MTLBindingAccess)reflectionValue(_json,@"access");}
- (BOOL)isDepthTexture {return [_json[@"depth"] boolValue];}
@end
@interface NBPointerType : MTLPointerType
@property(nonatomic,strong) NSDictionary *json;
@end
@implementation NBPointerType
- (MTLDataType)dataType {return MTLDataTypePointer;}
- (MTLDataType)elementType {return (MTLDataType)reflectionValue(_json,@"elementType");}
- (MTLBindingAccess)access {return (MTLBindingAccess)reflectionValue(_json,@"access");}
- (NSUInteger)alignment {return reflectionValue(_json,@"alignment");}
- (NSUInteger)dataSize {return reflectionValue(_json,@"size");}
- (BOOL)elementIsArgumentBuffer {return [_json[@"argumentBuffer"] boolValue];}
- (MTLStructType *)elementStructType {return (MTLStructType *)reflectionStruct(_json[@"struct"]);}
- (MTLArrayType *)elementArrayType {return (MTLArrayType *)reflectionArray(_json[@"array"]);}
@end
@interface NBArrayType : MTLArrayType
@property(nonatomic,strong) NSDictionary *json;
@end
@implementation NBArrayType
- (MTLDataType)dataType {return MTLDataTypeArray;}
- (MTLDataType)elementType {return (MTLDataType)reflectionValue(_json,@"elementType");}
- (NSUInteger)arrayLength {return reflectionValue(_json,@"length");}
- (NSUInteger)stride {return reflectionValue(_json,@"stride");}
- (NSUInteger)argumentIndexStride {return reflectionValue(_json,@"argumentIndexStride");}
- (MTLStructType *)elementStructType {return (MTLStructType *)reflectionStruct(_json[@"struct"]);}
- (MTLArrayType *)elementArrayType {return (MTLArrayType *)reflectionArray(_json[@"array"]);}
- (MTLPointerType *)elementPointerType {return (MTLPointerType *)reflectionPointer(_json[@"pointer"]);}
- (MTLTextureReferenceType *)elementTextureReferenceType {return (MTLTextureReferenceType *)reflectionTexture(_json[@"texture"]);}
@end
@interface NBStructMember : MTLStructMember
@property(nonatomic,strong) NSDictionary *json;
@end
@implementation NBStructMember
- (NSString *)name {return _json[@"name"];}
- (NSUInteger)offset {return reflectionValue(_json,@"offset");}
- (MTLDataType)dataType {return (MTLDataType)reflectionValue(_json,@"dataType");}
- (NSUInteger)argumentIndex {return reflectionValue(_json,@"argumentIndex");}
- (MTLStructType *)structType {return (MTLStructType *)reflectionStruct(_json[@"struct"]);}
- (MTLArrayType *)arrayType {return (MTLArrayType *)reflectionArray(_json[@"array"]);}
- (MTLPointerType *)pointerType {return (MTLPointerType *)reflectionPointer(_json[@"pointer"]);}
- (MTLTextureReferenceType *)textureReferenceType {return (MTLTextureReferenceType *)reflectionTexture(_json[@"texture"]);}
@end
@interface NBStructType : MTLStructType
@property(nonatomic,strong) NSArray *memberList;
@end
@implementation NBStructType
- (MTLDataType)dataType {return MTLDataTypeStruct;}
- (NSArray<MTLStructMember *> *)members {return _memberList;}
- (MTLStructMember *)memberByName:(NSString *)name {
 for(NBStructMember *member in _memberList)if([member.name isEqualToString:name])return member;
 return nil;
}
@end
static NBStructType *reflectionStruct(NSDictionary *json) {
 if(![json isKindOfClass:[NSDictionary class]])return nil;
 NSMutableArray *members=[NSMutableArray array];
 for(NSDictionary *m in json[@"members"]){NBStructMember *member=[NBStructMember new];member.json=m;[members addObject:member];}
 NBStructType *type=[NBStructType new];type.memberList=members;return type;
}
static NBArrayType *reflectionArray(NSDictionary *json) {
 if(![json isKindOfClass:[NSDictionary class]])return nil;
 NBArrayType *type=[NBArrayType new];type.json=json;return type;
}
static NBPointerType *reflectionPointer(NSDictionary *json) {
 if(![json isKindOfClass:[NSDictionary class]])return nil;
 NBPointerType *type=[NBPointerType new];type.json=json;return type;
}
static NBTextureReferenceType *reflectionTexture(NSDictionary *json) {
 if(![json isKindOfClass:[NSDictionary class]])return nil;
 NBTextureReferenceType *type=[NBTextureReferenceType new];type.json=json;return type;
}
// One argument: MTLArgument's getters, and MTLBinding's (with MTLBufferBinding's, MTLTextureBinding's and MTLThreadgroupBinding's),
// whose `type` values are MTLArgumentType's.
@interface NBArgument : MTLArgument
@property(nonatomic,strong) NSDictionary *json;
@property(nonatomic,strong) NBStructType *madeStruct;   // made once: callers walk its members by identity
@end
@implementation NBArgument
- (NSString *)name {return _json[@"name"];}
- (MTLArgumentType)type {return (MTLArgumentType)reflectionValue(_json,@"type");}
- (MTLBindingAccess)access {return (MTLBindingAccess)reflectionValue(_json,@"access");}
- (NSUInteger)index {return reflectionValue(_json,@"index");}
- (BOOL)isActive {return [_json[@"used"] boolValue];}
- (BOOL)isUsed {return self.isActive;}
- (BOOL)isArgument {return [_json[@"argument"] boolValue];}
- (NSUInteger)bufferAlignment {return reflectionValue(_json[@"buffer"],@"alignment");}
- (NSUInteger)bufferDataSize {return reflectionValue(_json[@"buffer"],@"size");}
- (MTLDataType)bufferDataType {return (MTLDataType)reflectionValue(_json[@"buffer"],@"dataType");}
- (MTLStructType *)bufferStructType {
 if(!_madeStruct)_madeStruct=reflectionStruct(_json[@"buffer"][@"struct"]);
 return _madeStruct;
}
- (MTLPointerType *)bufferPointerType {return (MTLPointerType *)reflectionPointer(_json[@"buffer"][@"pointer"]);}
- (NSUInteger)threadgroupMemoryAlignment {return reflectionValue(_json[@"threadgroup"],@"alignment");}
- (NSUInteger)threadgroupMemoryDataSize {return reflectionValue(_json[@"threadgroup"],@"size");}
- (MTLTextureType)textureType {return (MTLTextureType)reflectionValue(_json[@"texture"],@"textureType");}
- (MTLDataType)textureDataType {return (MTLDataType)reflectionValue(_json[@"texture"],@"dataType");}
- (BOOL)isDepthTexture {return [_json[@"texture"][@"depth"] boolValue];}
- (NSUInteger)arrayLength {return _json[@"texture"]?reflectionValue(_json[@"texture"],@"arrayLength"):1;}
- (NSString *)description {return [NSString stringWithFormat:@"<NBArgument %@ type %lu index %lu>",self.name,(unsigned long)self.type,(unsigned long)self.index];}
@end
@interface NBRenderPipelineReflection : MTLRenderPipelineReflection
@property(nonatomic,strong) NSArray *vertexList,*fragmentList;
@end
@implementation NBRenderPipelineReflection
- (NSArray *)vertexArguments {return _vertexList;}
- (NSArray *)fragmentArguments {return _fragmentList;}
- (NSArray *)tileArguments {return @[];}
- (NSArray *)vertexBindings {return _vertexList;}
- (NSArray *)fragmentBindings {return _fragmentList;}
- (NSArray *)tileBindings {return @[];}
- (NSArray *)objectBindings {return @[];}
- (NSArray *)meshBindings {return @[];}
@end
@interface NBComputePipelineReflection : MTLComputePipelineReflection
@property(nonatomic,strong) NSArray *argumentList;
@end
@implementation NBComputePipelineReflection
- (NSArray *)arguments {return _argumentList;}
- (NSArray *)bindings {return _argumentList;}
@end
// The runtime's JSON as objects (nil, with the reason logged, for a refusal).
static NSDictionary *reflectionJSON(NmbReflection *reflection,const char *what) {
 if(!reflection){NBLOG(@"native-metal: %s reflection refused: %@",what,lastError());return nil;}
 const char *text=nmb_reflection_json(reflection);
 NSData *data=text?[NSData dataWithBytes:text length:strlen(text)]:nil;
 NSDictionary *json=data?[NSJSONSerialization JSONObjectWithData:data options:0 error:nil]:nil;
 nmb_reflection_release(reflection);
 if(![json isKindOfClass:[NSDictionary class]]){NBLOG(@"native-metal: %s reflection is not JSON",what);return nil;}
 return json;
}
static NSArray *reflectionArguments(NSArray *bindings) {
 NSMutableArray *arguments=[NSMutableArray array];
 for(NSDictionary *b in bindings)if([b isKindOfClass:[NSDictionary class]]){NBArgument *argument=[NBArgument new];argument.json=b;[arguments addObject:argument];}
 return arguments;
}
// Metal answers a reflection where the options ask for argument or buffer type information.
static bool wantsReflection(MTLPipelineOption options) {return options&(MTLPipelineOptionArgumentInfo|MTLPipelineOptionBufferTypeInfo);}
static id renderReflection(const NmbRenderPipelineDescriptor *p) {
 NSDictionary *json=reflectionJSON(nmb_render_pipeline_reflection(p),"render pipeline");
 if(!json)return nil;
 NBRenderPipelineReflection *reflection=[NBRenderPipelineReflection new];
 reflection.vertexList=reflectionArguments(json[@"vertex"]);reflection.fragmentList=reflectionArguments(json[@"fragment"]);
 return reflection;
}
static id computeReflection(const NmbComputePipelineDescriptor *p) {
 NSDictionary *json=reflectionJSON(nmb_compute_pipeline_reflection(p),"compute pipeline");
 if(!json)return nil;
 NBComputePipelineReflection *reflection=[NBComputePipelineReflection new];reflection.argumentList=reflectionArguments(json[@"bindings"]);
 return reflection;
}

// ---- heaps ----
// Metal heaps over the runtime's: an automatic heap places each resource, a placement heap takes an offset. Resources made from one keep it
// alive (their `heap`); a heap's resources share its storage mode, CPU cache mode and (here) hazard tracking mode.
// DroidVM's texture layout (newTextureLayoutWithDescriptor:isHeapOrBufferBacked:): a block-compressed format's blocks row after row,
// each level after the one before, each slice's chain of levels after the slice before. Its watermark names it, so data ImageIO laid
// out for another GPU's layout is refused rather than read as this one.
typedef struct {uint64_t words[2];} DVMLayoutWatermark;
static bool dvmBlockFormat(MTLPixelFormat format, NSUInteger &bytes, NSUInteger &width, NSUInteger &height) {
 switch(format){
#define DVM_ASTC(W,H) case MTLPixelFormatASTC_##W##x##H##_sRGB: case MTLPixelFormatASTC_##W##x##H##_LDR: case MTLPixelFormatASTC_##W##x##H##_HDR: \
  bytes=16;width=W;height=H;return true;
 DVM_ASTC(4,4) DVM_ASTC(5,4) DVM_ASTC(5,5) DVM_ASTC(6,5) DVM_ASTC(6,6) DVM_ASTC(8,5) DVM_ASTC(8,6) DVM_ASTC(8,8) DVM_ASTC(10,5) DVM_ASTC(10,6)
 DVM_ASTC(10,8) DVM_ASTC(10,10) DVM_ASTC(12,10) DVM_ASTC(12,12)
#undef DVM_ASTC
 case MTLPixelFormatETC2_RGB8: case MTLPixelFormatETC2_RGB8_sRGB: case MTLPixelFormatETC2_RGB8A1: case MTLPixelFormatETC2_RGB8A1_sRGB:
 case MTLPixelFormatEAC_R11Unorm: case MTLPixelFormatEAC_R11Snorm:
 case MTLPixelFormatBC1_RGBA: case MTLPixelFormatBC1_RGBA_sRGB: case MTLPixelFormatBC4_RUnorm: case MTLPixelFormatBC4_RSnorm:
  bytes=8;width=height=4;return true;
 case MTLPixelFormatEAC_RG11Unorm: case MTLPixelFormatEAC_RG11Snorm: case MTLPixelFormatEAC_RGBA8: case MTLPixelFormatEAC_RGBA8_sRGB:
 case MTLPixelFormatBC2_RGBA: case MTLPixelFormatBC2_RGBA_sRGB: case MTLPixelFormatBC3_RGBA: case MTLPixelFormatBC3_RGBA_sRGB:
 case MTLPixelFormatBC5_RGUnorm: case MTLPixelFormatBC5_RGSnorm: case MTLPixelFormatBC6H_RGBFloat: case MTLPixelFormatBC6H_RGBUfloat:
 case MTLPixelFormatBC7_RGBAUnorm: case MTLPixelFormatBC7_RGBAUnorm_sRGB:
  bytes=16;width=height=4;return true;
 default:return false;
 }
}
@interface DVMLinearTextureLayout : NSObject
+ (instancetype)layoutWithDescriptor:(MTLTextureDescriptor *)d;
- (NSUInteger)size;
- (void)upload:(const uint8_t *)memory into:(id<MTLTexture>)texture;
@end
@implementation DVMLinearTextureLayout {
 NSUInteger _block,_bw,_bh,_width,_height,_depth,_levels,_slices,_chain;
}
+ (instancetype)layoutWithDescriptor:(MTLTextureDescriptor *)d {
 NSUInteger bytes=0,width=0,height=0;
 if(!d||!dvmBlockFormat(d.pixelFormat,bytes,width,height))return nil;
 DVMLinearTextureLayout *layout=[self new];
 layout->_block=bytes;layout->_bw=width;layout->_bh=height;
 layout->_width=std::max<NSUInteger>(d.width,1);layout->_height=std::max<NSUInteger>(d.height,1);
 layout->_depth=d.textureType==MTLTextureType3D?std::max<NSUInteger>(d.depth,1):1;
 layout->_levels=std::max<NSUInteger>(d.mipmapLevelCount,1);
 const bool cube=d.textureType==MTLTextureTypeCube||d.textureType==MTLTextureTypeCubeArray;
 layout->_slices=std::max<NSUInteger>(d.arrayLength,1)*(cube?6:1);
 for(NSUInteger level=0;level<layout->_levels;level++)layout->_chain+=[layout imageBytes:level]*[layout levelDepth:level];
 static std::atomic<bool> told{false};
 if(!told.exchange(true))NBLOG(@"native-metal: texture layouts are DroidVM's linear ones (block-compressed formats; format %lu first)",(unsigned long)d.pixelFormat);
 return layout;
}
- (NSUInteger)levelDepth:(NSUInteger)level {return std::max<NSUInteger>(_depth>>level,1);}
- (NSUInteger)blocksAcross:(NSUInteger)level {return (std::max<NSUInteger>(_width>>level,1)+_bw-1)/_bw;}
- (NSUInteger)blocksDown:(NSUInteger)level {return (std::max<NSUInteger>(_height>>level,1)+_bh-1)/_bh;}
- (NSUInteger)rowBytes:(NSUInteger)level {return [self blocksAcross:level]*_block;}
- (NSUInteger)imageBytes:(NSUInteger)level {return [self rowBytes:level]*[self blocksDown:level];}
- (NSUInteger)offsetOfSlice:(NSUInteger)slice level:(NSUInteger)level {
 NSUInteger at=slice*_chain;
 for(NSUInteger l=0;l<level;l++)at+=[self imageBytes:l]*[self levelDepth:l];
 return at;
}
- (NSUInteger)size {return _chain*_slices;}
- (NSUInteger)alignment {return 16384;}
- (MTLSize)copyGranularity {return MTLSizeMake(_bw,_bh,1);}
- (DVMLayoutWatermark)watermark {
 static const char mark[16]={'D','r','o','i','d','V','M',' ','l','i','n','e','a','r',' ','1'};
 DVMLayoutWatermark watermark;
 memcpy(&watermark,mark,sizeof watermark);
 return watermark;
}
- (void)initializeTextureMemory:(void *)memory {(void)memory;}
- (void)finalizeTextureMemory:(void *)memory {(void)memory;}
// The region's blocks between the texture memory and linear bytes (rows of blockBytes, images of rows), clipped to the level.
- (void)move:(MTLRegion)region slice:(NSUInteger)slice level:(NSUInteger)level memory:(uint8_t *)memory linear:(uint8_t *)linear
    rowBytes:(NSUInteger)rowBytes imageBytes:(NSUInteger)imageBytes toMemory:(bool)toMemory {
 if(!memory||!linear||slice>=_slices||level>=_levels)return;
 const NSUInteger across=[self blocksAcross:level],down=[self blocksDown:level],depth=[self levelDepth:level];
 const NSUInteger bx=region.origin.x/_bw,by=region.origin.y/_bh;
 if(bx>=across||by>=down||region.origin.z>=depth)return;
 const NSUInteger bw=std::min((region.origin.x+region.size.width+_bw-1)/_bw,across)-bx;
 const NSUInteger bh=std::min((region.origin.y+region.size.height+_bh-1)/_bh,down)-by;
 const NSUInteger bd=std::min<NSUInteger>(region.origin.z+std::max<NSUInteger>(region.size.depth,1),depth)-region.origin.z;
 const NSUInteger row=[self rowBytes:level],image=[self imageBytes:level];
 uint8_t *base=memory+[self offsetOfSlice:slice level:level];
 for(NSUInteger z=0;z<bd;z++)
  for(NSUInteger y=0;y<bh;y++){
   uint8_t *texel=base+(region.origin.z+z)*image+(by+y)*row+bx*_block;
   uint8_t *line=linear+z*imageBytes+y*rowBytes;
   if(toMemory)memcpy(texel,line,bw*_block);else memcpy(line,texel,bw*_block);
  }
}
- (void)copyFromLinearBytes:(const void *)bytes linearOffset:(NSUInteger)offset linearBytesPerRow:(NSUInteger)rowBytes
       linearBytesPerImage:(NSUInteger)imageBytes toTextureMemory:(void *)memory textureSlice:(NSUInteger)slice
              textureLevel:(NSUInteger)level textureRegion:(MTLRegion)region {
 if(!bytes)return;
 [self move:region slice:slice level:level memory:(uint8_t *)memory linear:(uint8_t *)bytes+offset rowBytes:rowBytes imageBytes:imageBytes toMemory:true];
}
- (void)copyFromTextureMemory:(const void *)memory textureSlice:(NSUInteger)slice textureLevel:(NSUInteger)level textureRegion:(MTLRegion)region
                toLinearBytes:(void *)bytes linearOffset:(NSUInteger)offset linearBytesPerRow:(NSUInteger)rowBytes
          linearBytesPerImage:(NSUInteger)imageBytes {
 if(!bytes)return;
 [self move:region slice:slice level:level memory:(uint8_t *)memory linear:(uint8_t *)bytes+offset rowBytes:rowBytes imageBytes:imageBytes toMemory:false];
}
// Texture memory in this layout copied into a texture, every slice's every level.
- (void)upload:(const uint8_t *)memory into:(id<MTLTexture>)texture {
 for(NSUInteger slice=0;slice<_slices;slice++)
  for(NSUInteger level=0;level<_levels;level++){
   const MTLRegion region=MTLRegionMake3D(0,0,0,std::max<NSUInteger>(_width>>level,1),std::max<NSUInteger>(_height>>level,1),[self levelDepth:level]);
   [texture replaceRegion:region mipmapLevel:level slice:slice withBytes:memory+[self offsetOfSlice:slice level:level]
              bytesPerRow:[self rowBytes:level] bytesPerImage:[self imageBytes:level]];
  }
}
@end
// The deallocator of the memory a texture was made over, run when the texture goes.
@interface DVMMemoryRelease : NSObject
- (instancetype)initWithBytes:(void *)bytes length:(NSUInteger)length deallocator:(void (^)(void *,NSUInteger))deallocator;
@end
@implementation DVMMemoryRelease {
 void *_bytes;NSUInteger _length;void (^_deallocator)(void *,NSUInteger);
}
- (instancetype)initWithBytes:(void *)bytes length:(NSUInteger)length deallocator:(void (^)(void *,NSUInteger))deallocator {
 if((self=[super init])){_bytes=bytes;_length=length;_deallocator=[deallocator copy];}
 return self;
}
- (void)dealloc {DetailSpan timing(21,(uintptr_t)_bytes,blockInvoke(_deallocator),true);if(_deallocator)_deallocator(_bytes,_length);}
@end
static char dvmMemoryReleaseKey;

@implementation NBHeap {
 uint8_t _purgeCounted;   // as NBBuffer's
}
- (BOOL)keepForCommand:(NmbCommandBuffer *)command {return nmb_command_buffer_keep(command,_handle,5);}
- (BOOL)purgeHold:(BOOL)hold {if(hold)return nmb_heap_hold(_handle);nmb_heap_unhold(_handle);return NO;}
- (void)dealloc {DetailSpan timing(19,(uintptr_t)_handle);if(_purgeCounted)countPurgeable(_purgeCounted,0,nmb_heap_size(_handle));nmb_heap_release(_handle);}
- (NSUInteger)size {return nmb_heap_size(_handle);}
- (NSUInteger)usedSize {return nmb_heap_used_size(_handle);}
- (NSUInteger)currentAllocatedSize {return nmb_heap_allocated_size(_handle);}
- (NSUInteger)maxAvailableSizeWithAlignment:(NSUInteger)alignment {return nmb_heap_max_available_size(_handle,alignment);}
- (MTLResourceOptions)resourceOptions {return _options;}
- (MTLStorageMode)storageMode {return (MTLStorageMode)((_options&MTLResourceStorageModeMask)>>MTLResourceStorageModeShift);}
- (MTLCPUCacheMode)cpuCacheMode {return (MTLCPUCacheMode)((_options&MTLResourceCPUCacheModeMask)>>MTLResourceCPUCacheModeShift);}
- (MTLHazardTrackingMode)hazardTrackingMode {return (MTLHazardTrackingMode)((_options&MTLResourceHazardTrackingModeMask)>>MTLResourceHazardTrackingModeShift);}
- (MTLHeapType)type {return _heapType;}
- (uint64_t)protectionOptions {return 0;}
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
 return notePurgeable(2,nmb_heap_set_purgeable_state(_handle,state),state,[self size],_purgeCounted,"heap");
}
- (id<MTLBuffer>)bufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options offset:(uint64_t)offset {
 NmbBuffer *handle=nmb_heap_new_buffer(_handle,length,options,offset);
 if(!handle){NBLOG(@"native-metal: heap buffer refused: %@",lastError());return nil;}
 NBBuffer *buffer=[NBBuffer new];buffer.handle=handle;buffer.options=options;buffer.parentHeap=(id<MTLHeap>)self;
 buffer.heapOffset=offset==UINT64_MAX?0:offset;return (id<MTLBuffer>)buffer;
}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {return [self bufferWithLength:length options:options offset:UINT64_MAX];}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options offset:(NSUInteger)offset {
 return [self bufferWithLength:length options:options offset:offset];
}
- (id<MTLTexture>)textureWithDescriptor:(MTLTextureDescriptor *)d offset:(uint64_t)offset {
 NmbTextureDescriptor descriptor;if(!textureDescriptor(d,&descriptor))return nil;
 if(isXr10Format(descriptor.format))descriptor.format=xr10Carrier(descriptor.format);
 NmbTexture *handle=nmb_heap_new_texture(_handle,&descriptor,offset);
 // An automatic heap promises its textures no shared memory, only a place: one the heap cannot take is made on its own, so the caller
 // (Core Image's intermediate images, iconservicesagent, i-33765e1ad) gets a texture instead of nil, which it dereferenced. A placement
 // heap's texture aliases the memory at its offset; that one stays refused.
 if(!handle) {
  // The tail (what a client's problem row keeps) is the arithmetic: the texture's answered size and alignment against the heap's size,
  // used size and room at that alignment.
  NSString *why=lastError();
  uint64_t answer[2]={0,0};
  (void)nmb_device_heap_texture_size_and_align(gDevice,&descriptor,answer);
  GLOG(@"native-metal: heap texture refused: %@ | fmt %lu %lux%lu L%lu type %lu needs %#llx@%#llx heap %#lx used %#lx room %#lx usage %#lx options %#lx optimized %d descriptor %p",why,
        (unsigned long)d.pixelFormat,(unsigned long)d.width,(unsigned long)d.height,(unsigned long)d.mipmapLevelCount,
        (unsigned long)_heapType,(unsigned long long)answer[0],(unsigned long long)answer[1],(unsigned long)nmb_heap_size(_handle),
        (unsigned long)nmb_heap_used_size(_handle),(unsigned long)nmb_heap_max_available_size(_handle,answer[1]?answer[1]:1),
        (unsigned long)d.usage,(unsigned long)d.resourceOptions,(int)d.allowGPUOptimizedContents,d);
  if(offset!=UINT64_MAX)return nil;
  handle=nmb_texture_new(gDevice,&descriptor);
  if(!handle){NBLOG(@"native-metal: texture (fmt %lu %lux%lu, %lu levels) refused: %@",(unsigned long)d.pixelFormat,(unsigned long)d.width,(unsigned long)d.height,(unsigned long)d.mipmapLevelCount,lastError());return nil;}
 }
 NBTexture *texture=[NBTexture new];texture.handle=handle;nmb_texture_describe(handle,&descriptor);texture.descriptor=descriptor;
 if(isPvrtc(d.pixelFormat))texture.pvrtc=(uint32_t)d.pixelFormat;
 else if(isXr10Format(d.pixelFormat))texture.xr10=(uint32_t)d.pixelFormat;
 texture.parentHeap=(id<MTLHeap>)self;texture.heapOffset=offset==UINT64_MAX?0:offset;return (id<MTLTexture>)texture;
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)d {return [self textureWithDescriptor:d offset:UINT64_MAX];}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)d offset:(NSUInteger)offset {return [self textureWithDescriptor:d offset:offset];}
@end
// Apple's SPI resource groups name resources for cache hints (encodeCacheHintTag:/Finalize:); a group only keeps its resources alive.
@interface NBResourceGroup : NBObject
@property(nonatomic,strong) NSArray *resources;
@end
@implementation NBResourceGroup
@end

// Creation and archive population must use the same complete supported descriptor.
// The handles of a linked-function list, false for one the frontend did not make.
static bool linkedHandles(NSArray<id<MTLFunction>> *functions,std::vector<NmbFunction *> &out) {
 for(id<MTLFunction> f in functions){if(![(id)f isKindOfClass:[NBFunction class]] || ![(NBFunction *)f handle])return false;out.push_back([(NBFunction *)f handle]);}
 return true;
}

// A refused pipeline's function again with every constant it declares and was not given set to zero (nil: not the reason, or no
// library). Counted in gZeroRest.
static unsigned gZeroRest;
static NBFunction *zeroRestFunction(NBFunction *f) {
 NSString *why=lastError();
 if(!f.library || ![why containsString:@"FunctionConstant"])return nil;
 NBFunction *rebuilt=(NBFunction *)[f.library nb_newFunctionWithName:f.sourceName?:f.name constantValues:f.constantValues zeroRest:YES error:nil];
 if(rebuilt) {
  if(![f.name isEqualToString:rebuilt.name]) {
   if(rebuilt.handle && !nmb_function_set_specialized_name(rebuilt.handle,f.name.UTF8String))return nil;
   rebuilt.name=f.name;
  }
  gZeroRest++;
 }
 return rebuilt;
}
// The handles `p` points at live in `linked` and `privateLinked`, which outlive its use.
static bool computeDescriptor(MTLComputePipelineDescriptor *d,NmbComputePipelineDescriptor *p,std::vector<NmbFunction *> &linkedStore,
                              std::vector<NmbFunction *> &privateStore,NSError **error) {
 if(!d || ![(id)d.computeFunction isKindOfClass:[NBFunction class]] || ![(NBFunction *)d.computeFunction handle]){if(error)*error=nbError(@"foreign compute function");return false;}
 // Metal may materialize empty stage/linked descriptors on access. Preserve the
 // default meaning while refusing state this frontend cannot yet represent.
 MTLStageInputOutputDescriptor *stage=d.stageInputDescriptor;
 bool empty=!stage || (stage.indexType==MTLIndexTypeUInt16 && stage.indexBufferIndex==0);
 for(NSUInteger index=0;stage && index<31;++index) {
  MTLAttributeDescriptor *a=stage.attributes[index];MTLBufferLayoutDescriptor *b=stage.layouts[index];
  empty=empty && a.format==MTLAttributeFormatInvalid && !a.offset && !a.bufferIndex && !b.stride &&
        b.stepFunction==MTLStepFunctionPerVertex && b.stepRate==1;
 }
 if(!empty){if(error)*error=nbError(@"compute stage inputs are not implemented");return false;}
 MTLLinkedFunctions *linked=d.linkedFunctions;
 if(linked.binaryFunctions.count || linked.groups.count || d.preloadedLibraries.count || d.insertLibraries.count) {
  if(error)*error=nbError(@"compute binary/grouped linked functions and dynamic libraries are not implemented");return false;
 }
 if(!linkedHandles(linked.functions,linkedStore) || !linkedHandles(linked.privateFunctions,privateStore)) {
  if(error)*error=nbError(@"foreign linked function");return false;
 }
 p->linked=linkedStore.data();p->linked_count=linkedStore.size();
 p->private_linked=privateStore.data();p->private_linked_count=privateStore.size();
 p->function=[(NBFunction *)d.computeFunction handle];p->max_threads=d.maxTotalThreadsPerThreadgroup;
 p->multiple_of_execution_width=d.threadGroupSizeIsMultipleOfThreadExecutionWidth;p->indirect=d.supportIndirectCommandBuffers;
 p->max_call_stack_depth=d.maxCallStackDepth;p->adding_binary_functions=d.supportAddingBinaryFunctions;
 for(NSUInteger index=0;index<31;++index)p->mutability[index]=d.buffers[index].mutability;
 return true;
}

// ---- binary archives ----
@interface NBBinaryArchive : NBObject
@property(nonatomic) NmbBinaryArchive *handle;
@end
@implementation NBBinaryArchive
- (void)dealloc {DetailSpan timing(20,(uintptr_t)_handle);nmb_binary_archive_release(_handle);}
- (NSUInteger)options {return 0;}
- (BOOL)addRenderPipelineFunctionsWithDescriptor:(MTLRenderPipelineDescriptor *)d error:(NSError **)error {
 auto *p=new NBRenderDescriptor();
 const bool ok=renderDescriptor(d,p,error) && nmb_binary_archive_add_render(_handle,p);delete p;
 if(!ok)return failWith<BOOL>(error,@"archive render pipeline",NO);
 if(error)*error=nil;return YES;
}
- (BOOL)addComputePipelineFunctionsWithDescriptor:(MTLComputePipelineDescriptor *)d error:(NSError **)error {
 NmbComputePipelineDescriptor p={};std::vector<NmbFunction *> linked,privateLinked;
 if(!computeDescriptor(d,&p,linked,privateLinked,error))return NO;
 if(!nmb_binary_archive_add_compute_descriptor(_handle,&p))return failWith<BOOL>(error,@"archive compute pipeline",NO);
 if(error)*error=nil;return YES;
}
- (BOOL)serializeToURL:(NSURL *)url error:(NSError **)error {
 if(!url.isFileURL){if(error)*error=nbError(@"a file URL is required");return NO;}
 if(!nmb_binary_archive_serialize(_handle,url.fileSystemRepresentation))return failWith<BOOL>(error,@"archive serialize",NO);
 if(error)*error=nil;return YES;
}
@end

static bool pipelineArchives(NSArray *list,std::vector<NmbBinaryArchive *> &archives,NSError **error) {
 for(id archive in list) {
  if(![archive isKindOfClass:[NBBinaryArchive class]]){if(error)*error=nbError(@"foreign binary archive");return false;}
  archives.push_back([(NBBinaryArchive *)archive handle]);
 }
 return true;
}

// The target's own _MTLDevice method that writes stitching graphs as the DAG text Metal's compiler reads (the base class of the device).
@protocol NBOriginalStitching
- (NSString *)newDagStringWithGraphs:(NSArray<MTLFunctionStitchingGraph *> *)graphs;
@end
@interface NBDeviceMethods : NSObject
@end
static void fillBaseLimits(id device);
@implementation NBDeviceMethods
- (NSString *)name {return gName;}
// MPSCore reads the GPU core count of every Apple GPU family (no count: no MPS device, and its image cache is nil); the Adreno's
// shader processors count as eight cores, which only sizes MPS's kernel choices.
- (NSUInteger)gpuCoreCount {return 8;}
// A texture over a buffer starts where a linear texture may: the texel-buffer alignment the runtime answers for the linear one.
- (NSUInteger)minimumTextureBufferAlignmentForPixelFormat:(NSUInteger)format {
 return ((NSUInteger (*)(id,SEL,NSUInteger))objc_msgSend)(self,sel_registerName("minimumLinearTextureAlignmentForPixelFormat:"),format);
}
// SPI: the row alignment a texture over an IOSurface needs (unanswered it was 0, a divisor for its callers). Core Image
// (CIMetalTextureCreateFromPaddedIOSurface) and Metal's stride check refuse a surface whose rows are not a multiple of it, and
// IOSurfaceCreate and CGBitmapContext align 8-bit four-channel rows to 16 or 32 bytes (SF Symbol rasterization in IconFoundation:
// 72x52 at 288 bytes, 36x26 and 38x38 at 160): answering the linear alignment (64) dropped those glyphs. A texture over a buffer
// whose rows the device's linear image does not take is the runtime's copy (check_over), so 16 is safe; the runtime answer is the
// same (capabilities::IOSURFACE_ROW_ALIGNMENT). Linear textures over buffers keep the device's linear alignment.
- (NSUInteger)iosurfaceTextureAlignmentBytes {return 16;}
- (NSUInteger)iosurfaceReadOnlyTextureAlignmentBytes {return 16;}
- (uint64_t)registryID {return gRegistryID;}
- (NSUInteger)maxBufferLength {return nmb_device_max_buffer_length(gDevice);}
- (BOOL)hasUnifiedMemory {return YES;}
- (BOOL)respondsToSelector:(SEL)selector {
 if(selector==sel_registerName("targetDeviceInfo"))return NO;   // the inherited _MTLDevice one, NULL without IOGPU
 return [super respondsToSelector:selector];
}
// Core Image's CIMetalDeviceGetLimits reads both (Apple's GPU devices answer them; _MTLDevice does not): without them every CIContext
// creation threw and iconservicesagent aborted while rasterizing symbol glyphs. The GPU has no memory of its own; it shares the system's.
- (uint64_t)dedicatedMemorySize {return 0;}
- (uint64_t)sharedMemorySize {return [NSProcessInfo processInfo].physicalMemory;}
- (BOOL)isLowPower {return NO;}
- (BOOL)isRemovable {return NO;}
- (BOOL)isHeadless {return NO;}
// supportsFamily: and the other queries the runtime answers are installed from it (installAnswers); supportsFamily: also answers the target
// hardware's families (the bridge's TARGET_FAMILIES, journaled with their waived rows as F lines). A legacy feature set is a family at an OS
// release: iOS_GPUFamilyN_vM is MTLGPUFamilyAppleN on an iOS that has vM (this one has them all), so it is answered as supportsFamily:
// answers that family. The base implementation would read Apple tables this device does not have; answering NO had GFXBench refuse
// Car Chase (UNSUPPORTED_TC_TYPE: ASTC is iOS_GPUFamily2_v1) and turn off tessellation. macOS and tvOS sets are not this platform.
- (BOOL)supportsFeatureSet:(MTLFeatureSet)set {
 static const uint8_t families[]={1,2,1,2,3,1,2,3,1,2,3,4,1,2,3,4,5};   // MTLFeatureSet_iOS_GPUFamily1_v1 (0) to iOS_GPUFamily5_v1 (16)
 const NSUInteger raw=(NSUInteger)set;
 if(raw<sizeof families)return [(id<MTLDevice>)self supportsFamily:(MTLGPUFamily)(MTLGPUFamilyApple1+families[raw]-1)];
 // macOS feature sets (Metal/MTLDevice.h):
 // 10000=macOS_GPUFamily1_v1, 10001=v2, 10002=ReadWriteTextureTier2, 10003=v3, 10004=v4, 10005=macOS_GPUFamily2_v1
 if(raw==10002)return [(id<MTLDevice>)self readWriteTextureSupport]>=MTLReadWriteTextureTier2;
 if(raw>=10000 && raw<=10004)return [(id<MTLDevice>)self supportsFamily:(MTLGPUFamily)2001];
 if(raw==10005)return [(id<MTLDevice>)self supportsFamily:(MTLGPUFamily)2002];
 return NO;
}
// The original discovery (_MTLAddDevice) runs these four on every device it registers. The target's own versions fill the base class's limits
// and feature tables from a hardware profile (`featureProfile`, `indirectArgumentBufferCapabilities`, a table of Apple GPUs) that this device
// has not got: running them would claim an Apple GPU's capabilities. They are empty here, so a limit or feature the runtime measured is answered
// by this file's own answers (installAnswers) and any other stays the base class's neutral 0/NO. Nothing is claimed that nothing measured.
// The limits are the exception to "empty": some system code reads the base class's limits structure itself instead of asking the getters
// (fillBaseLimits below), so the measured answers are written into it.
- (void)initLimits {fillBaseLimits(self);}
- (void)initFeatureQueries {}
- (void)initGPUFamilySupport {}
- (void)initWorkarounds {}
- (NSString *)productName {return gName;}
- (NSString *)vendorName {char name[64]={};nmb_device_vendor_name(gDevice,name,sizeof name);return [NSString stringWithUTF8String:name];}
- (MTLSize)maxThreadsPerThreadgroup {
 uint64_t s[3]={};if(!nmb_device_max_threads_per_threadgroup(gDevice,s))NBLOG(@"native-metal: maxThreadsPerThreadgroup: %@",lastError());
 return MTLSizeMake(s[0],s[1],s[2]);
}
- (NSMethodSignature *)methodSignatureForSelector:(SEL)selector {
 NSMethodSignature *signature=[super methodSignatureForSelector:selector];
 return signature?signature:missingSignature(self,selector);
}
- (void)forwardInvocation:(NSInvocation *)invocation {answerMissing(invocation);}
- (id<MTLEvent>)newEvent {
 NmbEvent *handle=nmb_event_new(gDevice,false);if(!handle)return nil;
 NBEvent *event=[NBEvent new];event.handle=handle;return (id<MTLEvent>)event;
}
- (id<MTLSharedEvent>)newSharedEvent {
 NmbEvent *handle=nmb_event_new(gDevice,true);if(!handle)return nil;
 NBSharedEvent *event=[NBSharedEvent new];event.handle=handle;return (id<MTLSharedEvent>)event;
}
// The options only choose Apple's event storage; the event is the same.
- (id<MTLSharedEvent>)newSharedEventWithOptions:(NSUInteger)options {(void)options;return [(id<MTLDevice>)self newSharedEvent];}
- (id<MTLSharedEvent>)newSharedEventWithHandle:(MTLSharedEventHandle *)handle {
 if(!handle || ![handle isKindOfClass:[MTLSharedEventHandle class]])return nil;
 const mach_port_t port=handle.eventPort;
 if(port==MACH_PORT_NULL || port==MACH_PORT_DEAD)return nil;
 NBSharedEvent *found=nil;
 {
  std::lock_guard<std::mutex> hold(gSharedEventPortLock);
  auto it=gSharedEventPorts.find(port);
  if(it!=gSharedEventPorts.end())found=it->second.target;
 }
 if(found)return (id<MTLSharedEvent>)found;
 if(gMissing)gMissing("NBDevice","newSharedEventWithHandle (cross-process)");
 return nil;
}
- (id<MTLFence>)newFence {
 NmbFence *handle=nmb_fence_new(gDevice);if(!handle)return nil;
 NBFence *fence=[NBFence new];fence.handle=handle;return (id<MTLFence>)fence;
}
- (NSUInteger)currentAllocatedSize {return nmb_device_current_allocated_size(gDevice);}
- (NSUInteger)recommendedMaxWorkingSetSize {
 // A process's cache budget is a quarter of the RAM exposed by the selected board.
 uint64_t bytes=0;size_t size=sizeof bytes;
 if(sysctlbyname("hw.memsize",&bytes,&size,nullptr,0))return 256ull<<20;
 return (NSUInteger)std::min<uint64_t>(bytes/4,2ull<<30);
}
- (id<MTLCommandQueue>)newCommandQueue {
 NmbQueue *handle=nmb_queue_new(gDevice);if(!handle)return nil;
 if(iconMetalTrace()) {static std::atomic<bool> seen{false};if(!seen.exchange(true))iconMetalText("metal-queue allocated from client MTLDevice");}
 NBQueue *queue=[NBQueue new];queue.handle=handle;return (id<MTLCommandQueue>)queue;
}
- (id<MTLHeap>)newHeapWithDescriptor:(MTLHeapDescriptor *)d {
 if(!d)return nil;
 NmbHeap *handle=nmb_heap_new(gDevice,d.type,d.size,(uint64_t)d.resourceOptions);
 if(!handle){NBLOG(@"native-metal: heap refused: %@",lastError());return nil;}
 NBHeap *heap=[NBHeap new];heap.handle=handle;heap.options=d.resourceOptions;heap.heapType=d.type;return (id<MTLHeap>)heap;
}
// A descriptor the runtime refuses answers {0, 0}, as Metal answers one it makes no texture of.
- (MTLSizeAndAlign)heapTextureSizeAndAlignWithDescriptor:(MTLTextureDescriptor *)d {
 NmbTextureDescriptor descriptor;uint64_t answer[2]={0,0};
 if(textureDescriptor(d,&descriptor)){if(isXr10Format(descriptor.format))descriptor.format=xr10Carrier(descriptor.format);if(!nmb_device_heap_texture_size_and_align(gDevice,&descriptor,answer))
  NBLOG(@"native-metal: heap texture size (fmt %lu %lux%lu, %lu levels) refused: %@",(unsigned long)d.pixelFormat,(unsigned long)d.width,(unsigned long)d.height,(unsigned long)d.mipmapLevelCount,lastError());}
 if(iconMetalTrace()) {
  static std::atomic<unsigned> queries{0};
  if(queries.fetch_add(1)<64)GLOG(@"native-metal: heap query fmt %lu %lux%lu L%lu usage %#lx options %#lx optimized %d -> %#llx@%#llx descriptor %p",
      (unsigned long)d.pixelFormat,(unsigned long)d.width,(unsigned long)d.height,(unsigned long)d.mipmapLevelCount,
      (unsigned long)d.usage,(unsigned long)d.resourceOptions,(int)d.allowGPUOptimizedContents,
      (unsigned long long)answer[0],(unsigned long long)answer[1],d);
 }
 return (MTLSizeAndAlign){answer[0],answer[1]};
}
- (MTLSizeAndAlign)heapBufferSizeAndAlignWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
 uint64_t answer[2]={0,0};
 if(!nmb_device_heap_buffer_size_and_align(gDevice,length,(uint64_t)options,answer))NBLOG(@"native-metal: heap buffer size refused: %@",lastError());
 return (MTLSizeAndAlign){answer[0],answer[1]};
}
- (id)newResourceGroupFromResources:(const id __unsafe_unretained [])resources count:(NSUInteger)count {
 NBResourceGroup *group=[NBResourceGroup new];
 NSMutableArray *held=[NSMutableArray arrayWithCapacity:count];
 for(NSUInteger i=0;i<count;i++)if(resources[i])[held addObject:resources[i]];
 group.resources=held;return group;
}
// Apple's texture layout is not known: a block-compressed format's layout and a texture over memory in it are DroidVM's own
// (DVMLinearTextureLayout); any other format is refused, with the reason, rather than answered with a guessed shape.
- (id<MTLTexture>)newTextureWithBytesNoCopy:(void *)bytes length:(NSUInteger)length descriptor:(MTLTextureDescriptor *)d deallocator:(void (^)(void *,NSUInteger))deallocator {
 DVMLinearTextureLayout *layout=[DVMLinearTextureLayout layoutWithDescriptor:d];
 if(layout && length==0)length=layout.size;
 if(!layout||!bytes||length<layout.size){
  NBLOG(@"native-metal: newTextureWithBytesNoCopy:length:descriptor:deallocator: is made only over DroidVM's layout of a block-compressed format (format %lu, %lu bytes)",
        (unsigned long)d.pixelFormat,(unsigned long)length);
  return nil;
 }
 MTLTextureDescriptor *shared=[d copy];
 shared.storageMode=MTLStorageModeShared;
 id<MTLTexture> texture=[(id<MTLDevice>)self newTextureWithDescriptor:shared];
 if(!texture)return nil;
 [layout upload:(const uint8_t *)bytes into:texture];
 if(deallocator)objc_setAssociatedObject(texture,&dvmMemoryReleaseKey,[[DVMMemoryRelease alloc] initWithBytes:bytes length:length deallocator:deallocator],
                                         OBJC_ASSOCIATION_RETAIN_NONATOMIC);
 return texture;
}
- (id)newTextureLayoutWithDescriptor:(MTLTextureDescriptor *)d isHeapOrBufferBacked:(BOOL)backed {
 (void)backed;
 DVMLinearTextureLayout *layout=[DVMLinearTextureLayout layoutWithDescriptor:d];
 if(!layout)NBLOG(@"native-metal: newTextureLayoutWithDescriptor:isHeapOrBufferBacked: has no layout for format %lu (Apple's is not known)",(unsigned long)d.pixelFormat);
 return layout;
}
- (id<MTLCommandQueue>)newCommandQueueWithMaxCommandBufferCount:(NSUInteger)count {
 NmbQueue *handle=nmb_queue_new_with_max_command_buffer_count(gDevice,count);
 if(!handle){NBLOG(@"native-metal: command queue refused: %@",lastError());return nil;}
 if(iconMetalTrace()) {static std::atomic<bool> seen{false};if(!seen.exchange(true))iconMetalText("metal-queue allocated from client MTLDevice");}
 NBQueue *queue=[NBQueue new];queue.handle=handle;return (id<MTLCommandQueue>)queue;
}
- (id<MTLCommandQueue>)newCommandQueueWithDescriptor:(id)d {
 NSUInteger count=0;
 if(d && [d respondsToSelector:@selector(maxCommandBufferCount)]) {
  count=((NSUInteger (*)(id,SEL))objc_msgSend)(d,@selector(maxCommandBufferCount));
 }
 return count?[self newCommandQueueWithMaxCommandBufferCount:count]:[self newCommandQueue];
}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
 NmbBuffer *handle=nmb_buffer_new(gDevice,length,options,nullptr);
 if(!handle){NBLOG(@"native-metal: buffer refused: %@",lastError());return nil;}
 NBBuffer *buffer=[NBBuffer new];buffer.handle=handle;buffer.options=options;return (id<MTLBuffer>)buffer;
}
- (id<MTLBuffer>)newBufferWithBytes:(const void *)bytes length:(NSUInteger)length options:(MTLResourceOptions)options {
 if(!bytes)return nil;
 NmbBuffer *handle=nmb_buffer_new(gDevice,length,options,bytes);
 if(!handle){NBLOG(@"native-metal: buffer refused: %@",lastError());return nil;}
 NBBuffer *buffer=[NBBuffer new];buffer.handle=handle;buffer.options=options;return (id<MTLBuffer>)buffer;
}
- (id<MTLBuffer>)newBufferWithBytesNoCopy:(void *)pointer length:(NSUInteger)length options:(MTLResourceOptions)options deallocator:(void (^)(void *,NSUInteger))deallocator {
 if(!pointer)return nil;
 void *context=deallocator?(__bridge_retained void *)[deallocator copy]:nullptr;
 NmbBuffer *handle=nmb_buffer_new_no_copy_releasing(gDevice,pointer,length,options,context?releaseBlock:nullptr,context);
 if(!handle) {
  if(context)(void)(__bridge_transfer id)context;
  NBLOG(@"native-metal: no-copy buffer refused: %@",lastError());return nil;
 }
 gNoCopyAll++;if(context)gNoCopyMade++;
 NBBuffer *buffer=[NBBuffer new];buffer.handle=handle;buffer.options=options;buffer.wrapped=pointer;
 return (id<MTLBuffer>)buffer;
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)d {
 NmbTextureDescriptor descriptor;if(!textureDescriptor(d,&descriptor))return nil;
 if(isXr10Format(descriptor.format))descriptor.format=xr10Carrier(descriptor.format);
 NmbTexture *handle=nmb_texture_new(gDevice,&descriptor);noteFormat((uint32_t)descriptor.format,handle!=nullptr);
 if(gLogTextures && textureLogTurn())
  GLOG(@"native-metal: texture-log %llu texture %llux%llu fmt %llu type %llu levels %llu usage %llx options %llx %s",
        (unsigned long long)gTexturesLogged.load(),(unsigned long long)descriptor.width,(unsigned long long)descriptor.height,
        (unsigned long long)descriptor.format,(unsigned long long)descriptor.type,(unsigned long long)descriptor.levels,
        (unsigned long long)descriptor.usage,(unsigned long long)descriptor.options,handle?"made":"REFUSED");
 if(!handle){NBLOG(@"native-metal: texture (fmt %lu %lux%lu, %lu levels) refused: %@",(unsigned long)d.pixelFormat,(unsigned long)d.width,(unsigned long)d.height,(unsigned long)d.mipmapLevelCount,lastError());return nil;}
 NBTexture *texture=[NBTexture new];texture.handle=handle;nmb_texture_describe(handle,&descriptor);texture.descriptor=descriptor;
 if(isPvrtc(d.pixelFormat))texture.pvrtc=(uint32_t)d.pixelFormat;
 else if(isXr10Format(d.pixelFormat))texture.xr10=(uint32_t)d.pixelFormat;
 return (id<MTLTexture>)texture;
}
// The surface's pages are the texels: its mapping in this process is imported without a copy (pinned by the kernel, mapped into the GPU's
// 4 KiB context by Turnip), so every process that imports the surface renders and samples the same memory.
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)d iosurface:(IOSurfaceRef)surface plane:(NSUInteger)plane {
 // A planar surface (Apple's lossless-compressed BGRA spelling has one plane, video formats two) is imported whole; the texture starts at
 // the plane's own address and rows. Only a plain surface has no planes, and then only plane 0 exists.
 const size_t planes=surface?IOSurfaceGetPlaneCount(surface):0;
 if(!surface || !d || (planes?plane>=planes:plane!=0)){refuseSurface(1,surface,d,plane,0,0);return nil;}
 const uint64_t rotation=textureRotation(d);if(rotation<5)gSurfaceRotations[rotation]++;
 if(planes)gSurfacePlanar++;
 void *base=IOSurfaceGetBaseAddress(surface);const size_t page=(size_t)getpagesize(),allocation=IOSurfaceGetAllocSize(surface);
 if(gPhase1) {
  gImPageSize.store((uint64_t)page,std::memory_order_relaxed);
  gImSurfaceCount.fetch_add(1,std::memory_order_relaxed);
  if(d.height%4!=0)gImSurfaceUnalignedH.fetch_add(1,std::memory_order_relaxed);
  uint64_t curMin=gImSurfaceAllocMin.load(std::memory_order_relaxed);
  while((uint64_t)allocation<curMin && !gImSurfaceAllocMin.compare_exchange_weak(curMin,(uint64_t)allocation,std::memory_order_relaxed)){}
  uint64_t curMax=gImSurfaceAllocMax.load(std::memory_order_relaxed);
  while((uint64_t)allocation>curMax && !gImSurfaceAllocMax.compare_exchange_weak(curMax,(uint64_t)allocation,std::memory_order_relaxed)){}
 }
 if(!page || (page&(page-1)) || !base || ((uintptr_t)base&(page-1)) || !allocation || allocation>SIZE_MAX-(page-1)){refuseSurface(2,surface,d,plane,(uintptr_t)base,0);return nil;}
 uintptr_t start=planes?(uintptr_t)IOSurfaceGetBaseAddressOfPlane(surface,plane):(uintptr_t)base;
 size_t row=planes?IOSurfaceGetBytesPerRowOfPlane(surface,plane):IOSurfaceGetBytesPerRow(surface);
 size_t computed[4];   // myron: a 'b3a8' surface without plane rows
 if(!row && plane<2 && b3a8Planes(surface,allocation,computed)){start=(uintptr_t)base+computed[plane*2];row=computed[plane*2+1];}
 if(start<(uintptr_t)base || start-(uintptr_t)base>=allocation || !row){refuseSurface(3,surface,d,plane,start-(uintptr_t)base,row);return nil;}
 const size_t bytes=(allocation+page-1)&~(page-1);
 NBBuffer *buffer=surfaceBuffer(surface,base,bytes);if(!buffer){refuseSurface(4,surface,d,plane,start-(uintptr_t)base,row);return nil;}
 NBTexture *texture=planes>=2?textureOnSurface(buffer,d,surface,plane,start-(uintptr_t)base,row):textureOnBuffer(buffer,d,start-(uintptr_t)base,row,true);
 if(!texture){refuseSurface(5,surface,d,plane,start-(uintptr_t)base,row);return nil;}
 if(gLogTextures)logTexture("iosurface",d,surface,plane,base,start-(uintptr_t)base,row,texture!=nil);
 if(gPhase1) {
  const MTLTextureUsage u=d.usage;
  if(u & (MTLTextureUsageRenderTarget | MTLTextureUsageShaderWrite | MTLTextureUsageShaderAtomic))
   gSurfaceViewWritable.fetch_add(1,std::memory_order_relaxed);
  else if((u & MTLTextureUsageShaderRead) && !(u & ~(MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView)))
   gSurfaceViewReadOnly.fetch_add(1,std::memory_order_relaxed);
  else gSurfaceViewUnknown.fetch_add(1,std::memory_order_relaxed);
  if(d.width==3048 && d.height==2032 && (d.pixelFormat==MTLPixelFormatBGRA8Unorm || d.pixelFormat==MTLPixelFormatBGRA8Unorm_sRGB))
   gFullScreenBgraStride.store(row,std::memory_order_relaxed);
 }
 gSurfaceTextures++;texture.surface=(IOSurfaceRef)CFRetain(surface);texture.surfacePlane=plane;
 {
  const uint32_t seed=IOSurfaceGetSeed(surface);
  texture.lastSurfaceSeed=seed;texture.hasSurfaceSeed=YES;
  nmb_texture_set_surface_seed(texture.handle,seed);
 }
 [texture countUse];return (id<MTLTexture>)texture;
}
- (id<MTLLibrary>)newLibraryWithData:(dispatch_data_t)data error:(NSError **)error {
 const void *bytes=nullptr;size_t size=0;dispatch_data_t mapped=dispatch_data_create_map(data,&bytes,&size);
 const uint64_t libraryBegan=nowUs();
 NmbLibrary *handle=nmb_library_new(gDevice,bytes,size,false);gTimeLibrary.add(libraryBegan);
 if(!handle)return failWith<id<MTLLibrary>>(error,@"library",nil);
 NBLibrary *library=[NBLibrary new];library.handle=handle;library.storage=mapped;libraryAirBytes(library,bytes,size);
 if(error)*error=nil;return (id<MTLLibrary>)library;
}
// A library file that cannot be read (macOS run36: QuartzCore's default.metallib failed with NSCocoaErrorDomain 260 on a fresh Data
// volume and WindowServer exited): the path, the read's errno and each component's lstat (mode, device, inode) and link target.
static void reportUnreadableLibrary(NSString *path) {
 const char *full=path.fileSystemRepresentation;if(!full)return;
 const int fd=open(full,O_RDONLY);const int openErrno=fd<0?errno:0;if(fd>=0)close(fd);
 std::string walk;std::string prefix;
 for(const char *at=full;*at;) {
  const char *next=strchr(at+1,'/');const std::string part(at,next?next-at:strlen(at));prefix+=part;
  struct stat st={};const int r=lstat(prefix.c_str(),&st);char link[256]={};
  if(r==0 && S_ISLNK(st.st_mode))readlink(prefix.c_str(),link,sizeof link-1);
  char item[400];snprintf(item,sizeof item," [%s %d %o %d/%llu%s%s]",part.c_str(),r==0?0:errno,st.st_mode,st.st_dev,(unsigned long long)st.st_ino,
                          link[0]?" ->":"",link);
  walk+=item;if(!next)break;at=next;
 }
 os_log(OS_LOG_DEFAULT,"NativeAdrenoMetal library unreadable: %{public}s open errno %d:%{public}s",full,openErrno,walk.c_str());
}
- (id<MTLLibrary>)newLibraryWithFile:(NSString *)path error:(NSError **)error {
 NSData *bytes=path?[NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe error:error]:nil;
 if(!bytes){if(path)reportUnreadableLibrary(path);return nil;}
 const uint64_t libraryBegan=nowUs();
 NmbLibrary *handle=nmb_library_new(gDevice,bytes.bytes,bytes.length,false);gTimeLibrary.add(libraryBegan);
 if(!handle)return failWith<id<MTLLibrary>>(error,@"library",nil);
 NBLibrary *library=[NBLibrary new];library.handle=handle;library.storage=bytes;libraryAirBytes(library,bytes.bytes,bytes.length);
 if(error)*error=nil;return (id<MTLLibrary>)library;
}
- (id<MTLLibrary>)newLibraryWithURL:(NSURL *)url error:(NSError **)error {
 if(!url.isFileURL){if(error)*error=nbError(@"a file URL is required");return nil;}
 return [(id<MTLDevice>)self newLibraryWithFile:url.path error:error];
}
- (id<MTLLibrary>)newDefaultLibraryWithBundle:(NSBundle *)bundle error:(NSError **)error {
 NSURL *url=[bundle URLForResource:@"default" withExtension:@"metallib"];
 if(!url){if(error)*error=nbError(@"the bundle has no default.metallib");return nil;}
 return [(id<MTLDevice>)self newLibraryWithURL:url error:error];
}
- (id<MTLLibrary>)newDefaultLibrary {return [(id<MTLDevice>)self newDefaultLibraryWithBundle:[NSBundle mainBundle] error:nil];}
- (id<MTLLibrary>)newLibraryWithSource:(NSString *)source options:(MTLCompileOptions *)options error:(NSError **)error {
 if(!source){if(error)*error=nbError(@"no source");return nil;}
 if(options && options.libraryType==MTLLibraryTypeDynamic) {
  if(error)*error=[NSError errorWithDomain:MTLLibraryErrorDomain code:MTLLibraryErrorUnsupported
                                  userInfo:@{NSLocalizedDescriptionKey:@"dynamic libraries are not supported"}];
  return nil;
 }
 NSString *warnings=nil,*failure=nil;
 NSData *metallib=compileMetalSource(source,compileArguments(options),&warnings,&failure);
 if(!metallib) {
  NBLOG(@"native-metal: newLibraryWithSource: %@ | compiler %s",[failure substringToIndex:MIN(failure.length,(NSUInteger)300)],gCompilerLoaded);
  if(error)*error=[NSError errorWithDomain:MTLLibraryErrorDomain code:MTLLibraryErrorCompileFailure userInfo:@{NSLocalizedDescriptionKey:failure}];
  return nil;
 }
 dispatch_data_t data=dispatch_data_create(metallib.bytes,metallib.length,nullptr,^{(void)metallib;});
 id<MTLLibrary> library=[(id<MTLDevice>)self newLibraryWithData:data error:error];
 // As Metal does: a library compiled with warnings comes with them as a CompileWarning error.
 if(library && warnings.length && error)
  *error=[NSError errorWithDomain:MTLLibraryErrorDomain code:MTLLibraryErrorCompileWarning userInfo:@{NSLocalizedDescriptionKey:warnings}];
 return library;
}
- (void)newLibraryWithSource:(NSString *)source options:(MTLCompileOptions *)options completionHandler:(MTLNewLibraryCompletionHandler)handler {
 dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
  NSError *error=nil;
  id<MTLLibrary> library=[(id<MTLDevice>)self newLibraryWithSource:source options:options error:&error];
  if(handler)handler(library,error);
 });
}
// Function stitching (Core Image makes its kernels so: a DAG of ci_stdlib_stitchable's functions with builtin and buffer nodes) is the
// front end's request 14, as Metal's own MTLLibraryBuilder writes it: u32 fourcc tags, 'dag ' and the graphs' DAG text NUL-terminated,
// 'numf' and the u32 count of functions, then for each function 'bitc', the u32 size and its wrapped bitcode. The reply is a metallib
// with the stitched functions. Metal's own path wants its own function objects (their library data) and refuses these.
- (id<MTLLibrary>)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)d error:(NSError **)error {
 NSArray<MTLFunctionStitchingGraph *> *graphs=d.functionGraphs;NSArray<id<MTLFunction>> *functions=d.functions;
 if(!graphs.count || !functions.count){if(error)*error=nbError(@"a stitched library needs graphs and functions");return nil;}
 NSString *dag=[(id<NBOriginalStitching>)self newDagStringWithGraphs:graphs];
 if(!dag.length){if(error)*error=nbError(@"the stitching graphs have no DAG text");return nil;}
 std::vector<uint8_t> request;
 auto word=[&](uint32_t v){const uint8_t *b=(const uint8_t *)&v;request.insert(request.end(),b,b+4);};
 const char *text=dag.UTF8String;
 word(0x64616720 /* 'dag ' */);request.insert(request.end(),text,text+strlen(text)+1);
 word(0x6e756d66 /* 'numf' */);word((uint32_t)functions.count);
 for(id function in functions) {
  NSData *bitcode=[function isKindOfClass:[NBFunction class]]?functionBitcode((NBFunction *)function):nil;
  if(!bitcode){if(error)*error=nbError([NSString stringWithFormat:@"stitched function %@ has no bitcode here",[function name]]);return nil;}
  word(0x62697463 /* 'bitc' */);word((uint32_t)bitcode.length);
  const uint8_t *b=(const uint8_t *)bitcode.bytes;request.insert(request.end(),b,b+bitcode.length);
 }
 // macOS 27's compiler (MTLCompilerObject::stitchFunctionDag) reads three more tagged slots after the functions, each a tag that
 // is consumed whether or not it matches, and aborts when the request ends before them: 'nums' and the count of scripts, 'ptfm'
 // and the platform, 'arid' and the size of an archive id. None of them, as zeros.
 word(0x6e756d73 /* 'nums' */);word(0);word(0x7074666d /* 'ptfm' */);word(0);word(0x61726964 /* 'arid' */);word(0);
 NSString *warnings=nil,*failure=nil;
 NSData *metallib=codeGenRequest(14,request,&warnings,&failure);
 if(!metallib) {
  gStitchFailed++;
  NBLOG(@"native-metal: stitched library: %@",[failure substringToIndex:MIN(failure.length,(NSUInteger)300)]);
  noteProblem([@"stitched library: " stringByAppendingString:[failure substringToIndex:MIN(failure.length,(NSUInteger)120)]]);
  if(error)*error=[NSError errorWithDomain:MTLLibraryErrorDomain code:MTLLibraryErrorCompileFailure userInfo:@{NSLocalizedDescriptionKey:failure}];
  return nil;
 }
 gStitchMade++;
 dispatch_data_t data=dispatch_data_create(metallib.bytes,metallib.length,nullptr,^{(void)metallib;});
 return [(id<MTLDevice>)self newLibraryWithData:data error:error];
}
- (id<MTLLibrary>)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)d destinationBinaryArchive:(id<MTLBinaryArchive>)archive error:(NSError **)error {
 (void)archive;return [(id<MTLDevice>)self newLibraryWithStitchedDescriptor:d error:error];
}
- (void)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)d completionHandler:(MTLNewLibraryCompletionHandler)handler {
 dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
  NSError *error=nil;
  id<MTLLibrary> library=[(id<MTLDevice>)self newLibraryWithStitchedDescriptor:d error:&error];
  if(handler)handler(library,error);
 });
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)function error:(NSError **)error {
 return [(id<MTLDevice>)self newComputePipelineStateWithFunction:function options:MTLPipelineOptionNone reflection:nil error:error];
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)function options:(MTLPipelineOption)options
                                                         reflection:(MTLAutoreleasedComputePipelineReflection *)reflection error:(NSError **)error {
 if(reflection)*reflection=nil;
 if(![(id)function isKindOfClass:[NBFunction class]] || ![(NBFunction *)function handle]){if(error)*error=nbError(@"foreign function");return nil;}
 const NmbPipelineOptions creation={(uint64_t)options,nullptr,0};
 const uint64_t pipelineBegan=nowUs();const NBCost costBegan=NBCost::now();
 uint64_t cacheBefore[32]={};const bool haveCacheBefore=!gJournalPath.empty() && nmb_device_runtime_metrics(gDevice,cacheBefore);
 NmbComputePipeline *handle=nmb_compute_pipeline_new_with_options(gDevice,[(NBFunction *)function handle],&creation);
 NBFunction *built=(NBFunction *)function;
 if(!handle)if(NBFunction *rebuilt=zeroRestFunction((NBFunction *)function)) {
  handle=nmb_compute_pipeline_new_with_options(gDevice,rebuilt.handle,&creation);if(handle)built=rebuilt;
 }
 gTimePipeline.add(pipelineBegan);
 if(!gJournalPath.empty()) {
  std::string cost=NBCost::now().since(costBegan);
  if(handle && haveCacheBefore) {
   uint64_t after[32]={};
   if(nmb_device_runtime_metrics(gDevice,after)) {
    char text[128];snprintf(text,sizeof text," cache loaded=%llu translated=%llu written-bytes=%llu",
     (unsigned long long)(after[13]-cacheBefore[13]),(unsigned long long)(after[12]-cacheBefore[12]),
     (unsigned long long)(after[14]-cacheBefore[14]));
    cost+=text;
   }
  }
  journalComputePipeline(built,nil,pipelineBegan,handle?nullptr:nmb_last_error(),cost);
 }
 if(!handle) {
  NBFunction *f=(NBFunction *)function;
  noteProblem([NSString stringWithFormat:@"compute %@ k=%s: %@",f.name,f.constantsText.c_str(),lastError()]);
  return failWith<id<MTLComputePipelineState>>(error,@"compute pipeline",nil);
 }
 if(reflection && wantsReflection(options)) {
  NmbComputePipelineDescriptor p={};p.function=built.handle;p.max_call_stack_depth=1;
  *reflection=(MTLComputePipelineReflection *)computeReflection(&p);
 }
 NBComputePipeline *state=[NBComputePipeline new];state.handle=handle;gPipelines++;if(error)*error=nil;return (id<MTLComputePipelineState>)state;
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)d options:(MTLPipelineOption)options
                                                       reflection:(MTLAutoreleasedComputePipelineReflection *)reflection error:(NSError **)error {
 if(reflection)*reflection=nil;
 NmbComputePipelineDescriptor p={};std::vector<NmbFunction *> linked,privateLinked;
 if(!computeDescriptor(d,&p,linked,privateLinked,error))return nil;
 std::vector<NmbBinaryArchive *> archives;
 if(!pipelineArchives(d.binaryArchives,archives,error))return nil;
 const NmbPipelineOptions creation={(uint64_t)options,archives.data(),archives.size()};
 const uint64_t pipelineBegan=nowUs();const NBCost costBegan=NBCost::now();
 uint64_t cacheBefore[32]={};const bool haveCacheBefore=!gJournalPath.empty() && nmb_device_runtime_metrics(gDevice,cacheBefore);
 NmbComputePipeline *handle=nmb_compute_pipeline_new_with_descriptor(gDevice,&p,&creation);
 NBFunction *built=(NBFunction *)d.computeFunction;
 // Metal builds a kernel that reads a constant nobody set; the runtime refuses it: once more with those constants zero.
 if(!handle) {
  NBFunction *rebuilt=zeroRestFunction((NBFunction *)d.computeFunction);
  if(rebuilt){p.function=rebuilt.handle;handle=nmb_compute_pipeline_new_with_descriptor(gDevice,&p,&creation);if(handle)built=rebuilt;}
 }
 gTimePipeline.add(pipelineBegan);
 if(!gJournalPath.empty()) {
  std::string cost=NBCost::now().since(costBegan);
  if(handle && haveCacheBefore) {
   uint64_t after[32]={};
   if(nmb_device_runtime_metrics(gDevice,after)) {
    char text[128];snprintf(text,sizeof text," cache loaded=%llu translated=%llu written-bytes=%llu",
     (unsigned long long)(after[13]-cacheBefore[13]),(unsigned long long)(after[12]-cacheBefore[12]),
     (unsigned long long)(after[14]-cacheBefore[14]));
    cost+=text;
   }
  }
  journalComputePipeline(built,d.label,pipelineBegan,handle?nullptr:nmb_last_error(),cost);
 }
 if(!handle) {
  NBFunction *f=(NBFunction *)d.computeFunction;
  noteProblem([NSString stringWithFormat:@"compute %@ k=%s: %@",f.name,f.constantsText.c_str(),lastError()]);
  return failWith<id<MTLComputePipelineState>>(error,@"compute pipeline",nil);
 }
 if(reflection && wantsReflection(options))*reflection=(MTLComputePipelineReflection *)computeReflection(&p);
 NBComputePipeline *state=[NBComputePipeline new];state.handle=handle;state.label=d.label;gPipelines++;
 if(error)*error=nil;return (id<MTLComputePipelineState>)state;
}
// iPadOS 27's QuartzCore builds its backdrop compute pipelines (Liquid Glass luma, backdrop capture) with this short form: unanswered, the
// render server got nil and aborted with "Metal failed to build compute pipeline" on the first backdrop (a respring).
- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)d completionHandler:(void (^)(id<MTLComputePipelineState>,NSError *))handler {
 NSError *error=nil;
 id<MTLComputePipelineState> state=[(id<MTLDevice>)self newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error];
 if(handler)handler(state,error);
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)d error:(NSError **)error {
 return [(id<MTLDevice>)self newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nil error:error];
}
- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)d options:(MTLPipelineOption)options
                            completionHandler:(MTLNewComputePipelineStateWithReflectionCompletionHandler)handler {
 NSError *error=nil;MTLComputePipelineReflection *reflection=nil;
 id<MTLComputePipelineState> state=[(id<MTLDevice>)self newComputePipelineStateWithDescriptor:d options:options reflection:&reflection error:&error];
 handler(state,reflection,error);
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)d error:(NSError **)error {
 return [(id<MTLDevice>)self newRenderPipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nil error:error];
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)d options:(MTLPipelineOption)options
                                                        reflection:(MTLAutoreleasedRenderPipelineReflection *)reflection error:(NSError **)error {
 if(reflection)*reflection=nil;
 auto *p=new NBRenderDescriptor();
 if(!renderDescriptor(d,p,error)) {
  static std::atomic<int> told{0};
  if(told.fetch_add(1)<64)NBLOG(@"native-metal: render pipeline descriptor refused (vertex %@, fragment %@): %@",d.vertexFunction.name,
                               d.fragmentFunction.name,error?(*error).localizedDescription:@"?");
  delete p;return nil;
 }
 std::vector<NmbBinaryArchive *> archives;
 if(!pipelineArchives(d.binaryArchives,archives,error)){delete p;return nil;}
 const NmbPipelineOptions creation={(uint64_t)options,archives.data(),archives.size()};
 const uint64_t pipelineBegan=nowUs();const NBCost costBegan=NBCost::now();
 uint64_t cacheBefore[32]={};const bool haveCacheBefore=!gJournalPath.empty() && (diagOn() || gPhase1Sh) && nmb_device_runtime_metrics(gDevice,cacheBefore);
 NmbRenderPipeline *handle=nmb_render_pipeline_new_with_options(gDevice,p,&creation);gTimePipeline.add(pipelineBegan);
 // With diagnostics on: which Metal functions the program Turnip just built for this pipeline belongs to (tu_darwin_last_program gives
 // the vertex and fragment shader hashes of the last program this thread built; the pass records of the frame trace name a pass's
 // heaviest fragment shader by the same hash). One line per fragment hash, at most 512.
 if(handle && diagOn()) {
  static void (*lastProgram)(uint32_t *,uint32_t *)=nullptr;static std::atomic<bool> looked{false};
  if(!looked.load() && !gLoaderPath.empty()) {
   if(void *turnip=dlopen(gLoaderPath.c_str(),RTLD_NOW|RTLD_NOLOAD)){lastProgram=(void (*)(uint32_t *,uint32_t *))dlsym(turnip,"tu_darwin_last_program");looked.store(true);}
  }
  uint32_t vs=0,fs=0;
  if(lastProgram)lastProgram(&vs,&fs);
  if(fs) {
   static std::mutex seenLock;static std::set<uint32_t> seen;
   bool fresh=false;{std::lock_guard<std::mutex> lock(seenLock);fresh=seen.size()<512 && seen.insert(fs).second;}
   if(fresh)os_log(OS_LOG_DEFAULT,"NativeAdrenoMetal shader fs %{public}08x vs %{public}08x | frag %{public}@ vert %{public}@ | %llu us",fs,vs,
                   d.fragmentFunction.name,d.vertexFunction.name,(unsigned long long)(nowUs()-pipelineBegan));
  }
 }
 if(handle && reflection && wantsReflection(options))*reflection=(MTLRenderPipelineReflection *)renderReflection(p);
 delete p;
 std::string cost=gJournalPath.empty()?std::string():NBCost::now().since(costBegan);
 if(handle && haveCacheBefore) {
  uint64_t after[32]={};
  if(nmb_device_runtime_metrics(gDevice,after)) {
   char text[128];snprintf(text,sizeof text," cache loaded=%llu translated=%llu written-bytes=%llu",
    (unsigned long long)(after[13]-cacheBefore[13]),(unsigned long long)(after[12]-cacheBefore[12]),
    (unsigned long long)(after[14]-cacheBefore[14]));
   cost+=text;
  }
 }
 journalRenderPipeline(d,pipelineBegan,handle?nullptr:nmb_last_error(),cost);
 if(!handle) {
  // The tail of the text (what a client's problem row keeps) names the fragment function, the linked functions given and the compiler's
  // state: a missing linked function there is RenderBox's stitched custom_blend, which needs the compiler.
  NSString *why=[NSString stringWithFormat:@"%@ | frag %@ linked %lu stitched %u/%u compiler %s",lastError(),d.fragmentFunction.name,
      (unsigned long)d.fragmentLinkedFunctions.functions.count,gStitchMade.load(),gStitchMade.load()+gStitchFailed.load(),gCompilerLoaded];
  static std::atomic<int> told{0};
  if(told.fetch_add(1)<64)NBLOG(@"native-metal: render pipeline refused: %@",why);else noteProblem([@"render pipeline: " stringByAppendingString:why]);
  if(error)*error=nbError([@"render pipeline: " stringByAppendingString:why]);
  return nil;
 }
 NBRenderPipeline *state=[NBRenderPipeline new];state.handle=handle;state.stateFormat=(uint32_t)d.colorAttachments[0].pixelFormat;gPipelines++;if(error)*error=nil;
 if(dumpRange().first)state.dumpInfo=renderDumpInfo(d);
 return (id<MTLRenderPipelineState>)state;
}
// The asynchronous forms make the pipeline on the caller's thread and call the handler before returning, as the library's
// newFunctionWithName:constantValues:completionHandler: does (RenderBox's pipeline loader, Core Image's bilateral solver).
// A tile pipeline (MTLTileRenderPipelineDescriptor): the runtime compiles the tile function as a compute kernel under the descriptor's
// colour formats; a render encoder dispatches it per tile of its pass.
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithTileDescriptor:(MTLTileRenderPipelineDescriptor *)d options:(MTLPipelineOption)options
                                                          reflection:(MTLRenderPipelineReflection **)reflection error:(NSError **)error {
 if(reflection)*reflection=nil;
 NBFunction *tile=[(id)d.tileFunction isKindOfClass:[NBFunction class]]?(NBFunction *)d.tileFunction:nil;
 if(!tile){if(error)*error=nbError(@"tile pipeline: foreign or missing tile function");return nil;}
 NmbTilePipelineDescriptor p={};
 p.tile=tile.handle;
 for(unsigned i=0;i<8;i++){const uint64_t f=(uint64_t)d.colorAttachments[i].pixelFormat;p.formats[i]=isXr10Format(f)?xr10Carrier(f):f;}
 p.samples=singleSample()?1:d.rasterSampleCount;
 p.threadgroup_matches_tile=d.threadgroupSizeMatchesTileSize;
 p.max_threads=d.maxTotalThreadsPerThreadgroup;
 p.max_call_stack_depth=d.maxCallStackDepth;
 p.adding_binary_functions=d.supportAddingBinaryFunctions;
 for(unsigned i=0;i<31;i++)p.mutability[i]=d.tileBuffers[i].mutability;
 std::vector<NmbFunction *> linkedStore,privateStore;
 MTLLinkedFunctions *linked=d.linkedFunctions;
 if(!linkedHandles(linked.functions,linkedStore) || !linkedHandles(linked.privateFunctions,privateStore)) {
  if(error)*error=nbError(@"tile pipeline: foreign linked function");return nil;
 }
 p.linked=linkedStore.data();p.linked_count=linkedStore.size();p.private_linked=privateStore.data();p.private_linked_count=privateStore.size();
 std::vector<NmbBinaryArchive *> archives;
 if(!pipelineArchives(d.binaryArchives,archives,error))return nil;
 const NmbPipelineOptions creation={(uint64_t)options,archives.data(),archives.size()};
 const uint64_t began=nowUs();
 NmbRenderPipeline *handle=nmb_tile_pipeline_new(gDevice,&p,&creation);gTimePipeline.add(began);
 if(!handle) {
  NSString *why=[NSString stringWithFormat:@"%@ | tile %@",lastError(),tile.name];
  static std::atomic<int> told{0};
  if(told.fetch_add(1)<64)NBLOG(@"native-metal: tile pipeline refused: %@",why);else noteProblem([@"tile pipeline: " stringByAppendingString:why]);
  if(error)*error=nbError([@"tile pipeline: " stringByAppendingString:why]);
  return nil;
 }
 NBRenderPipeline *state=[NBRenderPipeline new];state.handle=handle;state.stateFormat=(uint32_t)d.colorAttachments[0].pixelFormat;
 gPipelines++;gTilePipelines++;if(error)*error=nil;
 return (id<MTLRenderPipelineState>)state;
}
- (void)newRenderPipelineStateWithTileDescriptor:(MTLTileRenderPipelineDescriptor *)d options:(MTLPipelineOption)options
                               completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)handler {
 NSError *error=nil;MTLRenderPipelineReflection *reflection=nil;
 id<MTLRenderPipelineState> state=[(id<MTLDevice>)self newRenderPipelineStateWithTileDescriptor:d options:options reflection:&reflection error:&error];
 handler(state,reflection,error);
}
- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)d completionHandler:(MTLNewRenderPipelineStateCompletionHandler)handler {
 NSError *error=nil;id<MTLRenderPipelineState> state=[(id<MTLDevice>)self newRenderPipelineStateWithDescriptor:d error:&error];
 handler(state,error);
}
- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)d options:(MTLPipelineOption)options
                           completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)handler {
 NSError *error=nil;MTLRenderPipelineReflection *reflection=nil;
 id<MTLRenderPipelineState> state=[(id<MTLDevice>)self newRenderPipelineStateWithDescriptor:d options:options reflection:&reflection error:&error];
 handler(state,reflection,error);
}
- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)function completionHandler:(MTLNewComputePipelineStateCompletionHandler)handler {
 NSError *error=nil;id<MTLComputePipelineState> state=[(id<MTLDevice>)self newComputePipelineStateWithFunction:function error:&error];
 handler(state,error);
}
- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)function options:(MTLPipelineOption)options
                          completionHandler:(MTLNewComputePipelineStateWithReflectionCompletionHandler)handler {
 NSError *error=nil;MTLComputePipelineReflection *reflection=nil;
 id<MTLComputePipelineState> state=[(id<MTLDevice>)self newComputePipelineStateWithFunction:function options:options reflection:&reflection error:&error];
 handler(state,reflection,error);
}
// SPI: a precompiled pipeline library (RenderBox.framework/default.pipelinelib) holds Apple GPU binaries. None is opened; the caller logs the
// error and builds its pipelines from the shader library instead (RB::Device::render_pipeline_state).
- (id)newPipelineLibraryWithFilePath:(NSString *)path error:(NSError **)error {
 if(error)*error=nbError([NSString stringWithFormat:@"no pipeline library on this GPU: %@",path.lastPathComponent]);
 return nil;
}
- (id<MTLBinaryArchive>)newBinaryArchiveWithDescriptor:(MTLBinaryArchiveDescriptor *)d error:(NSError **)error {
 if(d.url && !d.url.isFileURL){if(error)*error=nbError(@"a file URL is required");return nil;}
 NmbBinaryArchive *handle=nmb_binary_archive_new(gDevice,d.url?d.url.fileSystemRepresentation:nullptr);
 if(!handle)return failWith<id<MTLBinaryArchive>>(error,@"binary archive",nil);
 NBBinaryArchive *archive=[NBBinaryArchive new];archive.handle=handle;if(error)*error=nil;return (id<MTLBinaryArchive>)archive;
}
- (NSUInteger)requiredLinearTextureBytesPerRowForDescriptor:(MTLTextureDescriptor *)d {
 const uint64_t row=nmb_device_linear_bytes_per_row(gDevice,d.pixelFormat,d.width);
 if(!row)NBLOG(@"native-metal: requiredLinearTextureBytesPerRow: %@",lastError());
 return row;
}
- (id<MTLSamplerState>)newSamplerStateWithDescriptor:(MTLSamplerDescriptor *)d {
 NmbSamplerDescriptor s={(uint64_t)d.minFilter,(uint64_t)d.magFilter,(uint64_t)d.mipFilter,(uint64_t)d.sAddressMode,(uint64_t)d.tAddressMode,(uint64_t)d.rAddressMode,
     (uint64_t)d.borderColor,(uint64_t)d.normalizedCoordinates,d.maxAnisotropy,(uint64_t)d.compareFunction,(uint64_t)d.lodAverage,d.lodMinClamp,d.lodMaxClamp};
 NmbSampler *handle=nmb_sampler_new(gDevice,&s);
 if(!handle){NBLOG(@"native-metal: sampler refused: %@",lastError());return nil;}
 NBSampler *sampler=[NBSampler new];sampler.handle=handle;sampler.descriptor=s;return (id<MTLSamplerState>)sampler;
}
- (id<MTLDepthStencilState>)newDepthStencilStateWithDescriptor:(MTLDepthStencilDescriptor *)d {
 auto face=[](MTLStencilDescriptor *s)->NmbStencil {
  return {(uint64_t)s.stencilCompareFunction,(uint64_t)s.stencilFailureOperation,(uint64_t)s.depthFailureOperation,(uint64_t)s.depthStencilPassOperation,s.readMask,s.writeMask};
 };
 NmbDepthStencilDescriptor s={(uint64_t)d.depthCompareFunction,(uint64_t)d.depthWriteEnabled,face(d.frontFaceStencil),face(d.backFaceStencil)};
 NmbDepthStencil *handle=nmb_depth_stencil_new(gDevice,&s);
 if(!handle){NBLOG(@"native-metal: depth/stencil state refused: %@",lastError());return nil;}
 NBDepthStencil *state=[NBDepthStencil new];state.handle=handle;
 if(dumpRange().first)state.dumpInfo=[NSString stringWithFormat:@"compare %lu write %d%@",(unsigned long)d.depthCompareFunction,d.depthWriteEnabled,
                                      d.frontFaceStencil.stencilCompareFunction!=MTLCompareFunctionAlways || d.frontFaceStencil.depthStencilPassOperation?@" stencil":@""];
 return (id<MTLDepthStencilState>)state;
}
@end

// The device queries the runtime answers (nmb_device_answer_selector), as methods of the device class. One without an argument is read once
// and installed only where the device has an answer of its own; one with an argument asks the runtime once per argument and keeps the answer
// (every answer is a fixed property of the device; QuartzCore asks thousands a second while the screen moves), and a refusal answers 0/NO
// with the reason logged once.
static std::unordered_map<SEL,uint64_t> gAnswers;
static NSUInteger countAnswer(id,SEL cmd) {return (NSUInteger)gAnswers.at(cmd);}
static BOOL flagAnswer(id,SEL cmd) {return gAnswers.at(cmd)!=0;}
// Diagnostic A/B switch, read when the process starts: ask the runtime on every call again.
static const bool gNoAnswerCache=access("/private/var/ngpu/debug/no-answer-cache",F_OK)==0;
static uint64_t askAnswer(SEL cmd,NSUInteger arg) {
 static std::mutex lock;
 static std::unordered_map<SEL,std::unordered_map<NSUInteger,uint64_t>> kept;
 if(!gNoAnswerCache) {std::lock_guard<std::mutex> hold(lock);
  auto answers=kept.find(cmd);
  if(answers!=kept.end()){auto answer=answers->second.find(arg);if(answer!=answers->second.end())return answer->second;}}
 uint64_t value=0;
 if(!nmb_device_answer(gDevice,sel_getName(cmd),arg,&value)){NBLOG(@"native-metal: %s(%lu): %@",sel_getName(cmd),(unsigned long)arg,lastError());value=0;}
 if(gNoAnswerCache)return value;
 std::lock_guard<std::mutex> hold(lock);
 kept[cmd][arg]=value;
 return value;
}
static NSUInteger countArgAnswer(id,SEL cmd,NSUInteger arg) {return (NSUInteger)askAnswer(cmd,arg);}
static BOOL flagArgAnswer(id,SEL cmd,NSUInteger arg) {return askAnswer(cmd,arg)!=0;}
static BOOL (*gFamilyAnswer)(id,SEL,NSUInteger);
static BOOL familyForCaller(id self,SEL _cmd,NSUInteger family) {
 if(family>=1003 && family<2000) {   // MTLGPUFamilyApple3 and up
  Dl_info caller;
  if(dladdr(__builtin_return_address(0),&caller) && caller.dli_fname && strstr(caller.dli_fname,"/RenderBox.framework/"))return NO;
 }
 return gFamilyAnswer(self,_cmd,family);
}
static BOOL (*gSampleCountAnswer)(id,SEL,NSUInteger);
static BOOL sampleCountAnswer(id self,SEL _cmd,NSUInteger count) {
 if(singleSample() && honestSamplesEnabled())return count==1;
 return gSampleCountAnswer(self,_cmd,count);
}
// The base class keeps its limits in one plain structure inside the device object ([device limits] returns its address) and its own getters
// read their fields from it. This device answers the getters itself, but macOS's IconRendering reads the 2D texture bounds from the structure:
// finding 0 x 0 it treated every icon texture as too large ("Attempting to create too large MTLTexture (max: 0x0)"), and iconservicesagent
// grew to 450 MB within seconds, was killed for it and started again, without end (sheng macOS run49).
// The original initLimits fills the structure from an Apple GPU table. Here every field a base getter reads gets the answer this device
// gives for the same selector: the field is found by writing a marker into the structure and calling the base class's getter, so no
// offset of any OS version is assumed. A selector whose base getter does not read one field of it is left alone; fields without an answer stay 0.
static void fillBaseLimits(id device) {
 Class base=objc_getClass("_MTLDevice");
 SEL limitsSel=sel_registerName("limits");
 if(!base || !device || ![device isKindOfClass:base] || !class_getInstanceMethod(base,limitsSel))return;
 uint8_t *limits=((uint8_t *(*)(id,SEL))objc_msgSend)(device,limitsSel);
 const ptrdiff_t at=limits-(uint8_t *)(__bridge void *)device;
 const ptrdiff_t instance=(ptrdiff_t)class_getInstanceSize(base);
 if(!limits || at<=0 || at>=instance)return;
 // The structure ends where the next instance variable of the base class begins.
 ptrdiff_t end=instance;bool found=false;
 unsigned count=0;Ivar *ivars=class_copyIvarList(base,&count);
 for(unsigned i=0;i<count;i++) {
  const ptrdiff_t offset=ivar_getOffset(ivars[i]);
  if(offset==at)found=true;
  else if(offset>at && offset<end)end=offset;
 }
 free(ivars);
 if(!found || end-at<8)return;
 const size_t size=(size_t)(end-at);
 unsigned filled=0;
 for(const auto &answer:gAnswers) {
  const char *name=sel_getName(answer.first);
  if(strncmp(name,"max",3) && strncmp(name,"min",3))continue;
  Method own=class_getInstanceMethod(object_getClass(device),answer.first),original=class_getInstanceMethod(base,answer.first);
  if(!own || !original || method_getTypeEncoding(own)[0]!='Q' || method_getNumberOfArguments(original)!=2)continue;
  NSUInteger (*getter)(id,SEL)=(NSUInteger (*)(id,SEL))method_getImplementation(original);
  for(size_t offset=0;offset+4<=size;offset+=4) {
   uint32_t saved;memcpy(&saved,limits+offset,4);
   const uint32_t marker=0x5a17c000u|(uint32_t)(offset&0xfff);
   memcpy(limits+offset,&marker,4);
   const NSUInteger seen=getter(device,answer.first);
   memcpy(limits+offset,&saved,4);
   if((uint32_t)seen!=marker || (seen>>32)!=0)continue;
   // A 64-bit field also reads the next four bytes.
   bool wide=false;
   if(offset+8<=size) {
    uint32_t next,one=1;memcpy(&next,limits+offset+4,4);
    memcpy(limits+offset,&marker,4);memcpy(limits+offset+4,&one,4);
    wide=(getter(device,answer.first)>>32)==1;
    memcpy(limits+offset,&saved,4);memcpy(limits+offset+4,&next,4);
   }
   const uint64_t value=answer.second;
   if(wide)memcpy(limits+offset,&value,8);
   else {const uint32_t narrow=value>UINT32_MAX?UINT32_MAX:(uint32_t)value;memcpy(limits+offset,&narrow,4);}
   ++filled;
   break;
  }
 }
 // A log line, not a problem: as a problem it stood in every client's one problem row in place of the client's own refusal.
 GLOG(@"native-metal: base limits: %u fields of %zu bytes filled from the device's answers",filled,size);
}
static void installAnswers(Class cls) {
 uint32_t kind=0;
 for(size_t i=0;const char *name=nmb_device_answer_selector(i,&kind);i++) {
  SEL sel=sel_registerName(name);uint64_t value=0;
  switch(kind) {
  case NMB_ANSWER_COUNT: case NMB_ANSWER_FLAG:
   if(!nmb_device_answer(gDevice,name,0,&value)){NBLOG(@"native-metal: no device answer: %@",lastError());continue;}
   // Extended-range 10-bit (XR10) framebuffers are withheld: this display chain presents 8-bit BGRX scanout only. The render server picks its
   // wide-gamut 64-bit (and Apple-compressed) framebuffer when a device offers them, and the display driver could not show it (int-089: the
   // swap's surface was '&w4a', 8 bytes per pixel, and every swap was refused).
   if(!strcmp(name,"supportsExtendedXR10Formats") && (!strstr(getprogname(),"Poster") || !strcmp(getprogname(),"PosterBoard")))value=0;
   if(!strcmp(name,"supportsTexture2DMultisampleArray") && singleSample() && honestSamplesEnabled())value=0;
   gAnswers[sel]=value;
   class_addMethod(cls,sel,kind==NMB_ANSWER_COUNT?(IMP)countAnswer:(IMP)flagAnswer,kind==NMB_ANSWER_COUNT?"Q16@0:8":"B16@0:8");
   break;
  case NMB_ANSWER_COUNT_ARG: class_addMethod(cls,sel,(IMP)countArgAnswer,"Q24@0:8Q16");break;
  case NMB_ANSWER_FLAG_ARG: class_addMethod(cls,sel,(IMP)flagArgAnswer,"B24@0:8Q16");break;
  }
 }
 if(Method family=class_getInstanceMethod(cls,@selector(supportsFamily:))) {
  gFamilyAnswer=(BOOL (*)(id,SEL,NSUInteger))method_getImplementation(family);
  method_setImplementation(family,(IMP)familyForCaller);
 }
 if(Method sampleCount=class_getInstanceMethod(cls,@selector(supportsTextureSampleCount:))) {
  gSampleCountAnswer=(BOOL (*)(id,SEL,NSUInteger))method_getImplementation(sampleCount);
  method_setImplementation(sampleCount,(IMP)sampleCountAnswer);
 }
}

// With metal-flow= set (NATIVE_METAL_FLOW), the warm pass and work placement counts go to os_log every ten seconds when they changed.
static void logFlowCounts() {
 const char *setting=getenv("NATIVE_METAL_FLOW");
 if(!setting)return;
 const int on=strcmp(setting,"0")!=0;
 static dispatch_source_t timer;
 timer=dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER,0,0,dispatch_get_global_queue(QOS_CLASS_UTILITY,0));
 dispatch_source_set_timer(timer,dispatch_time(DISPATCH_TIME_NOW,10*NSEC_PER_SEC),10*NSEC_PER_SEC,2*NSEC_PER_SEC);
 dispatch_source_set_event_handler(timer,^{
  static uint64_t last[8];
  uint64_t c[8]={};
  if(!nmb_device_flow_counts(gDevice,c) || !memcmp(c,last,sizeof c))return;
  memcpy(last,c,sizeof c);
  os_log(OS_LOG_DEFAULT,"FL flow=%d w %llu/%llu/%llu %lluK cm %llu/%llu lw %llu le %llu",on,(unsigned long long)c[0],(unsigned long long)c[1],
   (unsigned long long)c[2],(unsigned long long)(c[3]>>10),(unsigned long long)c[4],(unsigned long long)c[5],(unsigned long long)c[6],(unsigned long long)c[7]);
 });
 dispatch_resume(timer);
}

// Report the rewritten runtime's own counters for client processes while work changes.
static void logClientWork() {
 if(!diagOn() || isRenderServer())return;
 static dispatch_source_t timer;
 timer=dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER,0,0,dispatch_get_global_queue(QOS_CLASS_UTILITY,0));
 dispatch_source_set_timer(timer,dispatch_time(DISPATCH_TIME_NOW,30*NSEC_PER_SEC),30*NSEC_PER_SEC,5*NSEC_PER_SEC);
 dispatch_source_set_event_handler(timer,^{
  static uint64_t last[4];
  uint64_t m[32]={};NmbRuntimeMemory memory={};
  if(!nmb_device_runtime_metrics(gDevice,m) || !nmb_device_runtime_memory(gDevice,&memory))return;
  const uint64_t now[4]={m[1],m[10],m[12],m[13]};
  if(!memcmp(now,last,sizeof now))return;
  memcpy(last,now,sizeof now);
  os_log(OS_LOG_DEFAULT,"NativeAdrenoMetal RT2 client: submit %llu pipeline %llu/%lluns translated %llu loaded %llu written %llu | shared %llu private %llu import %llu texture %llu | problems %llu",
   (unsigned long long)m[1],(unsigned long long)m[10],(unsigned long long)m[11],(unsigned long long)m[12],
   (unsigned long long)m[13],(unsigned long long)m[14],(unsigned long long)memory.shared_allocation_bytes,
   (unsigned long long)memory.private_allocation_bytes,(unsigned long long)memory.import_bytes,
   (unsigned long long)memory.texture_block_bytes,(unsigned long long)gProblems.load());
 });
 dispatch_resume(timer);
}

// With diag=1, a process other than the render server also writes where its GPU memory is each time the runtime's blocks pass the
// next power of two from 64 MiB up: a process the kernel ends within seconds of its start (iconservicesagent, which reached
// 450 to 700 MiB of blocks in 2 to 6 s) never reaches the 30 s line above. The line separates what only this stack keeps from what
// the process holds: the bytes of the pooled blocks against the bytes placed in them (the rest is room the pools keep and
// fragmentation), the kept empty blocks, the dedicated blocks and the imports; then what the process declared discardable
// (setPurgeableState:, notePurgeable): requests on buffers, textures and heaps, the bytes volatile and empty now, ever made so,
// made non-volatile again, and the largest such object; then what was done with it (nmb_device_purge_counts): the bytes discarded
// now, discarded at memory pressure and by age so far, placed again by a NonVolatile request and by another use, and those never
// discardable because a CPU pointer or GPU address was handed out. RenderBox keeps its recycled buffers, textures and heaps volatile. At most one line per doubling: a
// 250 ms check that writes nothing else.
static void logClientMemory() {
 if(!diagOn() || isRenderServer())return;
 static dispatch_source_t timer;
 timer=dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER,0,0,dispatch_get_global_queue(QOS_CLASS_UTILITY,0));
 dispatch_source_set_timer(timer,dispatch_time(DISPATCH_TIME_NOW,250*NSEC_PER_MSEC),250*NSEC_PER_MSEC,100*NSEC_PER_MSEC);
 dispatch_source_set_event_handler(timer,^{
  static uint64_t next=64ull<<20;
  uint64_t mc[10]={},pg[16]={};
  if(!nmb_device_memory_counts(gDevice,mc))return;
  const uint64_t blocks=mc[0]+mc[2]+mc[3];
  if(blocks<next)return;
  while(next<=blocks)next<<=1;
  (void)nmb_device_purge_counts(gDevice,pg);
  os_log(OS_LOG_DEFAULT,"NativeAdrenoMetal memory: pooled %lluM placed %lluM empty %lluM dedicated %lluM imported %lluM blocks %llu+%llu | "
   "purgeable req %llu/%llu/%llu volatile %lluM empty %lluM ever %lluM back %lluM largest %lluK | "
   "discarded %lluM pressure %lluM age %lluM again %lluM use %lluM pinned %lluM",
   (unsigned long long)(mc[0]>>20),(unsigned long long)(mc[1]>>20),(unsigned long long)(mc[2]>>20),(unsigned long long)(mc[3]>>20),
   (unsigned long long)(mc[4]>>20),(unsigned long long)mc[6],(unsigned long long)mc[7],
   (unsigned long long)gPurgeable[0].load(),(unsigned long long)gPurgeable[1].load(),(unsigned long long)gPurgeable[2].load(),
   (unsigned long long)(gPurgeable[3].load()>>20),(unsigned long long)(gPurgeable[4].load()>>20),
   (unsigned long long)(gPurgeable[5].load()>>20),(unsigned long long)(gPurgeable[6].load()>>20),
   (unsigned long long)(gPurgeable[7].load()>>10),
   (unsigned long long)(pg[9]>>20),(unsigned long long)(pg[1]>>20),(unsigned long long)(pg[3]>>20),
   (unsigned long long)(pg[5]>>20),(unsigned long long)(pg[7]>>20),(unsigned long long)(pg[11]>>20));
 });
 dispatch_resume(timer);
}

static void renderWorkerStart() {
 // The display and encoder wait on these workers. A default-priority submit,
 // completion or allocator worker can otherwise sit runnable behind app work.
 (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE,0);
 renderWorkers().add();
}
extern "C" bool native_bridge_metal_system_cache(const char *reader,const uint32_t *owners,unsigned count,bool writer) {
 if(gDeviceObject)return false;
 nmb_cache_readable_by_all(writer);
 gSystemCacheState=writer?2:0;gSystemCacheText=writer?"filled here":"";
 if(writer || !reader){(void)nmb_system_cache_open(nullptr,nullptr,0);return writer;}
 if(nmb_system_cache_open(reader,owners,count)){gSystemCacheState=1;gSystemCacheText=reader;return true;}
 gSystemCacheState=3;gSystemCacheText=nmb_last_error();
 return false;
}
extern "C" id native_bridge_metal_open(const char *loader,const char *cache,uint64_t registryID,void (*missing)(const char *,const char *)) {
 if(gDeviceObject)return gDeviceObject;
 const char *phase1=getenv("SHENG_PHASE1_OBS");
 gPhase1=phase1 && !strcmp(phase1,"1");
 const char *phase1ShEnv=getenv("SHENG_PHASE1_SH");
 gPhase1Sh=gPhase1 && phase1ShEnv && !strcmp(phase1ShEnv,"1");
 uint64_t preCacheFiles=0,preCacheBytes=0,preCacheUptimeUs=nowUs();
 if(gPhase1Sh && cache && *cache) scanCacheDirPreOpen(cache,&preCacheFiles,&preCacheBytes);
 gMissing=missing;gInFlight=[NSMutableSet set];
 if(cache && *cache){configureShaderDiskCache(cache);gCacheRoot=cache;}
 const bool renderStderr=diagOn() && nativeIsRenderServer();
 if(diagOn() && !gCacheRoot.empty() && (renderStderr || (getenv("NATIVE_METAL_DUMP_CB") && !strcmp(getprogname(),"iconservicesagent")))) {
  const std::string path=gCacheRoot+"/runtime-stderr.log";
  const int fd=open(path.c_str(),O_WRONLY|O_CREAT|(renderStderr?O_APPEND:O_TRUNC)|O_CLOEXEC|O_NOFOLLOW,0600);
  if(fd>=0) {
   dprintf(fd,"native-metal runtime stderr boot=%s pid=%d\n",getenv("NATIVE_METAL_BOOT_SESSION")?:"unknown",getpid());
   if(fd!=STDERR_FILENO){dup2(fd,STDERR_FILENO);close(fd);}
  }
 }
 gDevice=nativeIsRenderServer()?nmb_device_open_with_worker_start(loader,cache,renderWorkerStart):nmb_device_open(loader,cache);
 if(loader){gLoaderPath=loader;strlcpy(gPhase1LoaderPath,loader,sizeof gPhase1LoaderPath);}
 if(diagOn() && loader) {
  if(gpuTraceOn())if(void *library=dlopen(loader,RTLD_NOW|RTLD_NOLOAD))
   gFrameTransport=(bool (*)(uint32_t,const void *,uint32_t))dlsym(library,"tu_darwin_frame_diagnostic");
  nmb_gpu_diagnostic_hook(frameRuntime);
 }
 if(!gDevice){NBLOG(@"native-metal: device refused: %s",nmb_last_error());return nil;}
 if(loader) {
  if(void *h=dlopen(loader,RTLD_NOW|RTLD_NOLOAD)) {
   auto supportsManifest=(uint32_t (*)(void))dlsym(h,"tu_darwin_supports_submit_manifest");
   if(supportsManifest && supportsManifest()!=0) nmb_device_set_darwin_submit_manifest(gDevice,true);
   auto setDontCare=(void (*)(void *,uint32_t,bool,bool))dlsym(h,"tu_darwin_set_renderpass_store_dontcare");
   if(setDontCare) nmb_device_set_turnip_store_dontcare_hook(gDevice,setDontCare);
   auto querySurfaceGen=(uint64_t (*)(uint64_t))dlsym(h,"tu_darwin_query_surface_gen");
   if(querySurfaceGen) nmb_device_set_turnip_surface_gen_hook(gDevice,querySurfaceGen);
   if(gPhase1) {
    auto setTag=(void (*)(const void *))dlsym(h,"tu_darwin_phase1_set_pass_tag");
    auto setSubmit=(void (*)(uint64_t))dlsym(h,"tu_darwin_phase1_set_submit_seq");
    if(setTag || setSubmit) nmb_device_set_phase1_turnip_hooks(gDevice,setTag,setSubmit);
   }
   dlclose(h);
  }
 }
 watchImportPressure();
 logFlowCounts();
 logClientWork();
 logClientMemory();
 // Where this process's pipeline cache is and whose it is: a cache serves the processes of its user that may write its directory.
 // Then the system layer: read from its directory, filled by this process, refused with the level and why, or not named.
 if(diagOn() || logGpuOn()) {
  static const char *const kStates[]={"none","read","filled","refused"};
  os_log(OS_LOG_DEFAULT,"NativeAdrenoMetal cache: %{public}s uid %d system %{public}s %{public}s",cache?cache:"none",(int)getuid(),
   kStates[gSystemCacheState],gSystemCacheText.c_str());
 }
 if(gPhase1Sh) {
  const char *outEnv=getenv("SHENG_PHASE1_OUT");
  if(nativeIsRenderServer()) {
   std::string directory=cache?cache:"/private/var/tmp/NativeAdrenoMetal.trace";
   if((mkdir("/private/var/tmp/NativeAdrenoMetal.trace",0755)==0 || errno==EEXIST) &&
      access("/private/var/tmp/NativeAdrenoMetal.trace",W_OK)==0) directory="/private/var/tmp/NativeAdrenoMetal.trace";
   gJournalPath=directory+"/pipelines-ws.log";
   unlink(gJournalPath.c_str());
  } else if(outEnv && *outEnv) {
   mkdir(outEnv,0755);
   gJournalPath=std::string(outEnv)+"/pipelines-obs5.log";
   unlink(gJournalPath.c_str());
  }
  if(!gJournalPath.empty()) {
   gJournalBegan=nowUs();
   char hdr[256];
   snprintf(hdr,sizeof hdr,"H cache_dir_pre_files=%llu cache_dir_pre_bytes=%llu uptime_us=%llu pid=%d",
            (unsigned long long)preCacheFiles,(unsigned long long)preCacheBytes,
            (unsigned long long)preCacheUptimeUs,(int)getpid());
   journal(hdr);
   journalFlush();
  }
 } else if(cache && logGpuOn()) {
  // The render server's journal lies beside its frame trace where that directory exists (macOS: the test run reads it back from there).
  std::string directory=cache;
  if(nativeIsRenderServer() && (mkdir("/private/var/tmp/NativeAdrenoMetal.trace",0755)==0 || errno==EEXIST) &&
     access("/private/var/tmp/NativeAdrenoMetal.trace",W_OK)==0)directory="/private/var/tmp/NativeAdrenoMetal.trace";
  gJournalPath=directory+"/pipelines-"+std::to_string(getpid())+".log";gJournalBegan=nowUs();
  if(directory!=cache)unlink(gJournalPath.c_str());   // one boot's journal: the render server has the same pid at every boot
 }
 char name[128]={};nmb_device_name(gDevice,name,sizeof name);gName=[NSString stringWithUTF8String:name];gRegistryID=registryID;
 // The target families supportsFamily: answers true, with the rows of Apple's tables the device does not meet in them (nmb_device_family_waivers).
 {char waived[4096]={};nmb_device_family_waivers(gDevice,waived,sizeof waived);
  for(char *line=waived,*next;*line;line=next){next=strchr(line,'\n');if(next)*next++=0;else next=line+strlen(line);journal(std::string("F ")+line);}}
 Class base=objc_getClass("_MTLDevice");
#if !TARGET_OS_IPHONE
 // Host instrument: on NSObject every selector a client sends that this file lacks reaches the missing hook, instead of the host's
 // own _MTLDevice implementation.
 if(getenv("NMB_DEVICE_BASE_NSOBJECT"))base=[NSObject class];
#endif
#if TARGET_OS_IPHONE
 // The target's base class ABI (iPadOS 17.7.11, 536 bytes): the dynamic subclass adds no instance variables and reads none of the base's,
 // so only 17's size is held to; the arm64e build (iPadOS 27, whose _MTLDevice is larger) needs the class to exist.
#if defined(__arm64e__)
 if(!base){NBLOG(@"native-metal: no _MTLDevice");return nil;}
#else
 if(!base || class_getInstanceSize(base)!=536){NBLOG(@"native-metal: unexpected _MTLDevice ABI");return nil;}
#endif
#endif
 if(!base)base=[NSObject class];
 Class cls=objc_allocateClassPair(base,"NativeBridgeMetalDevice",0);if(!cls)return nil;
 unsigned count=0;Method *methods=class_copyMethodList([NBDeviceMethods class],&count);
 for(unsigned i=0;i<count;i++)class_addMethod(cls,method_getName(methods[i]),method_getImplementation(methods[i]),method_getTypeEncoding(methods[i]));
 free(methods);installAnswers(cls);class_addProtocol(cls,@protocol(MTLDevice));
 // The original registration (_MTLAddDevice) asserts that a plugin's device conforms to Metal's private device protocol as well; the target's own
 // drivers get it from their IOGPU base class. Conformance only answers conformsToProtocol:, the methods are still looked up one by one.
 if(Protocol *spi=objc_getProtocol("MTLDeviceSPI"))class_addProtocol(cls,spi);
{// Clients check the object protocols (MPSCommandBufferImageCache's init returns nil for a command buffer that is not an MTLCommandBuffer).
  static const char *const conformances[][2]={
   {"NBBuffer","MTLBuffer"},{"NBTexture","MTLTexture"},{"NBLibrary","MTLLibrary"},{"NBFunction","MTLFunction"},
   {"NBComputePipeline","MTLComputePipelineState"},{"NBRenderPipeline","MTLRenderPipelineState"},{"NBSampler","MTLSamplerState"},
   {"NBDepthStencil","MTLDepthStencilState"},{"NBEvent","MTLEvent"},{"NBSharedEvent","MTLSharedEvent"},{"NBFence","MTLFence"},
   {"NBQueue","MTLCommandQueue"},{"NBCommandBuffer","MTLCommandBuffer"},{"NBEncoder","MTLCommandEncoder"},
   {"NBComputeEncoder","MTLComputeCommandEncoder"},{"NBRenderEncoder","MTLRenderCommandEncoder"},{"NBBlitEncoder","MTLBlitCommandEncoder"},
   {"NBHeap","MTLHeap"},{"NBBinaryArchive","MTLBinaryArchive"}};
  for(const auto &c:conformances){Class k=objc_getClass(c[0]);Protocol *pr=objc_getProtocol(c[1]);if(k&&pr)class_addProtocol(k,pr);}}
 objc_registerClassPair(cls);
 gDeviceObject=[cls new];
 if(gDeviceObject && iconMetalTrace()) {
  char text[88];
  snprintf(text,sizeof(text),"metal-device %s reg=%llx %.42s",class_getName(cls),(unsigned long long)registryID,name);
  iconMetalText(text);
 }
 return gDeviceObject;
}

// Bare AIR bitcode (no metallib wrapper), which Metal itself refuses: for the bridge's own fixtures only.
extern "C" id native_bridge_metal_library_with_air(const void *bytes,size_t length) {
 NmbLibrary *handle=gDevice?nmb_library_new(gDevice,bytes,length,true):nullptr;if(!handle)return nil;
 NBLibrary *library=[NBLibrary new];library.handle=handle;return library;
}
extern "C" bool native_bridge_metal_shader_cache_stats(NmbShaderCacheStats *out) {
 return gDevice && nmb_device_shader_cache_stats(gDevice,out);
}
extern "C" bool native_bridge_metal_work_stats(uint64_t out[10]) {
 return gDevice && nmb_device_work_stats(gDevice,out);
}

extern "C" size_t native_bridge_metal_status(char *out,size_t size) {
 std::lock_guard<std::mutex> lock(gProblemLock);
 return (size_t)snprintf(out,size,"c%llu/%llu d%llu p%llu x%llu R%llu D%llu F%llu M%llu C%llu B%llu %s | %s",(unsigned long long)gCommits.load(),(unsigned long long)gCommitFailures.load(),(unsigned long long)gCompleted.load(),
  (unsigned long long)gPipelines.load(),(unsigned long long)gProblems.load(),(unsigned long long)gPasses.load(),(unsigned long long)gDraws.load(),(unsigned long long)gFullScreenPasses.load(),(unsigned long long)(gBiggestPass.load()>>10),(unsigned long long)gDispatches.load(),(unsigned long long)gBlits.load(),gLastProblems[0],gLastProblems[1]);
}

static size_t native_bridge_metal_formats_locked(char *out,size_t size) {
 int n=snprintf(out,size,"tex x%llu s%llu/%llu p%llu b%llu f",(unsigned long long)gTextureRefusals.load(),(unsigned long long)gSurfaceTextures.load(),
              (unsigned long long)gSurfaceRefusals.load(),(unsigned long long)gSurfacePlanar.load(),(unsigned long long)gSurfaceB3a8.load());
 for(unsigned i=0;i<gFormatCount && n>0 && (size_t)n<size;i++)n+=snprintf(out+n,size-(size_t)n,"%u ",gFormats[i]);
 return n>0?(size_t)n:0;
}
// The benchmark's rows (native_bridge_metal_benchmark), kept for the telemetry table.
static std::mutex gBenchLock;
static char gBench[4][96];
static std::atomic<unsigned> gBenchRuns;
extern "C" size_t native_bridge_metal_benchmark(id device,const char *metallib,unsigned pairs,char *out,size_t size) {
 auto now=[]{return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);};
 // the first run fills rows 0-1 (Y, Y1), a later one rows 2-3 (Z, Z1), so a busy and an idle run are both kept
 const unsigned base=gBenchRuns++?2u:0u;
 auto put=[&](unsigned row,const char *format,auto... args){std::lock_guard<std::mutex> lock(gBenchLock);snprintf(gBench[base+row],sizeof gBench[base+row],format,args...);
  if(base)gBench[base+row][0]='Z';};
 // compute: a dependent integer chain (no memory), 100M steps
 uint64_t t=now(),x=0x9e3779b97f4a7c15ull;
 for(uint32_t i=0;i<100000000u;i++){x^=x<<13;x^=x>>7;x^=x<<17;}
 const uint64_t computeUs=(now()-t)/1000;
 // first touch: 32 MiB of fresh anonymous memory (the tablet's free memory is small), one store per 4 KiB page (the kernel's fault and zero-fill), then four memsets of it
 const size_t bytes=32u<<20;
 uint64_t faultUs=0,fillUs=0,shaUs=0;
 void *m=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
 if(m!=MAP_FAILED) {
  volatile uint8_t *b=(volatile uint8_t *)m;
  t=now();for(size_t at=0;at<bytes;at+=4096)b[at]=1;faultUs=(now()-t)/1000;
  t=now();for(int k=0;k<4;k++)memset(m,k,bytes);fillUs=(now()-t)/1000;
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  t=now();CC_SHA256(m,(CC_LONG)(16u<<20),digest);shaUs=(now()-t)/1000;
  x^=digest[0];
  munmap(m,bytes);
 }
 put(0,"Y cpu=%llums(100M) fault=%lluus/32MiB=%lluns/pg fill=%lluMB/s sha=%lluMB/s %llx",(unsigned long long)(computeUs/1000),
  (unsigned long long)faultUs,(unsigned long long)(faultUs*1000/8192),(unsigned long long)(fillUs?4ull*32*1000000/fillUs:0),
  (unsigned long long)(shaUs?16ull*1000000/shaUs:0),(unsigned long long)(x&0xf));
 // pipelines: the host tool's pairs, in its order
 uint64_t made=0,refused=0,createUs=0,createMax=0,drawUs=0,drawMax=0,libraryUs=0;
 @autoreleasepool {
  id<MTLDevice> dev=(id<MTLDevice>)device;NSError *error=nil;
  t=now();
  id<MTLLibrary> qc=metallib?[dev newLibraryWithURL:[NSURL fileURLWithPath:@(metallib)] error:&error]:nil;
  libraryUs=(now()-t)/1000;
  if(qc) {
   NSArray<NSString *> *names=qc.functionNames;
   id<MTLCommandQueue> queue=[dev newCommandQueue];
   MTLTextureDescriptor *td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:64 height:64 mipmapped:NO];
   td.usage=MTLTextureUsageRenderTarget;
   id<MTLTexture> target=[dev newTextureWithDescriptor:td];
   id<MTLBuffer> zeros=[dev newBufferWithLength:65536 options:MTLResourceStorageModeShared];
   unsigned n=0;
   for(NSString *name in names) {
    if(n>=pairs)break;
    id<MTLFunction> f=[qc newFunctionWithName:name];
    if(f.functionType!=MTLFunctionTypeVertex)continue;
    NSString *fragmentName=[name stringByReplacingOccurrencesOfString:@"_vert_" withString:@"_frag_"];
    if([fragmentName isEqualToString:name] || ![names containsObject:fragmentName])continue;
    ++n;
    MTLRenderPipelineDescriptor *d=[MTLRenderPipelineDescriptor new];
    d.vertexFunction=f;d.fragmentFunction=[qc newFunctionWithName:fragmentName];
    d.colorAttachments[0].pixelFormat=MTLPixelFormatBGRA8Unorm;
    t=now();
    id<MTLRenderPipelineState> state=[dev newRenderPipelineStateWithDescriptor:d error:&error];
    const uint64_t took=(now()-t)/1000;
    if(!state){++refused;continue;}
    ++made;createUs+=took;createMax=std::max(createMax,took);
    t=now();
    MTLRenderPassDescriptor *pass=[MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture=target;pass.colorAttachments[0].loadAction=MTLLoadActionClear;pass.colorAttachments[0].storeAction=MTLStoreActionStore;
    id<MTLCommandBuffer> commands=[queue commandBuffer];
    id<MTLRenderCommandEncoder> encoder=[commands renderCommandEncoderWithDescriptor:pass];
    [encoder setRenderPipelineState:state];
    for(NSUInteger i=0;i<8;++i){[encoder setVertexBuffer:zeros offset:0 atIndex:i];[encoder setFragmentBuffer:zeros offset:0 atIndex:i];}
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [encoder endEncoding];[commands commit];[commands waitUntilCompleted];
    const uint64_t drew=(now()-t)/1000;
    drawUs+=drew;drawMax=std::max(drawMax,drew);
   }
  }
 }
 put(1,"Y1 qc lib=%llums made=%llu refused=%llu create=%llums max=%llums draw=%llums max=%llums",(unsigned long long)(libraryUs/1000),
  (unsigned long long)made,(unsigned long long)refused,(unsigned long long)(createUs/1000),(unsigned long long)(createMax/1000),
  (unsigned long long)(drawUs/1000),(unsigned long long)(drawMax/1000));
 size_t at=0;
 if(out && size) {
  std::lock_guard<std::mutex> lock(gBenchLock);
  out[0]=0;for(unsigned r=base;r<base+2;r++)at+=(size_t)snprintf(out+at,size>at?size-at:0,"%s\n",gBench[r]);
 }
 return at;
}
// The process's threads by the CPU time they used since the last call (the first call: since each began), for the telemetry's TH rows:
// what the process's CPU share in a process listing is made of, taken in the process itself, where a sampling tool on a loaded
// system got 15 to 47 samples in four seconds. Names lose "com.apple.", and "coreanimation." and "metal2vulkan-" become "ca." and
// "m2v-"; a thread without one is its id's low 16 bits.
struct ThreadCpu {uint64_t us;char name[16];};
static unsigned threadCpuTop(ThreadCpu *top,unsigned max,uint64_t *totalUs,uint64_t *windowUs) {
 static std::mutex lock;
 static std::unordered_map<uint64_t,uint64_t> last;
 static uint64_t lastAt;
 std::lock_guard<std::mutex> hold(lock);
 thread_act_array_t threads=nullptr;mach_msg_type_number_t count=0;
 if(task_threads(mach_task_self(),&threads,&count)!=KERN_SUCCESS)return 0;
 std::unordered_map<uint64_t,uint64_t> seen;
 std::vector<ThreadCpu> used;
 uint64_t total=0;
 for(mach_msg_type_number_t i=0;i<count;i++) {
  thread_identifier_info_data_t id={};mach_msg_type_number_t idCount=THREAD_IDENTIFIER_INFO_COUNT;
  thread_extended_info_data_t info={};mach_msg_type_number_t infoCount=THREAD_EXTENDED_INFO_COUNT;
  if(thread_info(threads[i],THREAD_IDENTIFIER_INFO,(thread_info_t)&id,&idCount)==KERN_SUCCESS &&
     thread_info(threads[i],THREAD_EXTENDED_INFO,(thread_info_t)&info,&infoCount)==KERN_SUCCESS) {
   const uint64_t us=(info.pth_user_time+info.pth_system_time)/1000;
   seen[id.thread_id]=us;
   const auto before=last.find(id.thread_id);
   const uint64_t delta=before==last.end()?us:us>before->second?us-before->second:0;
   total+=delta;
   if(delta>=1000) {   // a millisecond or more: the rows show milliseconds
    ThreadCpu t={delta,{}};
    const char *name=info.pth_name;
    if(!strncmp(name,"com.apple.",10))name+=10;
    if(!strncmp(name,"metal2vulkan-",13))snprintf(t.name,sizeof t.name,"m2v-%s",name+13);
    else if(!strncmp(name,"coreanimation.",14))snprintf(t.name,sizeof t.name,"ca.%s",name+14);
    else if(name[0])strlcpy(t.name,name,sizeof t.name);
    else snprintf(t.name,sizeof t.name,"#%04llx",(unsigned long long)(id.thread_id&0xffff));
    for(char &c:t.name)if(c==' ' || c==':')c='_';
    used.push_back(t);
   }
  }
  mach_port_deallocate(mach_task_self(),threads[i]);
 }
 vm_deallocate(mach_task_self(),(vm_address_t)threads,count*sizeof(thread_act_t));
 last.swap(seen);
 const uint64_t now=nowUs();
 *windowUs=lastAt?now-lastAt:0;lastAt=now;*totalUs=total;
 std::sort(used.begin(),used.end(),[](const ThreadCpu &a,const ThreadCpu &b){return a.us>b.us;});
 const unsigned n=(unsigned)std::min<size_t>(used.size(),max);
 for(unsigned i=0;i<n;i++)top[i]=used[i];
 return n;
}
// Serialized bounded OBS-5 / Phase-1 ring + correlation-ring writer.
// All statics touched here are trivial POD / PTHREAD_MUTEX_INITIALIZER so C++ LIFO atexit teardown
// can never destroy mutex/buffers/paths before native_bridge_metal_phase1_flush() or the observer runs.
static pthread_mutex_t gPhase1SampleMutex = PTHREAD_MUTEX_INITIALIZER;
static uint64_t gPhase1LastSeq = 0;
static char gPhase1RootDir[PATH_MAX];
static char gPhase1CorrPath[PATH_MAX];
static bool gPhase1IsObs5 = false;
static bool gPhase1SnappedDrag = false;
static bool gPhase1SnappedCc = false;
static uint8_t gPhase1CorrBuf[40 + 4096 * 88];
using Phase1SnapshotFn = uint32_t (*)(uint64_t *, uint32_t);
using Phase1CorrSnapshotFn = uint32_t (*)(void *, uint32_t, uint64_t *, uint64_t *);
static Phase1SnapshotFn gPhase1SnapshotTu1 = nullptr;
static Phase1SnapshotFn gPhase1SnapshotTu2 = nullptr;
static Phase1CorrSnapshotFn gPhase1SnapshotCorr = nullptr;
static void phase1ResolveTurnipLocked(void) {
 if(!gPhase1SnapshotTu1 && gPhase1LoaderPath[0]) {
  if(void *h=dlopen(gPhase1LoaderPath,RTLD_NOW|RTLD_NOLOAD)) {
   gPhase1SnapshotTu1=(Phase1SnapshotFn)dlsym(h,"tu_darwin_phase1_obs_snapshot");
   gPhase1SnapshotTu2=(Phase1SnapshotFn)dlsym(h,"tu_darwin_phase1_obs_v2_snapshot");
   gPhase1SnapshotCorr=(Phase1CorrSnapshotFn)dlsym(h,"tu_darwin_phase1_corr_snapshot");
   dlclose(h);
  }
 }
}

struct Phase1PthreadGuard {
 pthread_mutex_t *m;
 explicit Phase1PthreadGuard(pthread_mutex_t *lock) : m(lock) { pthread_mutex_lock(m); }
 ~Phase1PthreadGuard() { pthread_mutex_unlock(m); }
};

static void writeAtomicFile(const char *path,const void *data,size_t bytes,mode_t mode) {
 if(!path || !*path || !data || !bytes)return;
 char tmp[PATH_MAX];
 if(snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp)return;
 int fd=open(tmp,O_WRONLY|O_CREAT|O_TRUNC|O_NOFOLLOW|O_CLOEXEC,mode);
 if(fd<0)return;
 size_t done=0;
 const uint8_t *src=static_cast<const uint8_t *>(data);
 while(done<bytes) {
  const ssize_t n=write(fd,src+done,bytes-done);
  if(n<0 && errno==EINTR)continue;
  if(n<=0)break;
  done+=(size_t)n;
 }
 close(fd);
 if(done==bytes) rename(tmp,path);
 else unlink(tmp);
}
static time_t gPhase1StartSec=0;
static char gPhase1ImJsonBuf[65536];
static void phase1WriteImJsonLocked(const uint64_t im[64],mode_t mode) {
 if(!gPhase1RootDir[0] || !gDevice) return;
 uint64_t top[16*16]={};uint32_t nTop=0;
 (void)nmb_device_phase1_im_top16(gDevice,top,16,&nTop);
 using ull=unsigned long long;
 char *buf=gPhase1ImJsonBuf;const size_t cap=sizeof gPhase1ImJsonBuf;size_t at=0;
 auto app=[&](const char *fmt,auto... args){
  if(at+2>=cap)return;
  int n=snprintf(buf+at,cap-at,fmt,args...);
  if(n>0) at+=(size_t)n<(cap-at)?(size_t)n:(cap-at-1);
 };
 const uint64_t amin=gImSurfaceAllocMin.load(std::memory_order_relaxed);
 app("{\"schema\":1,\"uptime_us\":%llu,\"im0\":{\"page_size\":%llu,\"surfaces\":%llu,\"unaligned_h\":%llu,\"alloc_min\":%llu,\"alloc_max\":%llu},\"im1\":[",
     (ull)nowUs(),(ull)gImPageSize.load(std::memory_order_relaxed),(ull)gImSurfaceCount.load(std::memory_order_relaxed),
     (ull)gImSurfaceUnalignedH.load(std::memory_order_relaxed),(ull)(amin==UINT64_MAX?0:amin),
     (ull)gImSurfaceAllocMax.load(std::memory_order_relaxed));
 for(unsigned i=0;i<64;++i) app(i?",%llu":"%llu",(ull)im[i]);
 app("%s","],\"top16\":[");
 for(uint32_t i=0;i<nTop;++i) {
  const uint64_t *r=top+i*16;
  app("%s{\"w\":%llu,\"h\":%llu,\"bpr\":%llu,\"at\":%llu,\"blk\":%llu,\"lay\":%llu,\"req\":%llu,\"aln\":%llu,\"fmt\":%llu,\"usg\":%llu,\"flg\":%llu,\"crt\":%llu,\"up_n\":%llu,\"up_b\":%llu,\"rb_n\":%llu,\"rb_b\":%llu}",
      i?",":"",(ull)r[0],(ull)r[1],(ull)r[2],(ull)r[3],(ull)r[4],(ull)r[5],(ull)r[6],(ull)r[7],
      (ull)r[8],(ull)r[9],(ull)r[10],(ull)r[11],(ull)r[12],(ull)r[13],(ull)r[14],(ull)r[15]);
 }
 uint64_t ic3[32*18]={}; uint32_t nIc3=0;
 if(nmb_device_phase1_ic3_detail(gDevice,ic3,32,&nIc3) && nIc3>0) {
  app("%s","],\"ic3_detail\":[");
  static const char *const kCauseNames[5]={"Pitch","RenderReach","Alignment","ImageMemory","Other"};
  for(uint32_t i=0;i<nIc3;++i) {
   const uint64_t *r=ic3+i*18;
   const char *cn=r[0]<5?kCauseNames[r[0]]:"Other";
   const char *rw=(r[13] && r[15])?"both":(r[13]?"up":(r[15]?"rb":"none"));
   app("%s{\"cause\":\"%s\",\"w\":%llu,\"h\":%llu,\"off\":%llu,\"bpr\":%llu,\"pitch\":%llu,\"plen\":%llu,\"lay\":%llu,\"req\":%llu,\"fmt\":%llu,\"usg\":%llu,\"flg\":%llu,\"crt\":%llu,\"up_n\":%llu,\"up_b\":%llu,\"rb_n\":%llu,\"rb_b\":%llu,\"sm_n\":%llu,\"rw\":\"%s\"}",
       i?",":"",cn,(ull)r[1],(ull)r[2],(ull)r[3],(ull)r[4],(ull)r[5],(ull)r[6],(ull)r[7],(ull)r[8],
       (ull)r[9],(ull)r[10],(ull)r[11],(ull)r[12],(ull)r[13],(ull)r[14],(ull)r[15],(ull)r[16],(ull)r[17],rw);
  }
 }
 app("%s","]}\n");
 char path[PATH_MAX];
 const char *fname=gPhase1IsObs5?"phase1.obs5.im.json":"phase1.ws.im.json";
 if(snprintf(path,sizeof path,"%s/%s",gPhase1RootDir,fname)<(int)sizeof path)
  writeAtomicFile(path,buf,at,mode);
}
static void phase1WritePfJsonLocked(const uint64_t pf1[12],bool havePf1,const uint64_t pfExec[10],mode_t mode) {
 if(!gPhase1RootDir[0] || !gDevice) return;
 using ull=unsigned long long;
 const char *env=getenv("METAL2VULKAN_PASS_FUSION");
 const unsigned enabled=(env && strcmp(env,"1")==0)?1u:0u;
 uint64_t m47[6]={}; uint32_t m47W=0;
 (void)nmb_device_phase1_m47_stats(gDevice,m47,6,&m47W);
 char buf[1280]={};
 int n=snprintf(buf,sizeof buf,
  "{\"schema\":1,\"uptime_us\":%llu,\"pass_fusion_enabled\":%u,"
  "\"fused_pairs\":%llu,\"deferred_parks\":%llu,\"deferred_flushes\":%llu,"
  "\"fused_chain_max\":%llu,\"fused_saved_barriers\":%llu,"
  "\"fb_inpass_enabled\":%llu,\"fb_inpass_barriers\":%llu,\"fb_lazy_begins_saved\":%llu,"
  "\"fb_inpass_cross_pixel_fallbacks\":%llu,"
  "\"m47\":[%llu,%llu,%llu,%llu,%llu,%llu],"
  "\"pf1\":[%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu]}\n",
  (ull)nowUs(),enabled,(ull)pfExec[1],(ull)pfExec[2],(ull)pfExec[3],(ull)pfExec[4],(ull)pfExec[5],
  (ull)pfExec[6],(ull)pfExec[7],(ull)pfExec[8],(ull)pfExec[9],
  (ull)m47[0],(ull)m47[1],(ull)m47[2],(ull)m47[3],(ull)m47[4],(ull)m47[5],
  (ull)(havePf1?pf1[0]:0),(ull)(havePf1?pf1[1]:0),(ull)(havePf1?pf1[2]:0),(ull)(havePf1?pf1[3]:0),
  (ull)(havePf1?pf1[4]:0),(ull)(havePf1?pf1[5]:0),(ull)(havePf1?pf1[6]:0),(ull)(havePf1?pf1[7]:0),
  (ull)(havePf1?pf1[8]:0),(ull)(havePf1?pf1[9]:0),(ull)(havePf1?pf1[10]:0),(ull)(havePf1?pf1[11]:0));
 if(n<=0) return;
 size_t len=(size_t)n<sizeof buf?(size_t)n:(sizeof buf-1);
 char path[PATH_MAX];
 const char *fname=gPhase1IsObs5?"phase1.obs5.pf.json":"phase1.ws.pf.json";
 if(snprintf(path,sizeof path,"%s/%s",gPhase1RootDir,fname)<(int)sizeof path)
  writeAtomicFile(path,buf,len,mode);
}
static void phase1WriteCpuProfJsonLocked(mode_t mode) {
 if(!gPhase1RootDir[0] || !cpuProfOn()) return;
 using ull=unsigned long long;
 CpuProfTier tiers[4];
 CpuProfSample samples[kCpuProfMaxSamples];
 size_t nSamples=0;
 {
  std::lock_guard<std::mutex> lock(gCpuProfLock);
  memcpy(tiers,gCpuProfTiers,sizeof tiers);
  nSamples=gCpuProfSampleCount;
  if(nSamples) memcpy(samples,gCpuProfSamples,nSamples*sizeof(CpuProfSample));
 }
 static char buf[98304];
 size_t at=0,cap=sizeof buf;
 auto app=[&](const char *fmt,auto... args){
  if(at+2>=cap)return;
  int n=snprintf(buf+at,cap-at,fmt,args...);
  if(n>0) at+=(size_t)n<(cap-at)?(size_t)n:(cap-at-1);
 };
 static const char *const kTierNames[4]={"p1_8","p9_50","p51_110","p111_plus"};
 app("{\"schema\":1,\"uptime_us\":%llu,\"encode_thread\":%u,\"tiers\":[",(ull)nowUs(),gEncodeThread?1u:0u);
 for(unsigned i=0;i<4;++i) {
  const CpuProfTier &t=tiers[i];
  app("%s{\"name\":\"%s\",\"sub\":%llu,\"pass\":%llu,\"beg\":%llu,\"drw\":%llu,\"set\":%llu,\"bar\":%llu,"
      "\"c_wall\":%llu,\"c_cpu\":%llu,\"c_mtl\":%llu,\"own\":%llu,\"own_n\":%llu,\"nfmt\":%llu,\"mkenc\":%llu,"
      "\"flsh\":%llu,\"flsh_n\":%llu,\"end_flsh\":%llu,\"fsurf\":%llu,"
      "\"eq_w\":%llu,\"e_wall\":%llu,\"e_cpu\":%llu,\"e_bat\":%llu,"
      "\"m_beg\":%llu,\"m_st\":%llu,\"m_bar\":%llu,\"m_end\":%llu,\"m_fin\":%llu,\"obs3\":%llu,"
      "\"tu_beg\":%llu,\"tu_bind\":%llu,\"tu_drw\":%llu,\"tu_bar\":%llu,\"tu_end\":%llu,\"tu_ecb\":%llu,\"tu_sub\":%llu,"
      "\"r_cpu\":%llu,\"s_cpu\":%llu}",
      i?",":"",kTierNames[i],(ull)t.submits,(ull)t.passes,(ull)t.vkBegins,(ull)t.draws,(ull)t.vkSetCalls,(ull)t.vkBarriers,
      (ull)(t.callerWallNs/1000),(ull)(t.callerCpuNs/1000),(ull)(t.callerMetalNs/1000),(ull)(t.objcOwnNs/1000),(ull)t.objcOwnCalls,
      (ull)(t.objcNoteFmtNs/1000),(ull)(t.objcMakeEncNs/1000),(ull)(t.objcFlushNs/1000),(ull)t.objcFlushCalls,
      (ull)t.objcEndEncFlushes,(ull)(t.flushSurfacesNs/1000),
      (ull)(t.encQueueWaitNs/1000),(ull)(t.encWallNs/1000),(ull)(t.encCpuNs/1000),(ull)t.encBatches,
      (ull)(t.m2vPassBeginNs/1000),(ull)(t.m2vStateDescNs/1000),(ull)(t.m2vBarrierPlanNs/1000),
      (ull)(t.m2vPassEndNs/1000),(ull)(t.m2vFinishNs/1000),(ull)(t.obs3RecordNs/1000),
      (ull)(t.tuBeginNs/1000),(ull)(t.tuBindSetNs/1000),(ull)(t.tuDrawNs/1000),(ull)(t.tuBarrierNs/1000),
      (ull)(t.tuEndNs/1000),(ull)(t.tuEndCbNs/1000),(ull)(t.tuQueueSubmitNs/1000),
      (ull)(t.m2vRecCpuNs/1000),(ull)(t.m2vSubCpuNs/1000));
 }
 app("%s","],\"samples\":[");
 for(size_t i=0;i<nSamples;++i) {
  const CpuProfSample &x=samples[i];
  app("%s{\"t\":%llu,\"seq\":%llu,\"pass\":%llu,\"beg\":%llu,\"drw\":%llu,\"set\":%llu,\"bar\":%llu,"
      "\"c_wall\":%llu,\"c_cpu\":%llu,\"c_mtl\":%llu,\"own\":%llu,\"own_n\":%llu,\"nfmt\":%llu,\"mkenc\":%llu,"
      "\"flsh\":%llu,\"flsh_n\":%llu,\"end_flsh\":%llu,\"fsurf\":%llu,"
      "\"eq_w\":%llu,\"e_wall\":%llu,\"e_cpu\":%llu,\"e_bat\":%llu,"
      "\"m_beg\":%llu,\"m_st\":%llu,\"m_bar\":%llu,\"m_end\":%llu,\"m_fin\":%llu,\"obs3\":%llu,"
      "\"tu_beg\":%llu,\"tu_bind\":%llu,\"tu_drw\":%llu,\"tu_bar\":%llu,\"tu_end\":%llu,\"tu_ecb\":%llu,\"tu_sub\":%llu,"
      "\"r_cpu\":%llu,\"s_cpu\":%llu}",
      i?",":"",(ull)x.uptimeUs,(ull)x.submitSeq,(ull)x.passes,(ull)x.vkBegins,(ull)x.draws,(ull)x.vkSetCalls,(ull)x.vkBarriers,
      (ull)x.callerWallUs,(ull)x.callerCpuUs,(ull)x.callerMetalUs,(ull)x.objcOwnUs,(ull)x.objcOwnCalls,(ull)x.objcNoteFmtUs,(ull)x.objcMakeEncUs,
      (ull)x.objcFlushUs,(ull)x.objcFlushCalls,(ull)x.objcEndEncFlushes,(ull)x.flushSurfacesUs,
      (ull)x.encQueueWaitUs,(ull)x.encWallUs,(ull)x.encCpuUs,(ull)x.encBatches,
      (ull)x.m2vPassBeginUs,(ull)x.m2vStateDescUs,(ull)x.m2vBarrierPlanUs,(ull)x.m2vPassEndUs,(ull)x.m2vFinishUs,(ull)x.obs3RecordUs,
      (ull)x.tuBeginUs,(ull)x.tuBindSetUs,(ull)x.tuDrawUs,(ull)x.tuBarrierUs,(ull)x.tuEndUs,(ull)x.tuEndCbUs,(ull)x.tuQueueSubmitUs,
      (ull)x.m2vRecCpuUs,(ull)x.m2vSubCpuUs);
 }
 app("%s","]}\n");
 char path[PATH_MAX];
 const char *fname=gPhase1IsObs5?"phase1.obs5.cpuprof.json":"phase1.ws.cpuprof.json";
 if(snprintf(path,sizeof path,"%s/%s",gPhase1RootDir,fname)<(int)sizeof path)
  writeAtomicFile(path,buf,at,mode);
}
static void phase1WriteCorrSnapLocked(const char *tag, mode_t mode, bool force) {
 if(!tag || !gPhase1RootDir[0] || gPhase1IsObs5) return;
 bool *doneFlag = nullptr;
 if(!strcmp(tag,"drag")) doneFlag=&gPhase1SnappedDrag;
 else if(!strcmp(tag,"cc")) doneFlag=&gPhase1SnappedCc;
 else return;
 if(!force && *doneFlag) return;
 phase1ResolveTurnipLocked();
 if(!gPhase1SnapshotCorr) return;
 uint64_t totalW=0, dropped=0;
 const uint32_t nbytes=gPhase1SnapshotCorr(gPhase1CorrBuf,(uint32_t)sizeof gPhase1CorrBuf,&totalW,&dropped);
 if(nbytes<40) return;
 char snapPath[PATH_MAX];
 if(snprintf(snapPath,sizeof snapPath,"%s/phase1.ws.corr.%s.bin",gPhase1RootDir,tag)>=(int)sizeof snapPath) return;
 writeAtomicFile(snapPath,gPhase1CorrBuf,nbytes,mode);
 *doneFlag=true;
 os_log(OS_LOG_DEFAULT,"NativeAdrenoMetal phase1 corr snapshot %{public}s (%u B, total=%llu, force=%d)",snapPath,nbytes,(unsigned long long)totalW,(int)force);
}

extern "C" void native_bridge_metal_phase1_sample(uint64_t sequence) {
 constexpr size_t slotBytes=4096, slots=128;
 using ull=unsigned long long;
 constexpr size_t pageLength=sizeof("RT3 ff ffffffffffffffff ffffffffffffffff ffffffffffffffff")-1;
 static_assert(pageLength<90 && (16+16+13+12+4+2+5)*(pageLength+1)+80<slotBytes);
 if(!gPhase1 || !gDevice)return;
 Phase1PthreadGuard lock(&gPhase1SampleMutex);
 if(sequence<=gPhase1LastSeq) sequence=gPhase1LastSeq+1;
 gPhase1LastSeq=sequence;

 static int fd=-1;
 static mode_t fileMode=0600;
 if(!gPhase1StartSec) gPhase1StartSec=time(nullptr);
 if(fd<0) {
  const char *outEnv=getenv("SHENG_PHASE1_OUT");
  const bool isObs5=(outEnv && *outEnv);
  fileMode=isObs5?0644:0600;
  std::vector<std::string> roots;
  if(isObs5) {
   mkdir(outEnv,0755);
   roots.emplace_back(outEnv);
  } else {
   const char *dir="/private/var/tmp/NativeAdrenoMetal.trace";
   mkdir(dir,0755);
   roots.emplace_back(dir);
   if(!systemcache::writerDirectory().empty())roots.emplace_back(systemcache::writerDirectory());
  }
  const std::string ringName=isObs5?"/phase1.obs5.ring":"/phase1.ring";
  const std::string corrName=isObs5?"/phase1.obs5.corr.bin":"/phase1.ws.corr.bin";
  for(const std::string &root : roots) {
   if(root.empty())continue;
   const auto path=root+ringName;
   int candidate=open(path.c_str(),O_WRONLY|O_CREAT|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK,fileMode);
   if(candidate<0)continue;
   struct stat st={};
   if(!fstat(candidate,&st) && S_ISREG(st.st_mode) && st.st_nlink==1 && st.st_uid==geteuid() && !ftruncate(candidate,0)) {
    fd=candidate;
    gPhase1IsObs5=isObs5;
    snprintf(gPhase1RootDir,sizeof gPhase1RootDir,"%s",root.c_str());
    snprintf(gPhase1CorrPath,sizeof gPhase1CorrPath,"%s%s",root.c_str(),corrName.c_str());
    os_log(OS_LOG_DEFAULT,"NativeAdrenoMetal phase1 file %{public}s",path.c_str());
    break;
   }
   close(candidate);
  }
 }
 phase1ResolveTurnipLocked();
 uint64_t rt[97]={},tu[37]={},tu2[36]={},pf1[12]={},imFull[64]={};uint32_t written=0,pfWritten=0,imWritten=0;
 const bool haveRt=nmb_device_phase1_report(gDevice,rt,97,&written) && written==97 && rt[0]==3;
 const bool haveTu=gPhase1SnapshotTu1 && gPhase1SnapshotTu1(tu,37)==37 && tu[0]==1;
 const bool haveTu2=gPhase1SnapshotTu2 && gPhase1SnapshotTu2(tu2,36)==36 && tu2[0]==2;
 const bool havePf1=nmb_device_phase1_pf_report(gDevice,pf1,12,&pfWritten) && pfWritten==12 && pf1[0]==1;
 const bool haveIm=nmb_device_phase1_im_report(gDevice,imFull,64,&imWritten) && imWritten==64 && imFull[0]==1;
 uint64_t imRing[15]={};
 if(haveIm) {
  for(unsigned i=0;i<5;++i) {
   imRing[i]=imFull[1+i*3+2];     // subcause_copy_bytes[0..4]
   imRing[5+i]=imFull[1+i*3+1];   // subcause_copies[0..4]
   imRing[10+i]=imFull[58+i];     // submit_hist[0..4]
  }
 }
 uint64_t views[]={rt[96],gSurfaceViewReadOnly.load(std::memory_order_relaxed),
  gSurfaceViewWritable.load(std::memory_order_relaxed),gSurfaceViewUnknown.load(std::memory_order_relaxed),
  gFullScreenBgraStride.load(std::memory_order_relaxed)};
 char slot[slotBytes]={};
 const unsigned mask=unsigned(haveRt)|(unsigned(haveTu)<<1)|(unsigned(haveTu2)<<2)|(unsigned(havePf1)<<3)|(unsigned(haveIm)<<4);
 size_t at=(size_t)snprintf(slot,sizeof slot,"P1B %016llx %016llx %x\n",(ull)sequence,(ull)nowUs(),mask);
 auto pages=[&](const char *name,const uint64_t *data,unsigned count) {
  for(unsigned i=0;i<count;i+=3) {
   at+=(size_t)snprintf(slot+at,sizeof slot-at,"%s %02x %016llx %016llx %016llx\n",name,i,
      (ull)data[i],(ull)(i+1<count?data[i+1]:0),(ull)(i+2<count?data[i+2]:0));
  }
 };
 if(haveRt) {pages("RT3",rt,48);pages("IC3",rt+48,48);}
 if(haveTu)pages("TU1",tu,37);
 if(haveTu2)pages("TU2",tu2,36);
 if(havePf1)pages("PF1",pf1,12);
 if(haveIm)pages("IM1",imRing,15);
 pages("VW1",views,5);
 uint32_t hash=2166136261u;
 for(size_t i=0;i<at;++i)hash=(hash^(unsigned char)slot[i])*16777619u;
 snprintf(slot+at,sizeof slot-at,"P1E %016llx %08x\n",(ull)sequence,hash);
 const off_t offset=(off_t)((sequence-1)%slots*slotBytes);
 if(fd>=0) {
  size_t done=0;
  while(done<slotBytes) {
   const ssize_t n=pwrite(fd,slot+done,slotBytes-done,offset+(off_t)done);
   if(n<0 && errno==EINTR)continue;
   if(n<=0)break;
   done+=(size_t)n;
  }
  if(gPhase1SnapshotCorr && gPhase1CorrPath[0]) {
   uint64_t totalW=0, dropped=0;
   const uint32_t nbytes=gPhase1SnapshotCorr(gPhase1CorrBuf,(uint32_t)sizeof gPhase1CorrBuf,&totalW,&dropped);
   if(nbytes>=40) writeAtomicFile(gPhase1CorrPath,gPhase1CorrBuf,nbytes,fileMode);
  }
  if(haveIm) phase1WriteImJsonLocked(imFull,fileMode);
  { uint64_t pfExec[10]={}; uint32_t pfExecW=0;
    if(nmb_device_phase1_pf_exec_report(gDevice,pfExec,10,&pfExecW) && pfExecW==10 && pfExec[0]==1)
      phase1WritePfJsonLocked(pf1,havePf1,pfExec,fileMode); }
  phase1WriteCpuProfJsonLocked(fileMode);
  if(!gPhase1IsObs5) {
   struct stat mst={};
   if(!gPhase1SnappedDrag && stat("/Users/Shared/unixnu-test/obs5/snap.drag",&mst)==0 && mst.st_mtimespec.tv_sec>=gPhase1StartSec)
    phase1WriteCorrSnapLocked("drag",fileMode,false);
   if(!gPhase1SnappedCc && stat("/Users/Shared/unixnu-test/obs5/snap.cc",&mst)==0 && mst.st_mtimespec.tv_sec>=gPhase1StartSec)
    phase1WriteCorrSnapLocked("cc",fileMode,false);
  }
  if(done==slotBytes)return;
 }
 // Preserve complete rows if the render server has no writable diagnostics directory.
 for(char *line=slot,*end; (end=strchr(line,'\n')); line=end+1) {
  *end=0;
  os_log(OS_LOG_DEFAULT,"NativeAdrenoMetal phase1 %{public}s",line);
 }
}

extern "C" __attribute__((visibility("default"))) void native_bridge_metal_phase1_flush(void) {
 native_bridge_metal_phase1_sample(0);
 journalFlush();
}
extern "C" void native_bridge_metal_phase1_snapshot_corr(const char *tag) {
 if(!gPhase1 || !gDevice || !tag || !*tag) return;
 if(!gPhase1RootDir[0]) native_bridge_metal_phase1_sample(0);
 Phase1PthreadGuard lock(&gPhase1SampleMutex);
 phase1WriteCorrSnapLocked(tag,0600,true);
}
extern "C" __attribute__((visibility("default"))) uint64_t native_bridge_metal_shared_event_handle_calls(void) {
 return gSharedEventHandleCalls.load(std::memory_order_relaxed);
}
// The telemetry table the plugin streams to the kernel's log: newline-separated rows of at most 90 characters. The kernel keeps the
// first 48 rows, so the rows come in the order of what a boot is read for: where the GPU memory is, what was compiled and what it
// cost, which threads used the CPU, the last problems, then the frame work and the last command buffers.
extern "C" size_t native_bridge_metal_telemetry(char *out,size_t size) {
 size_t at=0;out[0]=0;
 auto row=[&](const char *format,auto... args){
  char text[200];int n=snprintf(text,sizeof text,format,args...);if(n<=0)return;if(n>90)n=90;
  if(at+(size_t)n+2>=size)return;memcpy(out+at,text,(size_t)n);at+=(size_t)n;out[at++]='\n';out[at]=0;};
 auto ms=[](uint64_t us){return (unsigned long long)(us/1000);};
 using ull=unsigned long long;
 // Turnip's own counters, once the runtime has loaded it.
 static void *turnip;
 static void (*cacheStats)(uint64_t *),(*modeStats)(uint64_t *),(*sideStats)(uint64_t *);
 if(!turnip && !gLoaderPath.empty() && (turnip=dlopen(gLoaderPath.c_str(),RTLD_NOW|RTLD_NOLOAD))) {
  cacheStats=(void (*)(uint64_t *))dlsym(turnip,"tu_darwin_bo_cache_stats");
  modeStats=(void (*)(uint64_t *))dlsym(turnip,"tu_render_mode_stats");
  sideStats=(void (*)(uint64_t *))dlsym(turnip,"tu_gmem_side_stats");
 }
 // ---- where this process's GPU memory is ----
 if(diagOn() && gDevice) {
  NmbRuntimeMemory m={};
  if(nmb_device_runtime_memory(gDevice,&m) && m.version==2) {
   row("MEM2 ns=%llu shared=%llu private=%llu",(ull)m.sample_ns,(ull)m.shared_allocation_bytes,(ull)m.private_allocation_bytes);
   row("MEM2 placed=%llu/%llu idle=%llu/%llu",(ull)m.shared_placed_bytes,(ull)m.private_placed_bytes,(ull)m.shared_idle_bytes,(ull)m.private_idle_bytes);
   row("MEM2 reserve=%llu/%llu idle_ns=%llu/%llu",(ull)m.shared_reserve_bytes,(ull)m.private_reserve_bytes,(ull)m.shared_idle_age_ns,(ull)m.private_idle_age_ns);
   row("MEM2 imports=%llu bytes=%llu exports=%llu surface=%llu",(ull)m.imports,(ull)m.import_bytes,(ull)m.export_bytes,(ull)m.surface_import_bytes);
   row("MEM2 cb=%llu waiting=%llu freed=%llu",(ull)m.command_buffers,(ull)m.releases_waiting,(ull)m.allocations_freed);
   row("MEM2 tex_block=%llu held=%llu buffer=%llu/%llu",(ull)m.texture_block_bytes,(ull)m.texture_block_held_bytes,(ull)m.shared_buffer_bytes,(ull)m.private_buffer_bytes);
  }
 }
 if(gDevice && diagOn()) {
  uint64_t m[32]={};
  if(nmb_device_runtime_metrics(gDevice,m)) {
   row("RT2 submit %llu infos %llu ns %llu max %llu qlock %llu",(ull)m[1],(ull)m[2],(ull)m[3],(ull)m[4],(ull)m[5]);
   row("RT2 passes %llu barriers %llu copy %llu zero %llu pipelines %llu ns %llu",(ull)m[6],(ull)m[7],(ull)m[8],(ull)m[9],(ull)m[10],(ull)m[11]);
   row("RT2 translate %llu load %llu written %llu dropped %llu import-copy %llu/%llu",(ull)m[12],(ull)m[13],(ull)m[14],(ull)m[15],(ull)m[16],(ull)m[17]);
   row("RT2 freed %llu allocate %llu ns %llu held-release %llu/%llu",(ull)m[18],(ull)m[19],(ull)m[20],(ull)m[30],(ull)m[31]);
   row("RT2 alloc-bytes texture %llu block %llu ring %llu stage %llu/%llu",(ull)m[21],(ull)m[22],(ull)m[23],(ull)m[24],(ull)m[25]);
   row("RT2 alloc-bytes take %llu/%llu first-use %llu ns %llu",(ull)m[26],(ull)m[27],(ull)m[28],(ull)m[29]);
  }
 }
 if(gDevice) {
  // MiB: the runtime's pooled blocks (placed in them), empty kept blocks and spares, dedicated blocks, host imports, allocated so
  // far; live pooled and dedicated block counts; GPU pool blocks made and released; then Turnip's cache of freed BOs now and at
  // most (tu_darwin_bo_cache_stats). The kernel's [gpu objects] and [bo owners] rows have the process's own BOs: what is neither
  // the runtime's nor the cache's is Turnip's own (command streams, shaders, the attachments it backs itself: the ML row).
  uint64_t mc[10]={},bc[8]={};
  if(cacheStats)cacheStats(bc);
  if(nmb_device_memory_counts(gDevice,mc)) {
   row("MEM pool %llu(%llu) empty %llu ded %llu imp %llu alloc %llu | blk %llu/%llu gp %llu-%llu | tuc %llu/%llu n%llu/%llu",
    (ull)(mc[0]>>20),(ull)(mc[1]>>20),(ull)(mc[2]>>20),(ull)(mc[3]>>20),(ull)(mc[4]>>20),(ull)(mc[5]>>20),(ull)mc[6],(ull)mc[7],
    (ull)mc[8],(ull)mc[9],(ull)(bc[5]>>20),(ull)(bc[6]>>20),(ull)bc[2],(ull)bc[3]);
  }
  // Turnip's BO cache: lookups, hits (an allocation served without a kernel call), inserts, evictions, whole flushes (memory pressure).
  if(cacheStats)row("TUC look %llu hit %llu put %llu evict %llu flush %llu",(ull)bc[0],(ull)bc[1],(ull)bc[2],(ull)bc[3],(ull)bc[4]);
  // The same blocks by size (nmb_device_memory_kinds): how many of at most 16, 32, 40, 48, 56 and 64 MiB and of more, for the
  // pooled blocks in use and those kept empty (MK), the spare image blocks and the dedicated blocks of an image, with their MiB
  // (MKb), and the dedicated blocks of a buffer with theirs and buffers' own imported pages (MKc). A full-screen 3048x2032
  // RGBA16Float image is 47.3 MiB, a pooled block grows from 4 to 64 MiB.
  uint64_t mk[48]={};
  if(nmb_device_memory_kinds(gDevice,mk)) {
   auto classes=[&](char *text,size_t bytes,const uint64_t *c){
    snprintf(text,bytes,"%llu/%llu/%llu/%llu/%llu/%llu/%llu",(ull)c[0],(ull)c[1],(ull)c[2],(ull)c[3],(ull)c[4],(ull)c[5],(ull)c[6]);};
   char a[40],b[40];
   classes(a,sizeof a,mk);classes(b,sizeof b,mk+7);
   row("MK 16/32/40/48/56/64/+ pool %s empty %s",a,b);
   classes(a,sizeof a,mk+14);classes(b,sizeof b,mk+21);
   row("MKb spare %s %lluM | dedi %s %lluM",a,(ull)(mk[35]>>20),b,(ull)(mk[36]>>20));
   classes(a,sizeof a,mk+28);
   row("MKc dedb %s %lluM | own pages %llu %lluM",a,(ull)(mk[37]>>20),(ull)mk[46],(ull)(mk[47]>>20));
   // Lazily allocated memory (Metal's memoryless attachments): the blocks with a placement, their MiB, how many of them the driver
   // backed and the MiB it backed (a pass that rendered the attachment outside tile memory); then the same of the blocks kept
   // empty or spare. Backed MiB here are buffer objects Turnip made itself, inside the runtime's pool, empty and dedicated figures.
   row("ML lazy used %llu %lluM backed %llu %lluM | kept %llu %lluM backed %llu %lluM",(ull)mk[38],(ull)(mk[39]>>20),(ull)mk[40],
    (ull)(mk[41]>>20),(ull)mk[42],(ull)(mk[43]>>20),(ull)mk[44],(ull)(mk[45]>>20));
  }
  // What the process declared discardable (notePurgeable): requests on buffers/textures/heaps, MiB volatile and empty now, MiB ever
  // declared and taken back, the largest object.
  row("PG req %llu/%llu/%llu | vol %lluM empty %lluM | to %lluM back %lluM big %lluM",(ull)gPurgeable[0].load(),
   (ull)gPurgeable[1].load(),(ull)gPurgeable[2].load(),(ull)(gPurgeable[3].load()>>20),(ull)(gPurgeable[4].load()>>20),
   (ull)(gPurgeable[5].load()>>20),(ull)(gPurgeable[6].load()>>20),(ull)(gPurgeable[7].load()>>20));
  // What was done with it (nmb_device_purge_counts): MiB discarded and not placed again now; MiB discarded at memory pressure and
  // by age so far; MiB placed again by a NonVolatile request and by another use; answers of Empty for discarded contents. PGc: of
  // the MiB that became Volatile or Empty, those never discardable because a CPU pointer or GPU address was handed out; what the
  // last pass left, in MiB, because it was in use, had a view or a placed resource, or was not idle long enough; placements again
  // that failed. All zero with the boot argument gpu-purge=0.
  {
   uint64_t pg[16]={};
   (void)nmb_device_purge_counts(gDevice,pg);
   row("PGb out %lluM | pres %lluM age %lluM | again %lluM use %lluM | empty %llu",(ull)(pg[9]>>20),(ull)(pg[1]>>20),(ull)(pg[3]>>20),
    (ull)(pg[5]>>20),(ull)(pg[7]>>20),(ull)pg[8]);
   row("PGc decl %lluM pin %lluM | left use %lluM tie %lluM young %lluM | fail %llu",(ull)(pg[10]>>20),(ull)(pg[11]>>20),
    (ull)(pg[12]>>20),(ull)(pg[13]>>20),(ull)(pg[14]>>20),(ull)pg[15]);
  }
  // Commands that named a discarded resource whose caller had not set it NonVolatile (noteLateUse): how many in all, then the first
  // two distinct callers, each with its count and its return addresses as image+offset. No row while there was none.
  if(gLateUseCount.load()) {
   LateUse sites[2];unsigned n;
   {std::lock_guard<std::mutex> lock(gLateUseLock);n=std::min(gLateUseSites,2u);memcpy(sites,gLateUses,sizeof(LateUse)*n);}
   for(unsigned i=0;i<n;i++) {
    char text[10][32]={};
    for(int f=0;f<sites[i].depth;f++)lateUseFrame(sites[i].frames[f],text[f],sizeof text[f]);
    row("PU%u all %llu n%llu %s %s %s",i,(ull)gLateUseCount.load(),(ull)sites[i].count,text[0],text[1],text[2]);
    row("PU%ub %s %s %s %s",i,text[3],text[4],text[5],text[6]);
   }
  }
  // The system's memory pressure events this process got (warnings, critical ones) and the blocks the runtime gave back at them;
  // then the surface imports held between frames and their MiB, which go back at such an event, and how often Turnip emptied its BO
  // cache (at its own pressure events and when an allocation failed).
  {
   uint64_t held=0,heldBytes=0;
   {std::lock_guard<std::mutex> lock(gSurfaceImportLock);
    for(const auto &entry:gHeldImports){++held;heldBytes+=nmb_buffer_length(entry.second.buffer.handle);}}
   row("PE warn %llu crit %llu freed %llu | imports held %llu %lluM | tuc flush %llu",(ull)gPressureEvents[0].load(),
    (ull)gPressureEvents[1].load(),(ull)gPressureEvents[2].load(),(ull)held,(ull)(heldBytes>>20),(ull)bc[4]);
  }
  // Two-plane YCbCr surface textures (video frames; bridge patch 0035): made over their planes alone and made with a converted
  // image, images made later at a slot binding that could not read the planes in place, textures another call made whole, the
  // converted images alive and their MiB; then why a texture kept its image: the device, the layout, a swizzle, the planes'
  // offset, their element count, planes past the surface, no texel buffer view. Only once such a texture was made.
  {
   uint64_t yc[14]={};
   if(nmb_ycbcr_surface_counts(gDevice,yc) && (yc[0] || yc[1]))
    row("YC planes %llu conv %llu later %llu whole %llu | img %llu %lluM | kept %llu/%llu/%llu/%llu/%llu/%llu/%llu",(ull)yc[0],(ull)yc[1],
     (ull)yc[2],(ull)yc[3],(ull)yc[4],(ull)(yc[5]>>20),(ull)yc[7],(ull)yc[8],(ull)yc[9],(ull)yc[10],(ull)yc[11],(ull)yc[12],(ull)yc[13]);
  }
  // How Turnip rendered the passes (tu_render_mode_stats): GMEM passes and their Mpx, SYSMEM passes the autotuner chose and theirs,
  // SYSMEM passes for another reason and theirs, then GMEM passes with an attachment loaded or stored over its texels alone.
  {
   uint64_t rm[8]={};
   if(modeStats) {
    modeStats(rm);
    row("RM gmem %llu %lluM | sys auto %llu %lluM other %llu %lluM | exact %llu",(ull)rm[0],(ull)(rm[1]/1000),(ull)rm[2],
     (ull)(rm[3]/1000),(ull)rm[4],(ull)(rm[5]/1000),(ull)rm[6]);
   }
  }
  // Where passes cost more than one pass in tile memory: passes begun as instances, split inline; instance splits for a barrier, tile
  // memory, a memoryless write, a pending pipeline; stand-ins made and MiB; stand-in copies, of them at draws.
  uint64_t pc[10]={};
  if(nmb_device_pass_counts(gDevice,pc))
   row("PS ins %llu inl %llu | bar %llu tile %llu ml %llu pend %llu | sti %llu %lluM cp %llu/%llu",(ull)pc[0],(ull)pc[1],(ull)pc[2],
    (ull)pc[3],(ull)pc[4],(ull)pc[5],(ull)pc[6],(ull)(pc[7]>>20),(ull)pc[8],(ull)pc[9]);
  // Who allocated the device memory (4 MiB or more at once, so far, freed since or not): the three call stacks with the most bytes,
  // as MiB, allocations and return addresses relative to their image (+offset in the plugin, whose link map NativeAdrenoMetal.map
  // names them; *offset in another).
  {
   uint64_t sites[3*12]={};
   const size_t n=nmb_allocation_sites(sites,3);
   for(size_t i=0;i<n;++i) {
    const uint64_t *site=sites+i*12;
    char frames[10][12]={};
    for(unsigned f=0;f<10 && site[2+f];++f) {
     Dl_info info={};
     const bool found=dladdr((const void *)site[2+f],&info) && info.dli_fbase;
     static Dl_info self={};static bool selfFound=dladdr((const void *)&nmb_allocation_sites,&self);
     const bool mine=found && selfFound && info.dli_fbase==self.dli_fbase;
     snprintf(frames[f],sizeof frames[f],"%c%llx",mine?'+':'*',(ull)(found?site[2+f]-(uint64_t)info.dli_fbase:site[2+f]));
    }
    row("MA%zu %lluM n%llu %s %s %s %s %s",i,(ull)(site[0]>>20),(ull)site[1],frames[0],frames[1],frames[2],frames[3],frames[4]);
    row("MA%zub %s %s %s %s %s",i,frames[5],frames[6],frames[7],frames[8],frames[9]);
   }
  }
 }
 // ---- what was compiled, and what it cost ----
 row("T pipeline n=%llu total=%llums max=%llums",(ull)gTimePipeline.count.load(),ms(gTimePipeline.total.load()),ms(gTimePipeline.slowest.load()));
 row("T library n=%llu total=%llums max=%llums",(ull)gTimeLibrary.count.load(),ms(gTimeLibrary.total.load()),ms(gTimeLibrary.slowest.load()));
 row("T compile n=%llu total=%llums max=%llums cached=%llu",(ull)gTimeCompile.count.load(),ms(gTimeCompile.total.load()),
  ms(gTimeCompile.slowest.load()),(ull)gCompileCached.load());
 row("T function n=%llu total=%llums max=%llums",(ull)gTimeFunction.count.load(),ms(gTimeFunction.total.load()),ms(gTimeFunction.slowest.load()));
 if(gDevice) {
  // The driver pipelines the runtime made (nmb_device_pipeline_counts): VkPipelines in all, those made at a state's creation and how
  // many of those a draw or dispatch took, those made at a draw or dispatch (a host step: the ones a frame waits for); the driver's
  // time in its graphics and compute pipeline makings; functions translated and shader modules made. Shader priming's makings are
  // in these too (the PR row has its count).
  uint64_t vp[8]={};
  if(nmb_device_pipeline_counts(gDevice,vp))
   row("VP made %llu create %llu/%llu step %llu | drv gfx %llums cmp %llums | fn %llu mod %llu",(ull)vp[0],(ull)vp[1],(ull)vp[2],
    (ull)vp[3],(ull)(vp[4]/1000000),(ull)(vp[5]/1000000),(ull)vp[6],(ull)vp[7]);
  // The runtime's creation log's VkPipeline makings, where a host tool turned it on (METAL2VULKAN_LOG_PIPELINES; the plugin leaves it
  // off), and its shader cache: hits, misses and writes, then the device's messages by severity.
  uint64_t work[10]={};
  if(nmb_device_work_stats(gDevice,work)) {
   if(work[0])
    row("V vkpipe n=%llu total=%llums max=%llums waited=%llums failed=%llu",(ull)work[0],ms(work[1]),ms(work[2]),ms(work[3]),(ull)work[4]);
   row("V cache hit%llu miss%llu wr%llu | msg i%llu w%llu",(ull)work[7],(ull)work[8],(ull)work[9],(ull)work[5],(ull)work[6]);
  }
  // The shader cache's full counts (nmb_device_shader_cache_detail): functions found/translated, driver data found/unchanged, render pipelines found/compiled, entries
  // rejected, unreadable, handed to the directory (queued, written on the asking thread), bytes written, failed writes, evictions, the driver's own
  // pipeline cache: loads, saves, hits, misses.
  uint64_t sc[24]={};
  if(nmb_device_shader_cache_detail(gDevice,sc)) {
   row("SC fn %llu/%llu data %llu/%llu rp %llu/%llu rej %llu rd-fail %llu",(ull)sc[2],(ull)sc[3],(ull)sc[4],(ull)sc[5],(ull)sc[6],(ull)sc[7],
    (ull)sc[8],(ull)sc[9]);
   row("SCb wr %llu q %llu thr %llu %lluK wfail %llu evict %llu qhit %llu | drv load %llu save %llu hit %llu miss %llu",(ull)sc[10],(ull)sc[11],
    (ull)sc[12],(ull)(sc[13]>>10),(ull)sc[15],(ull)sc[16],(ull)sc[14],(ull)sc[17],(ull)sc[20],(ull)sc[18],(ull)sc[19]);
   row("SCc drv truncated %llu mismatched %llu",(ull)sc[21],(ull)sc[22]);
  }
 }
#if !TARGET_OS_OSX
 row("PR compiling=%u libs=%u/%u made=%u rate=%u resumed=%u",native_prime_compiling,native_prime_libraries_done,native_prime_libraries_total,native_prime_made,native_prime_rate,native_prime_functions_resumed);
 row("PRc state=%u failed=%u refused=%u bad=%u missing=%u",native_prime_pass_complete,native_prime_libraries_failed,
  native_prime_functions_refused,native_prime_functions_skipped,native_prime_inventory_failed);
#endif
 // Priming's reach and the system shader cache. PRb: the pass's scope (1 the bundles loaded here, 2 the whole system), the libraries
 // it compiled itself, those it leaves out (other GPUs' driver bundles, or not loaded here), the system cache's state here (0 not
 // named, 1 read, 2 filled by this process, 3 refused) and what this process published: the entries and KiB its cache directory
 // took while it is the system layer. SY, in a process that reads the layer: the entries it answered, their KiB, the contents
 // refused, the levels refused for owner or mode, and the compiler replies it answered.
 {
  uint64_t sc[24]={},sy[4]={};
  if(gDevice)(void)nmb_device_shader_cache_detail(gDevice,sc);
  (void)nmb_system_cache_counts(sy);
#if !TARGET_OS_OSX
  row("PRb scope=%u primed=%u left=%u | system %d pub %llu/%lluK",native_prime_scope,native_prime_libraries_primed,
   native_prime_libraries_skipped,gSystemCacheState,(ull)(gSystemCacheState==2?sc[11]+sc[12]:0),(ull)(gSystemCacheState==2?sc[13]>>10:0));
#else
  row("SY system %d pub %llu/%lluK",gSystemCacheState,(ull)(gSystemCacheState==2?sc[11]+sc[12]:0),(ull)(gSystemCacheState==2?sc[13]>>10:0));
#endif
  if(gSystemCacheState==1 || gSystemCacheState==3)
   row("SY read %llu/%lluK rej %llu refused %llu replies %llu",(ull)sy[0],(ull)(sy[3]>>10),(ull)sy[1],(ull)sy[2],(ull)gCompileSystem.load());
 }
 if(gDevice) {
  uint64_t fast[15]={};
  if(nmb_device_fast_path_counts(gDevice,fast)) {
   row("FP group %llu/%llu pools %llu/%llu linear %llu/%llu evict %llu",(ull)fast[0],(ull)fast[1],(ull)fast[2],(ull)fast[3],
    (ull)fast[4],(ull)fast[5],(ull)fast[6]);
   if(fast[9]==UINT64_MAX)row("CM calls %llu total %lluus",(ull)fast[7],(ull)fast[8]);
   else row("CM calls %llu us %llu/%llu/%llu/%llu/%llu/%llu/%llu",(ull)fast[7],(ull)fast[8],(ull)fast[9],(ull)fast[10],(ull)fast[11],
    (ull)fast[12],(ull)fast[13],(ull)fast[14]);
  }
  // The warm pass (records warmed, failed, unread, KiB of driver data) and where work ran: scheduler passes and batches at commit, render
  // log waits, encoder ends on the lowering thread.
  uint64_t flow[8]={};
  if(nmb_device_flow_counts(gDevice,flow))
   row("FL w %llu/%llu/%llu %lluK cm %llu/%llu lw %llu le %llu",(ull)flow[0],(ull)flow[1],(ull)flow[2],(ull)(flow[3]>>10),(ull)flow[4],
    (ull)flow[5],(ull)flow[6],(ull)flow[7]);
 }
 // ---- which threads used the CPU since the last table ----
 {
  ThreadCpu top[6]={};uint64_t total=0,window=0;
  const unsigned n=threadCpuTop(top,6,&total,&window);
  if(n) {
   char text[2][80]={};
   for(unsigned i=0;i<n;i++) {
    char *line=text[i/3];const size_t used=strlen(line);
    snprintf(line+used,sizeof text[0]-used," %s:%llu",top[i].name,ms(top[i].us));
   }
   row("TH cpu %llums in %llums |%s",ms(total),ms(window),text[0]);
   if(text[1][0])row("THb%s",text[1]);
  }
 }
 // ---- the last problems ----
 {
  std::lock_guard<std::mutex> lock(gProblemLock);
  row("P0 %.86s",gLastProblems[0]);if(strlen(gLastProblems[0])>86)row("P0b %.86s",gLastProblems[0]+86);
  row("P1 %.86s",gLastProblems[1]);if(strlen(gLastProblems[1])>86)row("P1b %.86s",gLastProblems[1]+86);
  char formats[160];native_bridge_metal_formats_locked(formats,sizeof formats);row("F %.86s",formats);
 }
 if(gDevice) {
  char warning[200];size_t n=nmb_last_warning(warning,sizeof warning);
  if(n){row("W %.86s",warning);if(n>86)row("Wb %.86s",warning+86);}
 }
 // ---- the frame work ----
 {std::lock_guard<std::mutex> lock(gBenchLock);for(unsigned r=0;r<4;r++)if(gBench[r][0])row("%.90s",gBench[r]);}
 row("S c%llu/%llu d%llu p%llu x%llu R%llu D%llu F%llu M%lluk C%llu B%llu",(ull)gCommits.load(),(ull)gCommitFailures.load(),
  (ull)gCompleted.load(),(ull)gPipelines.load(),(ull)gProblems.load(),(ull)gPasses.load(),
  (ull)gDraws.load(),(ull)gFullScreenPasses.load(),(ull)(gBiggestPass.load()>>10),
  (ull)gDispatches.load(),(ull)gBlits.load());
 // The screen-size passes that ended: how many, those whose draws' scissors reach 90 % of the target, those that drew nothing; then the
 // targets' megapixels and the megapixels inside the draws' scissors (a bound from above on what the passes drew on).
 row("SA big %llu whole %llu empty %llu | target %lluM scissors %lluM | tile pipelines %llu dispatches %llu",(ull)gBigPassesEnded.load(),
  (ull)gBigPassesWhole.load(),(ull)gBigPassesEmpty.load(),(ull)(gBigPassTargetPixels.load()/1000000),(ull)(gBigPassScissorPixels.load()/1000000),
  (ull)gTilePipelines.load(),(ull)gTileDispatches.load());
 row("G commit-to-complete n=%llu total=%llums max=%llums mean=%lluus",(ull)gTimeEncodeToCommit.count.load(),ms(gTimeEncodeToCommit.total.load()),
  ms(gTimeEncodeToCommit.slowest.load()),(ull)(gTimeEncodeToCommit.count.load()?gTimeEncodeToCommit.total.load()/gTimeEncodeToCommit.count.load():0));
 for(int k=0;k<3;k++) {
  const std::atomic<uint64_t> *bins=k==0?gHistFrameGpu:k==1?gHistOtherGpu:gHistFrameEncode;
  row("H %s <1=%llu <2=%llu <4=%llu <8=%llu <16=%llu <32=%llu <64=%llu <128=%llu <256=%llu more=%llu",k==0?"frame-gpu":k==1?"other-gpu":"frame-enc",
   (ull)bins[0].load(),(ull)bins[1].load(),(ull)bins[2].load(),(ull)bins[3].load(),
   (ull)bins[4].load(),(ull)bins[5].load(),(ull)bins[6].load(),(ull)bins[7].load(),
   (ull)bins[8].load(),(ull)bins[9].load());
 }
 row("J scheduled wait n=%llu total=%llums max=%llums",(ull)gTimeWaitScheduled.count.load(),ms(gTimeWaitScheduled.total.load()),ms(gTimeWaitScheduled.slowest.load()));
 row("J completed wait n=%llu total=%llums max=%llums t=%llu",(ull)gTimeWaitCompleted.count.load(),ms(gTimeWaitCompleted.total.load()),ms(gTimeWaitCompleted.slowest.load()),(ull)gWaitTimeouts.load());
 row("J resource wait n=%llu total=%llums max=%llums",(ull)gTimeResourceWait.count.load(),ms(gTimeResourceWait.total.load()),ms(gTimeResourceWait.slowest.load()));
 row("J resource checks=%llu skipped=%llu",(ull)gResourceChecks.load(),(ull)gResourceSkipped.load());
 row("J surface cache n=%llu bytes=%llu dup=%llu us=%llu max=%llu",(ull)gTimeSurfaceFlush.count.load(),
  (ull)gSurfaceFlushBytes.load(),(ull)gSurfaceFlushDuplicates.load(),
  (ull)gTimeSurfaceFlush.total.load(),(ull)gTimeSurfaceFlush.slowest.load());
 row("N no-copy %llu dealloc %llu/%llu surface %llu/%llu",(ull)gNoCopyAll.load(),(ull)gNoCopyReleased.load(),
  (ull)gNoCopyMade.load(),
  (ull)gSurfaceImportsReleased.load(),(ull)gSurfaceImportsMade.load());
 {uint64_t remaps[2]={};if(nmb_no_copy_remaps(remaps))row("N no-copy ranges checked %llu remapped %llu",(ull)remaps[0],(ull)remaps[1]);}
 if(gDevice) {
  // Where textures over buffers and surfaces cost copies: host-page textures in place (of them at Metal's pitch), shadowed for their
  // pitch and for no driver image; shadowed textures, their copies in, texels copied back; host-page render targets shadowed.
  uint64_t tc[8]={};
  if(nmb_device_texture_counts(gDevice,tc))
   row("L inp %llu/%llu rf %llu/%llu sh %llu cp %llu bk %llu rt %llu",(ull)tc[0],(ull)tc[1],(ull)tc[2],
    (ull)tc[3],(ull)tc[4],(ull)tc[5],(ull)tc[6],(ull)tc[7]);
  // Textures over host pages at rows or offsets this GPU's linear images cannot take: how many, MiB, the largest and who made it.
  {
   std::lock_guard<std::mutex> lock(gUnalignedLock);
   if(gUnalignedCount)
    row("TB n%llu %lluM big %ux%u row%u %.20s+%llx",(ull)gUnalignedCount,(ull)(gUnalignedBytes>>20),
     gUnalignedSize[0],gUnalignedSize[1],gUnalignedSize[2],gUnalignedImage,(ull)gUnalignedCaller);
  }
  // The tile-memory side of GMEM loads and stores (tu_gmem_side_stats), per site: 3D store source, 3D load source, 2D store source, input attachment; each
  // transfers / of them with a swap other than WZYX / with MUTABLEEN / of a linear image. The second number must stay 0 for linear images.
  {
   uint64_t gm[16]={};
   if(sideStats) {
    sideStats(gm);
    row("GM s3d %llu/%llu/%llu/%llu l3d %llu/%llu/%llu/%llu",(ull)gm[0],(ull)gm[1],(ull)gm[2],(ull)gm[3],
     (ull)gm[4],(ull)gm[5],(ull)gm[6],(ull)gm[7]);
    row("GMb s2d %llu/%llu/%llu/%llu in %llu/%llu/%llu/%llu",(ull)gm[8],(ull)gm[9],(ull)gm[10],(ull)gm[11],
     (ull)gm[12],(ull)gm[13],(ull)gm[14],(ull)gm[15]);
   }
  }
 }
 {
  // The five most used (pass target, pipeline) format pairs: p target format, s pipeline format, l load action, S an IOSurface, B a screen-size target.
  struct {uint64_t key,n;} top[5]={};
  {std::lock_guard<std::mutex> lock(gPassFormatLock);
   for(unsigned i=0;i<gPassFormatCount;i++)for(unsigned t=0;t<5;t++)if(gPassFormatRows[i].n>top[t].n){for(unsigned u=4;u>t;u--)top[u]=top[u-1];top[t]={gPassFormatRows[i].key,gPassFormatRows[i].n};break;}}
  for(unsigned t=0;t<5 && top[t].n;t++)
   row("DF p%u s%u l%u %s%s n%llu",(unsigned)(top[t].key&0xffff),(unsigned)(top[t].key>>32),(unsigned)(top[t].key>>16&3),top[t].key>>18&1?"S":"-",
    top[t].key>>19&1?"B":"-",(ull)top[t].n);
 }
 {
  std::lock_guard<std::mutex> lock(gProblemLock);
  const SurfaceRefusal &r=gSurfaceLastRefusal;
  if(r.step)row("SR %u %08x %c%c%c%c pl%u/%u o%llx rb%llu a%llx %llux%llu pf%u",r.step,r.format,(char)(r.format>>24),(char)(r.format>>16),(char)(r.format>>8),
   (char)r.format,r.plane,r.planes,(ull)r.offset,(ull)r.row,(ull)r.allocation,(ull)r.width,
   (ull)r.height,r.pixelFormat);
  if(r.step)row("SR layout surface=%llux%llu rotation=%llu framebuffer=%u",(ull)r.surfaceWidth,
   (ull)r.surfaceHeight,(ull)r.rotation,r.framebufferOnly);
  row("ROT imports 0=%llu 1=%llu 2=%llu 3=%llu 4=%llu",(ull)gSurfaceRotations[0].load(),
   (ull)gSurfaceRotations[1].load(),(ull)gSurfaceRotations[2].load(),
   (ull)gSurfaceRotations[3].load(),(ull)gSurfaceRotations[4].load());
 }
 {
  std::lock_guard<std::mutex> lock(gCommitLock);
  const uint32_t newest=(uint32_t)gCommits.load();
  row("%s","Q timing v2: per-buffer API counts; ctc=commit-to-callback; age includes caller idle");
  for(unsigned i=0;i<8;i++) {
   const WaitCaller &w=gWaitCallers[i];
   if(!w.n.load())continue;
   row("WC%u lr=%llx n%u us%llu t=%.23s s=%.27s",i,(ull)w.lr.load(),w.n.load(),(ull)w.us.load(),w.thread,w.symbol);
  }
  for(unsigned i=0;i<4;i++) {
   const FrameAttribution::Bin &b=gAttribution.bins[i];
   if(!b.n)continue;
   row("FA%u n%u I%llu pg%llu enc%llu res%lld kpx%llu hv%u",i,b.n,(ull)(b.sumI/b.n),(ull)(b.sumPg/b.n),
    (ull)(b.sumEnc/b.n),(long long)(b.sumRes/(int64_t)b.n),(ull)(b.sumKpx/b.n),b.heavy);
  }
  for(uint32_t k=0;k<20 && k<newest;k++) {
   const CommitRecord &r=gCommitRing[(newest-k)%32];
   if(r.index!=newest-k)continue;
   row("K%u t=%llu.%03llus rp%u dr%u kpx%llu cs%u bl%u ctc=%lluus",r.index,(ull)(r.committedUs/1000000),(ull)((r.committedUs/1000)%1000),
    r.work.passes,r.work.draws,(ull)(r.work.pixels>>10),r.work.dispatches,r.work.blits,(ull)r.callbackUs);
   if(k<4)row("E%u age=%lluus scheduled=%lldus",r.index,(ull)r.ageUs,(long long)r.scheduledUs);
  }
 }
 return at;
}

extern "C" uint64_t native_bridge_metal_first_problem(char *out,size_t size) {
 std::lock_guard<std::mutex> lock(gProblemLock);
 if(size)strlcpy(out,gFirstProblem,size);
 return gProblems.load();
}
extern "C" size_t native_bridge_metal_formats(char *out,size_t size) {
 std::lock_guard<std::mutex> lock(gProblemLock);
 return native_bridge_metal_formats_locked(out,size);
}
