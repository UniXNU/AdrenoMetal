// SPDX-License-Identifier: MIT
#pragma once
#include <array>
#include <atomic>
#include <mutex>

// Own the four device workers' thread rights until process exit. A failed device
// open can leave dead rights, which the next registration replaces.
namespace render_scheduling {
template<class Host> class Workers {
 using Thread=typename Host::Thread;
 struct Slot {Thread thread{};bool applied=false;};
 std::mutex lock;
 std::array<Slot,4> slots{};
 typename Host::Policy policy{};
 bool captured=false;
 std::atomic<bool> settled{false};
 void apply() {
  bool done=true;
  for(auto &slot:slots)if(slot.thread && !slot.applied) {
   if(!Host::alive(slot.thread)){Host::release(slot.thread);slot={};continue;}
   slot.applied=Host::apply(slot.thread,policy);done=done&&slot.applied;
  }
  settled.store(done,std::memory_order_release);
 }
public:
 void add() {
  const Thread self=Host::current();
  std::lock_guard<std::mutex> guard(lock);
  for(auto &slot:slots) {
   if(slot.thread && !Host::alive(slot.thread)){Host::release(slot.thread);slot={};}
   if(slot.thread==self){Host::release(self);return;}
  }
  for(auto &slot:slots)if(!slot.thread) {
   slot={self,false};settled.store(false,std::memory_order_release);
   if(captured)apply();
   return;
  }
  Host::release(self);
 }
 template<class Reference> void adopt(Reference reference) {
  if(settled.load(std::memory_order_acquire))return;
  std::lock_guard<std::mutex> guard(lock);
  if(!captured){if(!Host::capture(reference,policy))return;captured=true;}
  apply();
 }
};
}
