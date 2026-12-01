// SPDX-License-Identifier: MIT
#include "../RenderWorkerScheduling.h"
#include <cassert>
#include <set>
struct Host {
 using Thread=int;struct Policy{int priority=0;};
 static inline int self=1,releases=0,applies=0,fail=0;static inline bool ready=false;
 static inline std::set<int> dead;static inline int priorities[32]{};
 static int current(){return self;}
 static bool alive(int t){return !dead.count(t);}
 static void release(int){++releases;}
 static bool capture(int ref,Policy &p){if(!ready)return false;p.priority=ref;return true;}
 static bool apply(int t,const Policy &p){++applies;if(fail==t)return false;priorities[t]=p.priority;return true;}
};
int main(){
 render_scheduling::Workers<Host> workers;
 for(int t=1;t<=4;++t){Host::self=t;workers.add();}
 workers.adopt(54);assert(Host::applies==0);
 Host::ready=true;Host::fail=3;workers.adopt(54);
 assert(Host::priorities[1]==54 && Host::priorities[3]==0);
 Host::fail=0;workers.adopt(54);assert(Host::priorities[3]==54);
 int applied=Host::applies;workers.adopt(54);assert(Host::applies==applied);
 Host::dead.insert(2);Host::self=5;workers.add();assert(Host::priorities[5]==54 && Host::releases==1);
 Host::self=5;workers.add();assert(Host::releases==2);
 Host::self=6;workers.add();assert(Host::releases==3 && Host::priorities[6]==0);
 render_scheduling::Workers<Host> late;late.adopt(54);Host::self=7;late.add();assert(Host::priorities[7]==54);
}
