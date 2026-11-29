#pragma once
#include <cstdint>
#ifdef __SWITCH__
#include <switch/arm/counter.h>
struct SwitchPerfCounters {
    uint64_t run = 0, interp = 0, gui = 0, vtx = 0, tri = 0, tex = 0, mtx = 0, draw = 0;
};
inline SwitchPerfCounters gSwitchPerf;
inline uint64_t SwitchPerfTick() {
    return armGetSystemTick();
}
struct SwitchPerfScope;
inline SwitchPerfScope* gSwitchPerfCur = nullptr;
// exclusive timing: a nested scope pauses its parent's clock
struct SwitchPerfScope {
    uint64_t& acc;
    uint64_t t0;
    SwitchPerfScope* parent;
    explicit SwitchPerfScope(uint64_t& a) : acc(a), parent(gSwitchPerfCur) {
        t0 = armGetSystemTick();
        if (parent) {
            parent->acc += t0 - parent->t0;
        }
        gSwitchPerfCur = this;
    }
    ~SwitchPerfScope() {
        uint64_t t1 = armGetSystemTick();
        acc += t1 - t0;
        gSwitchPerfCur = parent;
        if (parent) {
            parent->t0 = t1;
        }
    }
};
#define SWPERF_CAT2(a, b) a##b
#define SWPERF_CAT(a, b) SWPERF_CAT2(a, b)
#define SWITCH_PERF_SCOPE(f) SwitchPerfScope SWPERF_CAT(swPerfScope_, __LINE__)(gSwitchPerf.f)
#else
#define SWITCH_PERF_SCOPE(f)
#endif
