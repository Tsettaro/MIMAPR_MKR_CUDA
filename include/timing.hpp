#pragma once

#include <chrono>

#ifdef _OPENMP
#include <omp.h>
#endif

// Lecture slides 4, 8, 12, 21: conditional build, wall clock, parallel and for.
inline double wallTime() {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}

extern double solutionForSeconds;

// Created by the calling thread, outside parallel regions. No nested timers.
struct ForTimer {
    double start = wallTime();
    ~ForTimer() { solutionForSeconds += wallTime() - start; }
};
