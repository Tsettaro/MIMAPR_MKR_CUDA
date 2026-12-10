#pragma once

#include <cmath>

struct SweepEquation {
    int node;
    double lower;
    double diagonal;
    double upper;
    double inversePivot;
    double upperRatio;
};

// The two boundary contributions are evaluated from the input field of this sweep.
#ifdef __CUDACC__
__host__ __device__
#endif
inline double solveSweepLine(const SweepEquation* equations, int count,
                             double firstSource, double lastSource,
                             const double* previous, double* next) {
    const int last = count - 1;
    // Forward sweep with precomputed Thomas factors.
    double previousValue = 0.0;
    for (int j = 0; j < count; ++j) {
        const auto& equation = equations[j];
        double rhs = previous[equation.node];
        if (j == 0) rhs += firstSource;
        if (j == last) rhs += lastSource;
        previousValue = (rhs + equation.lower * previousValue) * equation.inversePivot;
        next[equation.node] = previousValue;
    }

    // Back substitution in this contiguous segment.
    for (int j = last; j > 0; --j) {
        const auto& equation = equations[j - 1];
        next[equation.node] += equation.upperRatio * next[equations[j].node];
    }

    double rhsNorm = 0.0;
    double residualNorm = 0.0;
    for (int j = 0; j < count; ++j) {
        const auto& equation = equations[j];
        double rhs = previous[equation.node];
        if (j == 0) rhs += firstSource;
        if (j == last) rhs += lastSource;
        double error = equation.diagonal * next[equation.node] - rhs;
        if (j > 0) error -= equation.lower * next[equations[j - 1].node];
        if (j < last) error -= equation.upper * next[equations[j + 1].node];
        rhsNorm += rhs * rhs;
        residualNorm += error * error;
    }
    const double scale = std::sqrt(rhsNorm);
    return std::sqrt(residualNorm) / (scale > 1.0 ? scale : 1.0);
}
