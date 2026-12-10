#include <cuda_runtime.h>

#include "cuda_solver.hpp"
#include "geometry.hpp"
#include "mesh.hpp"
#include "timing.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <string>

#define THREADS_IMPLICIT 32
#define THREADS_EXPLICIT 256

struct BoundaryNode {
    int firstWeight, endWeight;
    double fixedValue;
};

struct BoundaryWeight {
    int node;
    double value;
};

struct Segment {
    int firstEquation, count;
    int lowerBoundary, upperBoundary;
};

static void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

static void freeGpuMemory(std::initializer_list<void*> buffers) {
    for (void* buffer : buffers) {
        if (buffer != nullptr) {
            cudaFree(buffer);
        }
    }
}

static __global__ void explicitStep(int n, const int* offsets, const int* columns, const double* values,
                             const double* source, double dt, const double* previous, double* next) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    double sum = 0.0;
    for (int j = offsets[i]; j < offsets[i + 1]; ++j)
        sum += values[j] * previous[columns[j]];
    next[i] = previous[i] + dt * (sum + source[i]);
}

static __device__ double boundaryTemperature(const BoundaryNode& boundary, const BoundaryWeight* weights,
                                      const double* previous) {
    double temperature = boundary.fixedValue;
    for (int i = boundary.firstWeight; i < boundary.endWeight; ++i)
        temperature += weights[i].value * previous[weights[i].node];
    return temperature;
}

static __global__ void thomasSweep(int count, const Segment* segments, const SweepEquation* equations,
                            const BoundaryNode* boundaries, const BoundaryWeight* weights,
                            const double* previous, double* next, double* maxResiduals) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    // Each thread solves one segment from one boundary to the other.
    const Segment segment = segments[i];
    const SweepEquation* line = equations + segment.firstEquation;
    const double firstSource = line[0].lower *
        boundaryTemperature(boundaries[segment.lowerBoundary], weights, previous);
    const double lastSource = line[segment.count - 1].upper *
        boundaryTemperature(boundaries[segment.upperBoundary], weights, previous);
    const double residual = solveSweepLine(line, segment.count, firstSource, lastSource, previous, next);

    // Keep a nonfinite residual so the CPU catches it after the run.
    if (!isfinite(residual) || residual > maxResiduals[i])
        maxResiduals[i] = residual;
}

static std::vector<Vec> downloadHistory(const double* gpuHistory, int n, int steps) {
    Vec flat((size_t(steps) + 1) * n);
    if (!flat.empty())
        checkCuda(cudaMemcpy(flat.data(), gpuHistory, flat.size() * sizeof(double), cudaMemcpyDeviceToHost), "Copy temperature history to CPU");

    std::vector<Vec> layers;
    layers.reserve(size_t(steps) + 1);
    for (int step = 0; step <= steps; step++) {
        const auto first = flat.begin() + size_t(step) * n;
        layers.emplace_back(first, first + n);
    }
    return layers;
}

void initializeCuda() {
    checkCuda(cudaFree(nullptr), "Initialize CUDA");
}

std::vector<Vec> runCudaExplicit(const CSR& op, const Vec& source, int steps, int substeps, double dt) {
    int n = source.size();
    size_t nodeBytes = source.size() * sizeof(double);
    size_t historyBytes = (size_t(steps) + 1) * nodeBytes;
    size_t offsetBytes = op.ptr.size() * sizeof(int);
    size_t columnBytes = op.col.size() * sizeof(int);
    size_t valueBytes = op.val.size() * sizeof(double);

    int* gpuOffsets = nullptr;
    int* gpuColumns = nullptr;
    double* gpuValues = nullptr;
    double* gpuSource = nullptr;
    double* gpuScratch = nullptr;
    double* gpuHistory = nullptr;
    const auto freeBuffers = [&] {
        freeGpuMemory({gpuHistory, gpuScratch, gpuSource, gpuValues, gpuColumns, gpuOffsets});
    };

    try {
        // Copy the sparse matrix and source term to the GPU.
        checkCuda(cudaMalloc(&gpuOffsets, offsetBytes), "Allocate row offsets");
        checkCuda(cudaMemcpy(gpuOffsets, op.ptr.data(), offsetBytes, cudaMemcpyHostToDevice), "Copy row offsets to GPU");
        if (!op.col.empty()) {
            checkCuda(cudaMalloc(&gpuColumns, columnBytes), "Allocate column indices");
            checkCuda(cudaMalloc(&gpuValues, valueBytes), "Allocate matrix values");
            checkCuda(cudaMemcpy(gpuColumns, op.col.data(), columnBytes, cudaMemcpyHostToDevice), "Copy column indices to GPU");
            checkCuda(cudaMemcpy(gpuValues, op.val.data(), valueBytes, cudaMemcpyHostToDevice), "Copy matrix values to GPU");
        }
        checkCuda(cudaMalloc(&gpuSource, nodeBytes), "Allocate source term");
        checkCuda(cudaMemcpy(gpuSource, source.data(), nodeBytes, cudaMemcpyHostToDevice), "Copy source term to GPU");
        checkCuda(cudaMalloc(&gpuScratch, nodeBytes), "Allocate scratch buffer");
        checkCuda(cudaMalloc(&gpuHistory, historyBytes), "Allocate temperature history");

        const int blocks = (n + THREADS_EXPLICIT - 1) / THREADS_EXPLICIT;
        {
            const ForTimer timer;
            checkCuda(cudaMemset(gpuHistory, 0, nodeBytes), "Set initial temperature");
            for (int step = 1; step <= steps; step++) {
                const double* previous = gpuHistory + size_t(step - 1) * n;
                double* current = gpuHistory + size_t(step) * n;
                for (int substep = 1; substep <= substeps; ++substep) {
                    // The last substep writes into the saved layer.
                    double* next = (substeps - substep) % 2 == 0 ? current : gpuScratch;
                    explicitStep<<<blocks, THREADS_EXPLICIT >>>(n, gpuOffsets, gpuColumns, gpuValues, gpuSource, dt / substeps, previous, next);
                    checkCuda(cudaGetLastError(), "Launch explicit step");
                    previous = next;
                }
            }
            checkCuda(cudaDeviceSynchronize(), "Finish explicit calculation");
        }

        auto history = downloadHistory(gpuHistory, n, steps);
        freeBuffers();
        return history;
    } catch (...) {
        freeBuffers();
        throw;
    }
}

std::vector<Vec> runCudaImplicit(const Mesh& mesh, const DirectionalSweep& alongX,
                                 const DirectionalSweep& alongY, int steps, double& maxResidual) {
    // Pack the same equations that DirectionalSweep uses on the CPU.
    std::vector<Segment> segments;
    std::vector<SweepEquation> equations;
    for (const DirectionalSweep* sweep : {&alongX, &alongY}) {
        for (const auto& line : sweep->lines()) {
            segments.push_back({int(equations.size()), int(line.equations.size()),
                                line.lowerBoundary - mesh.n, line.upperBoundary - mesh.n});
            equations.insert(equations.end(), line.equations.begin(), line.equations.end());
        }
    }

    // Fixed boundaries have no weights. Other temperatures are weighted sums.
    std::vector<BoundaryNode> boundaries;
    std::vector<BoundaryWeight> weights;
    for (size_t i = mesh.n; i < mesh.nodes.size(); ++i) {
        const Node& node = mesh.nodes[i];
        int first = int(weights.size());
        const bool fixed = fixedTemperature(node.kind);
        if (!fixed) {
            for (auto [index, weight] : node.weights)
                weights.push_back({index, weight});
        }
        boundaries.push_back({first, int(weights.size()), fixed ? node.value : 0.0});
    }

    size_t segmentBytes = segments.size() * sizeof(Segment);
    size_t equationBytes = equations.size() * sizeof(SweepEquation);
    size_t boundaryBytes = boundaries.size() * sizeof(BoundaryNode);
    size_t weightBytes = weights.size() * sizeof(BoundaryWeight);
    size_t residualBytes = segments.size() * sizeof(double);
    size_t nodeBytes = size_t(mesh.n) * sizeof(double);
    size_t historyBytes = (size_t(steps) + 1) * nodeBytes;

    Segment* gpuSegments = nullptr;
    SweepEquation* gpuEquations = nullptr;
    BoundaryNode* gpuBoundaries = nullptr;
    BoundaryWeight* gpuWeights = nullptr;
    double* gpuResiduals = nullptr;
    double* gpuIntermediate = nullptr;
    double* gpuHistory = nullptr;
    const auto freeBuffers = [&] {
        freeGpuMemory({gpuHistory, gpuIntermediate, gpuResiduals, gpuWeights,
                       gpuBoundaries, gpuEquations, gpuSegments});
    };

    try {
        // Copy the sweep coefficients and boundary conditions to the GPU.
        checkCuda(cudaMalloc(&gpuSegments, segmentBytes), "Allocate sweep segments");
        checkCuda(cudaMemcpy(gpuSegments, segments.data(), segmentBytes, cudaMemcpyHostToDevice),
                  "Copy sweep segments to GPU");
        checkCuda(cudaMalloc(&gpuEquations, equationBytes), "Allocate sweep equations");
        checkCuda(cudaMemcpy(gpuEquations, equations.data(), equationBytes, cudaMemcpyHostToDevice),
                  "Copy sweep equations to GPU");
        checkCuda(cudaMalloc(&gpuBoundaries, boundaryBytes), "Allocate boundary nodes");
        checkCuda(cudaMemcpy(gpuBoundaries, boundaries.data(), boundaryBytes, cudaMemcpyHostToDevice),
                  "Copy boundary nodes to GPU");
        if (!weights.empty()) {
            checkCuda(cudaMalloc(&gpuWeights, weightBytes), "Allocate boundary weights");
            checkCuda(cudaMemcpy(gpuWeights, weights.data(), weightBytes, cudaMemcpyHostToDevice),
                      "Copy boundary weights to GPU");
        }
        checkCuda(cudaMalloc(&gpuResiduals, residualBytes), "Allocate residuals");
        checkCuda(cudaMalloc(&gpuIntermediate, nodeBytes), "Allocate intermediate layer");
        checkCuda(cudaMalloc(&gpuHistory, historyBytes), "Allocate temperature history");

        const int xCount = int(alongX.lines().size()), yCount = int(alongY.lines().size());
        {
            ForTimer timer;
            checkCuda(cudaMemset(gpuHistory, 0, nodeBytes), "Set initial temperature");
            checkCuda(cudaMemset(gpuResiduals, 0, residualBytes), "Set initial residuals");
            for (int step = 1; step <= steps; ++step) {
                const double* previous = gpuHistory + size_t(step - 1) * mesh.n;
                double* current = gpuHistory + size_t(step) * mesh.n;

                // Both kernels use the same stream, so the X sweep finishes before Y.
                thomasSweep<<<(xCount + THREADS_IMPLICIT - 1) / THREADS_IMPLICIT, THREADS_IMPLICIT >>>(
                    xCount, gpuSegments, gpuEquations, gpuBoundaries,
                    gpuWeights, previous, gpuIntermediate, gpuResiduals);
                checkCuda(cudaGetLastError(), "Launch X sweep");

                thomasSweep<<<(yCount + THREADS_IMPLICIT - 1) / THREADS_IMPLICIT, THREADS_IMPLICIT >>>(
                    yCount, gpuSegments + xCount, gpuEquations, gpuBoundaries,
                    gpuWeights, gpuIntermediate, current, gpuResiduals + xCount);
                checkCuda(cudaGetLastError(), "Launch Y sweep");
            }
            checkCuda(cudaDeviceSynchronize(), "Finish implicit calculation");
        }

        Vec residuals(segments.size());
        checkCuda(cudaMemcpy(residuals.data(), gpuResiduals, residualBytes, cudaMemcpyDeviceToHost), "Copy residuals to CPU");
        for (double residual : residuals) {
            if (!std::isfinite(residual) || residual > 1e-10)
                throw std::runtime_error("Tridiagonal sweep residual too large");
            maxResidual = std::max(maxResidual, residual);
        }

        auto history = downloadHistory(gpuHistory, mesh.n, steps);
        freeBuffers();
        return history;
    } catch (...) {
        freeBuffers();
        throw;
    }
}
