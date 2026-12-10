#include "../include/solver.hpp"
#include "../include/mesh.hpp"
#include "../include/timing.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

CSR::CSR(const std::vector<Row>& rows) {
    ptr.push_back(0);
    for (const auto& row : rows) {
        for (auto [column, value] : row) {
            if (std::abs(value) > 1e-15) {
                col.push_back(column);
                val.push_back(value);
            }
        }
        ptr.push_back(static_cast<int>(col.size()));
    }
}

DirectionalSweep::DirectionalSweep(const Mesh& mesh, int axis) : mesh_(mesh) {
    const int lower = 2 * axis;
    const int upper = lower + 1;
    const double scale = mesh.c.dt * mesh.c.conductivity;
    for (int first = 0; first < mesh.n; ++first) {
        if (mesh.nb[first][lower] < mesh.n) {
            continue;
        }

        Line line{mesh.nb[first][lower], 0, {}};
        double previousRatio = 0.0;
        int node = first;
        while (node < mesh.n) {
            auto [left, center, right] = mesh.axisStencil(node, axis);
            left *= scale;
            right *= scale;
            const double diagonal = 1 - scale * center;
            const double pivot = diagonal - left * previousRatio;
            if (!std::isfinite(pivot) || pivot <= 0) {
                throw std::runtime_error("Invalid pivot in tridiagonal sweep");
            }

            const int next = mesh.nb[node][upper];
            const double inversePivot = 1 / pivot;
            const double upperRatio = next < mesh.n ? right * inversePivot : 0.0;
            line.equations.push_back({node, left, diagonal, right, inversePivot, upperRatio});
            previousRatio = upperRatio;
            node = next;
        }
        line.upperBoundary = node;
        nonzeros_ += 3 * line.equations.size() - 2;
        lines_.push_back(std::move(line));
    }
}

double DirectionalSweep::solve(const Vec& previous, Vec& next) const {
    double maxResidual = 0.0;
    {
        ForTimer timer;
#ifdef _OPENMP
#pragma omp parallel for reduction(max:maxResidual)
#endif
        for (std::size_t i = 0; i < lines_.size(); ++i) {
            const auto& line = lines_[i];
            const auto& equations = line.equations;
            // Both boundary values are taken from the input field of this sweep.
            const double firstSource =
                equations.front().lower * mesh_.temperature(line.lowerBoundary, previous);
            const double lastSource =
                equations.back().upper * mesh_.temperature(line.upperBoundary, previous);
            const double residual = solveSweepLine(equations.data(), int(equations.size()),
                                                   firstSource, lastSource,
                                                   previous.data(), next.data());
            const double checked =
                std::isfinite(residual) ? residual : std::numeric_limits<double>::infinity();
            maxResidual = std::max(maxResidual, checked);
        }
    }
    if (maxResidual > 1e-10) {
        throw std::runtime_error("Tridiagonal sweep residual too large");
    }
    return maxResidual;
}
