#include "../include/validation.hpp"
#include "../include/geometry.hpp"
#include "../include/mesh.hpp"
#include "../include/solver.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>

#ifdef LAB1_CUDA
#include "../include/cuda_solver.hpp"

static void checkCudaExplicit() {
    const CSR matrix({{{0, -1.0}}, {{1, -2.0}}});
    const Vec source{2.0, 4.0};
    for (int substeps : {1, 2, 3}) {
        const auto history = runCudaExplicit(matrix, source, 2, substeps, 0.5);
        for (size_t step = 0; step < history.size(); ++step) {
            for (size_t i = 0; i < source.size(); ++i) {
                const double factor = 1.0 + 0.5 * matrix.val[i] / substeps;
                const double expected = 2.0 * (1.0 - std::pow(factor, int(step) * substeps));
                const double got = history[step][i];
                if (!std::isfinite(got) || std::abs(got - expected) > 1e-12)
                    throw std::runtime_error("CUDA explicit substeps test");
            }
        }
    }
}

static void checkCudaImplicit(const Mesh& mesh) {
    const DirectionalSweep alongX(mesh, 0), alongY(mesh, 1);
    constexpr int steps = 4;
    double residual = 0.0;
    const auto history = runCudaImplicit(mesh, alongX, alongY, steps, residual);
    if (history.size() != steps + 1 || !std::isfinite(residual) || residual > 1e-10)
        throw std::runtime_error("CUDA implicit history or residual test");

    Vec cpu(mesh.n, 0.0), intermediate(mesh.n);
    for (int step = 0; step <= steps; ++step) {
        if (step > 0) {
            alongX.solve(cpu, intermediate);
            alongY.solve(intermediate, cpu);
        }
        for (int i = 0; i < mesh.n; ++i) {
            const double got = history[step][i];
            if (!std::isfinite(got) || std::abs(got - cpu[i]) > 1e-10)
                throw std::runtime_error("CUDA implicit X/Y sweep test");
        }
    }
}
#endif

void selfTest() {
    Config c;
    if (classify({0, 200}, c).kind != 1 || classify({500, 100}, c).kind != 1 ||
        classify({200, 0}, c).kind != 3 || classify({200, 400}, c).kind != 3 ||
        classify({holeX + holeRadius, holeY}, c).kind != 2 ||
        inside({holeX, holeY}) || !inside({355, 155}) ||
        classify({440, 370}, c).kind != 4) {
        throw std::runtime_error("N=6 geometry/boundary test");
    }
    for (int h : {5, 10}) {
        Mesh m(h, c);
        for (int i = 0; i < m.n; ++i) {
            if (classify(m.nodes[i].p, c).kind != 0) {
                throw std::runtime_error("Interior classification");
            }
        }
        for (size_t b = m.n; b < m.nodes.size(); ++b) {
            auto& n = m.nodes[b];
            if (fixedTemperature(n.kind)) {
                continue;
            }
            // Exact recovery of an affine field satisfying the imposed normal condition.
            double s = n.kind == 2 ? 0 : c.sign();
            double a = 2.3;
            double tangent = 0.17;
            double got = 0;
            for (auto [i, w] : n.weights) {
                double rx = m.nodes[i].p.x - n.p.x;
                double ry = m.nodes[i].p.y - n.p.y;
                got += w * (a * (1 + s * (rx * n.nx + ry * n.ny)) +
                            tangent * (-rx * n.ny + ry * n.nx));
            }
            if (std::abs(got - a) > 1e-9) {
                throw std::runtime_error("Boundary consistency test");
            }
        }
        // Interior nonuniform second derivative: Laplacian(x^2+y^2)=4.
        for (int i = 0; i < m.n; ++i) {
            double lap = 0;
            auto p = m.nodes[i].p;
            for (int axis = 0; axis < 2; ++axis) {
                auto l = m.nodes[m.nb[i][2 * axis]].p;
                auto r = m.nodes[m.nb[i][2 * axis + 1]].p;
                double a = std::hypot(l.x - p.x, l.y - p.y);
                double b = std::hypot(r.x - p.x, r.y - p.y);
                lap += 2 * ((l.x * l.x + l.y * l.y) / (a * (a + b)) -
                            (p.x * p.x + p.y * p.y) / (a * b) +
                            (r.x * r.x + r.y * r.y) / (b * (a + b)));
            }
            if (std::abs(lap - 4) > 1e-7) {
                throw std::runtime_error("Laplacian consistency test");
            }
        }
        Vec previous(m.n);
        Vec next(m.n);
        for (int i = 0; i < m.n; ++i) {
            previous[i] = 20 + 0.02 * m.nodes[i].p.x + 0.01 * m.nodes[i].p.y;
        }
        const double scale = c.dt * c.conductivity;
        for (int axis = 0; axis < 2; ++axis) {
            DirectionalSweep sweep(m, axis);
            sweep.solve(previous, next);
            for (int i = 0; i < m.n; ++i) {
                auto [left, center, right] = m.axisStencil(i, axis);
                int l = m.nb[i][2 * axis];
                int r = m.nb[i][2 * axis + 1];
                double lower = l < m.n ? next[l] : m.temperature(l, previous);
                double upper = r < m.n ? next[r] : m.temperature(r, previous);
                double residual =
                    next[i] - scale * (left * lower + center * next[i] + right * upper) -
                    previous[i];
                if (!std::isfinite(residual) || std::abs(residual) > 1e-9) {
                    throw std::runtime_error("Directional sweep test");
                }
            }
        }
#ifdef LAB1_CUDA
        checkCudaImplicit(m);
#endif
    }
#ifdef LAB1_CUDA
    checkCudaExplicit();
    std::cout << "PASS: CUDA explicit substeps and implicit X/Y sweeps.\n";
#endif
    std::cout
        << "PASS: geometry, affine boundary reconstruction, nonuniform Laplacian, X/Y tridiagonal sweeps.\n";
}
