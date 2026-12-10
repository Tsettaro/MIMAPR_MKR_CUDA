#include "../include/simulation.hpp"
#include "../include/output.hpp"
#include "../include/solver.hpp"
#include "../include/timing.hpp"
#ifdef LAB1_CUDA
#include "../include/cuda_solver.hpp"
#endif
#include <algorithm>
#include <charconv>
#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>

static void appendNumber(std::string& text, double value) {
    char buffer[32];
    const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value,
                                      std::chars_format::general, 15);
    if (result.ec != std::errc{}) {
        throw std::runtime_error("Cannot format a result value");
    }
    text.append(buffer, result.ptr);
}

Vec run(const Mesh& m, const std::string& method, std::ofstream& stats) {
    auto start = std::chrono::steady_clock::now();
    auto& c = m.c;
    std::string base = stem(c, m.h, method);
    auto f = output(std::filesystem::path(c.out) / (base + ".txt"));
    f << "t x y T\n";

    const bool explicitMethod = method == "explicit";
    std::optional<CSR> l;
    std::vector<DirectionalSweep> sweeps;
    std::size_t nonzeros = 0;
    double maxres = 0;

    if (explicitMethod) {
        l.emplace(m.L);
    } else {
        sweeps.reserve(2);
        sweeps.emplace_back(m, 0);
        sweeps.emplace_back(m, 1);
        nonzeros = sweeps[0].nonzeros() + sweeps[1].nonzeros();
    }

    double bound = 0;
    int negative = 0;
    for (int i = 0; i < m.n; ++i) {
        double row = 0;
        for (auto [j, v] : m.L[i]) {
            row += std::abs(v);
            if (j != i && v < -1e-12) {
                ++negative;
            }
        }
        bound = std::max(bound, row);
    }

    // For monotone dissipative L, dt <= 2/||L||_infinity is sufficient.
    // For non-monotone stencils this is a conservative scale, not a proof.
    int sub = 1;
    if (explicitMethod && c.dt * bound > 1.8) {
        if (!c.substeps) {
            throw std::runtime_error(
                "Explicit dt=1 exceeds conservative cut-cell limit; use --substeps (documented internal subcycling)");
        }
        double requested = std::ceil(c.dt * bound / 1.8);
        if (!std::isfinite(requested) || requested > 1000000) {
            throw std::runtime_error("Required explicit substeps exceed the supported limit");
        }
        sub = int(requested);
    }
    if (explicitMethod && sub > 1) {
        std::cout << base << ": explicit internal dt=" << c.dt / sub
                  << " s (" << sub << " substeps per saved second)\n";
    }

    int steps = int(std::llround(c.end / c.dt));
#ifdef LAB1_CUDA
    const auto history = explicitMethod
        ? runCudaExplicit(*l, m.source, steps, sub, c.dt)
        : runCudaImplicit(m, sweeps[0], sweeps[1], steps, maxres);
    const Vec& u = history.back();
#else
    Vec u(m.n, 0);
    Vec intermediate(explicitMethod ? 0 : m.n);
    std::vector<Vec> history;
    history.reserve(steps + 1);
    for (int k = 0; k <= steps; ++k) {
        history.push_back(u);
        if (k == steps) {
            break;
        }
        if (explicitMethod) {
            Vec next(u.size());
            {
                // One team for all substeps. Time steps remain ordered.
                ForTimer timer;
#ifdef _OPENMP
#pragma omp parallel
#endif
                {
                    for (int step = 0; step < sub; ++step) {
                        const Vec& previous = (step % 2 == 0) ? u : next;
                        Vec& current = (step % 2 == 0) ? next : u;
#ifdef _OPENMP
#pragma omp for
#endif
                        for (int i = 0; i < m.n; ++i) {
                            double du = 0;
                            for (int j = l->ptr[i]; j < l->ptr[i + 1]; ++j) {
                                du += l->val[j] * previous[l->col[j]];
                            }
                            current[i] = previous[i] + (c.dt / sub) * (du + m.source[i]);
                        }
                        // Implicit omp-for barrier: next step may read current.
                    }
                }
            }
            if (sub % 2 != 0) {
                u.swap(next);
            }
        } else {
            maxres = std::max(maxres, sweeps[0].solve(u, intermediate));
            maxres = std::max(maxres, sweeps[1].solve(intermediate, u));
        }
    }
#endif

    std::vector<std::string> coordinates;
    coordinates.reserve(m.nodes.size());
    for (const auto& node : m.nodes) {
        std::string& row = coordinates.emplace_back(" ");
        appendNumber(row, node.p.x);
        row += ' ';
        appendNumber(row, node.p.y);
        row += ' ';
    }

    std::string layer;
    layer.reserve(m.nodes.size() * 32);
    for (int k = 0; k <= steps; ++k) {
        double time = k * c.dt;
        const Vec& saved = history[k];
        layer.clear();
        std::string timeColumn;
        appendNumber(timeColumn, time);
        for (size_t i = 0; i < m.nodes.size(); ++i) {
            double v = m.temperature(int(i), saved);
            if (!std::isfinite(v) || std::abs(v) > 1e100) {
                throw std::runtime_error("Non-finite/divergent solution");
            }
            layer += timeColumn;
            layer += coordinates[i];
            appendNumber(layer, v);
            layer += '\n';
        }
        f.write(layer.data(), static_cast<std::streamsize>(layer.size()));
        if (std::abs(time - c.plotTime) < eps) {
            writePlot(m, saved, base, c.plotTime);
        }
    }
    f.close();

    double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    auto [lo, hi] = std::minmax_element(u.begin(), u.end());
    stats << m.h << ',' << method << ',' << m.n << ',' << m.nodes.size() - m.n << ','
          << nonzeros << ',' << sub << ',' << c.dt / sub << ',' << c.conductivity << ','
          << negative << ',' << bound << ",0," << maxres << ',' << *lo << ',' << *hi << ','
          << seconds << '\n';
    std::cout << base << ": unknowns=" << m.n << ", nnz(A)=" << nonzeros
              << ", substeps=" << sub << ", max residual=" << maxres
              << ", elapsed=" << seconds << " s\n";
    return u;
}
