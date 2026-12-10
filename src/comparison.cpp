#include "../include/comparison.hpp"
#include "../include/mesh.hpp"
#include "../include/output.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <tuple>

// Comparison intentionally requires coincident coordinates, never hidden interpolation.
using Key = std::tuple<long long, long long, long long>;

std::map<Key, double> readTable(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error("Cannot read " + path);
    }
    std::map<Key, double> data;
    std::string line;
    int number = 0;
    while (std::getline(f, line)) {
        ++number;
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::replace(line.begin(), line.end(), ';', ' ');
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream s(line);
        double t, x, y, T;
        if (!(s >> t >> x >> y >> T)) {
            if (number == 1 && line.find('t') != std::string::npos) {
                continue;
            }
            throw std::runtime_error("Bad row in " + path + ":" + std::to_string(number));
        }
        if (!std::isfinite(t) || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(T)) {
            throw std::runtime_error("Nonfinite table value");
        }
        Key k{std::llround(t * 1e6), std::llround(x * 1e6), std::llround(y * 1e6)};
        if (!data.emplace(k, T).second) {
            throw std::runtime_error("Duplicate coordinates in " + path);
        }
    }
    if (data.empty()) {
        throw std::runtime_error("Empty table " + path);
    }
    return data;
}

void compare(const std::string& a, const std::string& b) {
    auto x = readTable(a);
    auto y = readTable(b);
    double sq = 0;
    double ma = 0;
    double bias = 0;
    size_t matched = 0;
    for (auto [k, v] : y) {
        auto it = x.find(k);
        if (it == x.end()) {
            continue;
        }
        double d = it->second - v;
        sq += d * d;
        ma = std::max(ma, std::abs(d));
        bias += d;
        ++matched;
    }
    std::cout << "Matched " << matched << " of " << y.size() << " reference rows.\n";
    if (matched != y.size()) {
        throw std::runtime_error(
            "Reference contains unmatched points/times. Export ANSYS at the same coordinates in mm, seconds, degrees C.");
    }
    std::cout << std::setprecision(12)
              << "RMSE=" << std::sqrt(sq / matched)
              << "; max_abs=" << ma
              << "; bias=" << bias / matched << " deg C\n";
}

void snapshot(const std::string& path, const std::string& out, int h, int time) {
    Config c;
    c.out = out;
    Mesh m(h, c);
    auto table = readTable(path);
    Vec u(m.n);
    for (int i = 0; i < m.n; ++i) {
        auto p = m.nodes[i].p;
        Key key{std::llround(time * 1e6), std::llround(p.x * 1e6), std::llround(p.y * 1e6)};
        auto it = table.find(key);
        if (it == table.end()) {
            throw std::runtime_error("Snapshot lacks an interior point");
        }
        u[i] = it->second;
    }
    // Preserve stored boundary temperatures, regardless of original boundary settings.
    for (size_t i = m.n; i < m.nodes.size(); ++i) {
        auto p = m.nodes[i].p;
        Key key{std::llround(time * 1e6), std::llround(p.x * 1e6), std::llround(p.y * 1e6)};
        auto it = table.find(key);
        if (it == table.end()) {
            throw std::runtime_error("Snapshot lacks a boundary point");
        }
        m.nodes[i].kind = 1;
        m.nodes[i].value = it->second;
    }
    // writePlot uses temperature(); boundary values are handled there.
    std::filesystem::create_directories(out);
    outline(out);
    writePlot(m, u, "snapshot", time);
}
