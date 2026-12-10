#pragma once

#include "config.hpp"
#include "types.hpp"
#include <array>
#include <filesystem>
#include <utility>

struct Mesh {
    int h;
    int n = 0;
    int nx;
    int ny;
    Config c;
    std::vector<Node> nodes;
    std::map<std::pair<long long, long long>, int> ids;
    std::vector<std::array<int, 4>> nb;
    std::vector<Row> L;
    Vec source;

    Mesh(int step, const Config& config);

    std::pair<long long, long long> key(Point p) const;
    int add(Point p);
    Point intersection(Point p, int dx, int dy) const;
    std::array<double, 3> axisStencil(int i, int axis) const;
    double temperature(int i, const Vec& u) const;
    void writeMesh(const std::filesystem::path& dir) const;
};
