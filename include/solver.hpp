#pragma once

#include "sweep_line.hpp"
#include "types.hpp"

struct Mesh;

struct CSR {
    std::vector<int> ptr;
    std::vector<int> col;
    Vec val;

    explicit CSR(const std::vector<Row>& rows);
};

class DirectionalSweep {
public:
    struct Line {
        int lowerBoundary;
        int upperBoundary;
        std::vector<SweepEquation> equations;
    };

    DirectionalSweep(const Mesh& mesh, int axis);

    double solve(const Vec& previous, Vec& next) const;
    std::size_t nonzeros() const { return nonzeros_; }
    const std::vector<Line>& lines() const { return lines_; }

private:
    const Mesh& mesh_;
    std::vector<Line> lines_;
    std::size_t nonzeros_ = 0;
};
