#include "../include/geometry.hpp"
#include <cmath>

bool fixedTemperature(int kind) {
    return kind == 1 || kind == 4;
}

bool inside(Point p) {
    if (p.x < -eps || p.y < -eps || p.x > 500 + eps || p.y > 400 + eps) {
        return false;
    }
    if (p.x > 350 && p.y > 250 && std::hypot(p.x - 350, p.y - 250) > 150 + eps) {
        return false;
    }
    return std::hypot(p.x - holeX, p.y - holeY) >= 50 - eps;
}

Node classify(Point p, const Config& c) {
    Node b{p, 0, 0, 0, {}, 0};
    if (!inside(p)) {
        b.kind = -1;
        return b;
    }
    // N=6: left/right heated; top/bottom cooled; hole insulated.
    // Heating has priority at the corners shared with other boundary types.
    if (std::abs(p.x) < eps || (std::abs(p.x - 500) < eps && p.y <= 250 + eps)) {
        b.kind = 1;
        b.value = 100;
        b.nx = p.x < 250 ? -1 : 1;
        return b;
    }
    double r = std::hypot(p.x - holeX, p.y - holeY);
    if (std::abs(r - holeRadius) < eps) {
        b.kind = 2;
        b.nx = (holeX - p.x) / holeRadius;
        b.ny = (holeY - p.y) / holeRadius;
    } else if (std::abs(p.y) < eps) {
        b.kind = 3;
        b.ny = -1;
    } else if (std::abs(p.y - 400) < eps && p.x <= 350 + eps) {
        b.kind = 3;
        b.ny = 1;
    } else if (p.x >= 350 - eps && p.y >= 250 - eps &&
               std::abs(std::hypot(p.x - 350, p.y - 250) - 150) < eps) {
        b.kind = c.arc == "zero" ? 4
               : (c.arc == "heat" ? 1 : (c.arc == "insulated" ? 2 : 3));
        b.nx = (p.x - 350) / 150;
        b.ny = (p.y - 250) / 150;
        b.value = b.kind == 1 ? 100 : 0;
    }
    return b;
}
