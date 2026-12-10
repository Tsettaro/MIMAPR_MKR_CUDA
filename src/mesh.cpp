#include "../include/mesh.hpp"
#include "../include/geometry.hpp"
#include "../include/output.hpp"
#include "../include/solver.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

std::pair<long long, long long> Mesh::key(Point p) const {
    return {std::llround(p.x * 1e8), std::llround(p.y * 1e8)};
}

int Mesh::add(Point p) {
    auto k = key(p);
    auto it = ids.find(k);
    if (it != ids.end()) {
        return it->second;
    }
    int i = int(nodes.size());
    nodes.push_back(classify(p, c));
    ids[k] = i;
    return i;
}

Point Mesh::intersection(Point p, int dx, int dy) const {
    std::vector<double> distances;
    auto candidate = [&](double d) {
        if (d > eps && d <= h + eps) {
            Point q{p.x + d * dx, p.y + d * dy};
            Node b = classify(q, c);
            if (b.kind > 0) {
                distances.push_back(d);
            }
        }
    };
    if (dx) {
        candidate((0 - p.x) / dx);
        candidate((500 - p.x) / dx);
    }
    if (dy) {
        candidate((0 - p.y) / dy);
        candidate((400 - p.y) / dy);
    }
    for (auto circle : {std::array<double, 3>{holeX, holeY, holeRadius},
                        std::array<double, 3>{350, 250, 150}}) {
        double rx = p.x - circle[0];
        double ry = p.y - circle[1];
        double b = rx * dx + ry * dy;
        double d = b * b - (rx * rx + ry * ry - circle[2] * circle[2]);
        if (d >= -eps) {
            double root = std::sqrt(std::max(0.0, d));
            candidate(-b - root);
            candidate(-b + root);
        }
    }
    if (distances.empty()) {
        throw std::runtime_error("Missing boundary intersection");
    }
    double d = *std::min_element(distances.begin(), distances.end());
    return {p.x + d * dx, p.y + d * dy};
}

Mesh::Mesh(int step, const Config& config)
    : h(step), nx(500 / h + 1), ny(400 / h + 1), c(config) {
    // Interior unknowns first. Exact grid/boundary intersections follow.
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            Point p{double(i * h), double(j * h)};
            if (classify(p, c).kind == 0) {
                add(p);
            }
        }
    }
    n = int(nodes.size());
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            Point p{double(i * h), double(j * h)};
            if (classify(p, c).kind > 0) {
                add(p);
            }
        }
    }
    nb.resize(n);
    int dx[4] = {-1, 1, 0, 0};
    int dy[4] = {0, 0, -1, 1};
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < 4; ++k) {
            Point p = nodes[i].p;
            Point q{p.x + dx[k] * h, p.y + dy[k] * h};
            if (classify(q, c).kind < 0) {
                q = intersection(p, dx[k], dy[k]);
            }
            nb[i][k] = add(q);
        }
    }
    for (size_t b = n; b < nodes.size(); ++b) {
        auto& node = nodes[b];
        if (fixedTemperature(node.kind)) {
            continue;
        }
        std::vector<std::pair<double, int>> near;
        for (int i = 0; i < n; ++i) {
            double rx = nodes[i].p.x - node.p.x;
            double ry = nodes[i].p.y - node.p.y;
            double d2 = rx * rx + ry * ry;
            if (d2 <= 16.0 * h * h && rx * node.nx + ry * node.ny < -eps) {
                near.push_back({d2, i});
            }
        }
        std::sort(near.begin(), near.end());
        if (near.size() > 12) {
            near.resize(12);
        }
        if (near.size() < 3) {
            throw std::runtime_error("Insufficient boundary stencil");
        }
        // Constrained affine least squares: T_i=a*(1+s*n.r_i)+b*t.r_i.
        // T_boundary=a, dT/dn=s*a. For insulation s=0.
        double sgn = node.kind == 2 ? 0 : c.sign();
        double aa = 0;
        double ab = 0;
        double bb = 0;
        for (auto [d2, i] : near) {
            double rx = nodes[i].p.x - node.p.x;
            double ry = nodes[i].p.y - node.p.y;
            double u = 1 + sgn * (node.nx * rx + node.ny * ry);
            double v = (-node.ny * rx + node.nx * ry) / h;
            double w = 1 / d2;
            aa += w * u * u;
            ab += w * u * v;
            bb += w * v * v;
        }
        double det = aa * bb - ab * ab;
        if (det < 1e-20) {
            throw std::runtime_error("Singular boundary reconstruction");
        }
        for (auto [d2, i] : near) {
            double rx = nodes[i].p.x - node.p.x;
            double ry = nodes[i].p.y - node.p.y;
            double u = 1 + sgn * (node.nx * rx + node.ny * ry);
            double v = (-node.ny * rx + node.nx * ry) / h;
            node.weights[i] = (bb * u - ab * v) / (d2 * det);
        }
    }
    L.resize(n);
    source.assign(n, 0);
    for (int i = 0; i < n; ++i) {
        for (int axis = 0; axis < 2; ++axis) {
            int l = nb[i][axis * 2];
            int r = nb[i][axis * 2 + 1];
            auto [left, center, right] = axisStencil(i, axis);
            L[i][i] += center;
            auto insert = [&](int j, double coef) {
                if (j < n) {
                    L[i][j] += coef;
                } else if (fixedTemperature(nodes[j].kind)) {
                    source[i] += coef * nodes[j].value;
                } else {
                    for (auto [k, w] : nodes[j].weights) {
                        L[i][k] += coef * w;
                    }
                }
            };
            insert(l, left);
            insert(r, right);
        }
    }
    for (int i = 0; i < n; ++i) {
        source[i] *= c.conductivity;
        for (auto& kv : L[i]) {
            kv.second *= c.conductivity;
        }
    }
}

std::array<double, 3> Mesh::axisStencil(int i, int axis) const {
    const Point p = nodes[i].p;
    const Point left = nodes[nb[i][2 * axis]].p;
    const Point right = nodes[nb[i][2 * axis + 1]].p;
    const double a = std::hypot(left.x - p.x, left.y - p.y);
    const double b = std::hypot(right.x - p.x, right.y - p.y);
    return {2 / (a * (a + b)), -2 / (a * b), 2 / (b * (a + b))};
}

double Mesh::temperature(int i, const Vec& u) const {
    if (i < n) {
        return u[i];
    }
    if (fixedTemperature(nodes[i].kind)) {
        return nodes[i].value;
    }
    double v = 0;
    for (auto [j, w] : nodes[i].weights) {
        v += w * u[j];
    }
    return v;
}

void Mesh::writeMesh(const std::filesystem::path& dir) const {
    auto f = output(dir / ("mesh_h" + std::to_string(h) + ".txt"));
    f << "# id x y kind nx ny\n";
    for (size_t i = 0; i < nodes.size(); ++i) {
        auto& b = nodes[i];
        f << i << ' ' << b.p.x << ' ' << b.p.y << ' '
          << b.kind << ' ' << b.nx << ' ' << b.ny << '\n';
    }
    auto a = output(dir / ("operator_h" + std::to_string(h) + ".mtx"));
    CSR csr(L);
    a << "%%MatrixMarket matrix coordinate real general\n"
      << n << ' ' << n << ' ' << csr.val.size() << '\n';
    for (int i = 0; i < n; ++i) {
        for (int k = csr.ptr[i]; k < csr.ptr[i + 1]; ++k) {
            a << i + 1 << ' ' << csr.col[k] + 1 << ' ' << csr.val[k] << '\n';
        }
    }
}
