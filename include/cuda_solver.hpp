#pragma once

#include "solver.hpp"

void initializeCuda();
std::vector<Vec> runCudaExplicit(const CSR& op, const Vec& source, int steps, int substeps, double dt);
std::vector<Vec> runCudaImplicit(const Mesh& mesh, const DirectionalSweep& alongX,
                                 const DirectionalSweep& alongY, int steps, double& maxResidual);
