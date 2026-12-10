#pragma once

#include "mesh.hpp"
#include <fstream>
#include <string>

Vec run(const Mesh& m, const std::string& method, std::ofstream& stats);
