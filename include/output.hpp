#pragma once

#include "mesh.hpp"
#include <filesystem>
#include <fstream>
#include <ostream>
#include <string>

std::ofstream output(const std::filesystem::path& path);
std::string stem(const Config& c, int h, const std::string& method);
void writeGrid(std::ostream& f, const Mesh& m, const Vec& u);
void writePlot(const Mesh& m, const Vec& u, const std::string& base, int time);
void outline(const std::filesystem::path& dir);
