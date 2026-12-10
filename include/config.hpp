#pragma once

#include <string>

struct Config {
    std::string out = "results";
    std::string arc = "zero";
    std::string robin = "cooling";
    std::string prefix = "lab1_N6";
    int end = 100;
    int plotTime = 100;
    double dt = 1;
    double conductivity = 50;
    bool substeps = true;
    bool plot = false;

    double sign() const { return robin == "cooling" ? -1.0 : 1.0; }
};
