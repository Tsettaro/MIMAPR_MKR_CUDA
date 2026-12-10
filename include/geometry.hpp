#pragma once

#include "config.hpp"
#include "types.hpp"

bool fixedTemperature(int kind);
bool inside(Point p);
Node classify(Point p, const Config& c);
