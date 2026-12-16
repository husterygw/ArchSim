#pragma once
#include "attention.hpp"
#include "matrix.hpp"

inline Steps Stage::start(int i, double t) {
    if (name == "dsa")
        return sparse(tasks.at(i), t);
    if (name == "prefill" || name == "decode")
        return dense(tasks.at(i), t);
    if (name == "nvjet" || name == "gate" || name == "down")
        return production(tasks.at(i), t);
    return matrix(tasks.at(i), t);
}
