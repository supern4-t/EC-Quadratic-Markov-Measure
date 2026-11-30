#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#include <opencv2/core.hpp>
#include "problem/Problem.h"
#include "shared/types.h"

class Optimizer {
public:
    virtual cv::Mat& run(cv::Mat& grid, Problem& problem, SolverConfig cfg) = 0;
    virtual ~Optimizer() = default;
};

#endif // OPTIMIZER_H
