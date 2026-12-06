#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#include <opencv2/core.hpp>
#include "problem/Problem.h"
#include "shared/types.h"

class Optimizer {
public:
    virtual cv::Mat& run(cv::Mat& grid, Problem& problem, SolverConfig cfg) = 0;
    int lastIterations() const { return lastIterations_; }
    float lastMse() const { return lastMse_; }
    virtual ~Optimizer() = default;

protected:
    int lastIterations_ = 0;
    float lastMse_ = 0.0f;
};

#endif // OPTIMIZER_H
