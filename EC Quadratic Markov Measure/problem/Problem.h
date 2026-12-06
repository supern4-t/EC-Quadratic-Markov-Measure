#ifndef PROBLEM_H
#define PROBLEM_H

#include <string>
#include <opencv2/core.hpp>
#include "shared/types.h"

class Problem {
public:
    virtual ProblemType type() const = 0;
    virtual int channels() const { return 1; }
    virtual double eval(int x, int y, int c) = 0;
    virtual cv::Mat& getGrid() = 0;
    virtual void applyBoundaryConditions() = 0;
    virtual void promptUser() = 0;
    virtual void displayResult() = 0;
    virtual void saveResult(const std::string& /*path*/) {}
    virtual ~Problem() = default;
};

#endif // PROBLEM_H
