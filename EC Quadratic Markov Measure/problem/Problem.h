#ifndef PROBLEM_H
#define PROBLEM_H

#include <opencv2/core.hpp>

class Problem {
public:
    virtual double eval(int x, int y) = 0;
    virtual cv::Mat& getGrid() = 0;
    virtual void applyBoundaryConditions() = 0;
    virtual void promptUser() = 0;
    virtual void displayResult() = 0;
    virtual ~Problem() = default;
};

#endif // PROBLEM_H
