#ifndef PROBLEM_EC_QUADRATIC_MARKOV_H
#define PROBLEM_EC_QUADRATIC_MARKOV_H

#include <opencv2/core.hpp>
#include "problem/Problem.h"

class ECQuadraticMarkov : public Problem {
public:
    double eval(int x, int y) override;
    cv::Mat& getGrid() override;
    void applyBoundaryConditions() override;
    void promptUser() override;
    void displayResult() override;

private:
    float lambda_ = 0.0f;
    cv::Mat noisy_image_;
};

#endif // PROBLEM_EC_QUADRATIC_MARKOV_H
