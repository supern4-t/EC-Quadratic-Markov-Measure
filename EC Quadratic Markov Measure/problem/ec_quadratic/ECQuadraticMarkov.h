#ifndef PROBLEM_EC_QUADRATIC_MARKOV_H
#define PROBLEM_EC_QUADRATIC_MARKOV_H

#include <string>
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
    float lambda_ = 1.0f;
    int neighborhood_ = 4; // 4-vecindad (rho = 1) or 8-vecindad (rho = sqrt(2))
    std::string image_path_;
    cv::Mat noisy_image_;    // g (observed noisy image, CV_32FC1)
    cv::Mat denoised_image_; // f (working smoothed image, CV_32FC1)
};

#endif // PROBLEM_EC_QUADRATIC_MARKOV_H
