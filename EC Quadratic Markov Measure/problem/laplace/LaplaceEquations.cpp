#include "problem/laplace/LaplaceEquations.h"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <memory>
#include <opencv2/opencv.hpp>

#include "problem/ProblemRegistry.h"
#include "shared/types.h"

namespace {

int clampSpan(int total_len, float pct) {
    if (pct < 0.0f) pct = 0.0f;
    if (pct > 100.0f) pct = 100.0f;
    return static_cast<int>((pct / 100.0f) * static_cast<float>(total_len));
}

void computeHorizontalSpan(int total_w, float pct, bool centered, bool align_right,
    int& start_x, int& end_x) {
    int span = clampSpan(total_w, pct);
    if (centered) {
        int half = span / 2;
        int center = total_w / 2;
        start_x = std::max(0, center - half);
        end_x = std::min(total_w, center + half);
    } else if (align_right) {
        start_x = std::max(0, total_w - span);
        end_x = total_w;
    } else {
        start_x = 0;
        end_x = std::min(total_w, span);
    }
}

void computeVerticalSpan(int total_h, float pct, bool centered, bool align_bottom,
    int& start_y, int& end_y) {
    int span = clampSpan(total_h, pct);
    if (centered) {
        int half = span / 2;
        int center = total_h / 2;
        start_y = std::max(0, center - half);
        end_y = std::min(total_h, center + half);
    } else if (align_bottom) {
        start_y = std::max(0, total_h - span);
        end_y = total_h;
    } else {
        start_y = 0;
        end_y = std::min(total_h, span);
    }
}

void onMouseClick(int event, int x, int y, int /*flags*/, void* userdata) {
    if (event != cv::EVENT_LBUTTONDOWN) {
        return;
    }
    const cv::Mat* temp_map = static_cast<const cv::Mat*>(userdata);
    if (!temp_map || temp_map->empty()) {
        return;
    }
    if (x >= 0 && x < temp_map->cols && y >= 0 && y < temp_map->rows) {
        float temp_c = temp_map->at<float>(y, x);
        std::cout << "Click en (x=" << x << ", y=" << y << "): "
                  << temp_c << " °C\n";
    }
}

const bool registered = []() {
    ProblemRegistry::instance().registerFactory(
        ProblemType::LaplaceEquations,
        []() { return std::make_unique<LaplaceEquations>(); });
    return true;
}();

} // namespace

LaplaceEquations::LaplaceEquations(int imageW, int imageH)
    : imageW_(imageW), imageH_(imageH) {
    heatmap_ = cv::Mat::zeros(imageH_, imageW_, CV_32FC1);
}

double LaplaceEquations::eval(int x, int y, int /*c*/) {
    const float* row_up   = heatmap_.ptr<float>(y - 1);
    const float* row_curr = heatmap_.ptr<float>(y);
    const float* row_down = heatmap_.ptr<float>(y + 1);
    return static_cast<double>(
        row_up[x] + row_curr[x - 1] + row_down[x] + row_curr[x + 1]) / 4.0;
}

cv::Mat& LaplaceEquations::getGrid() {
    return heatmap_;
}

void LaplaceEquations::promptUser() {
    std::cout << "Introduce 9 valores [temp1(C) ancho1(%) temp2(C) alto2(%) "
              << "temp3(C) ancho3(%) temp4(C) alto4(%) centrado (true/false)]:\n";
    if (!(std::cin >> temp_1_ >> width_pct_1_
                   >> temp_2_ >> height_pct_2_
                   >> temp_3_ >> width_pct_3_
                   >> temp_4_ >> height_pct_4_
                   >> std::boolalpha >> centered_)) {
        std::cin.clear();
        std::cin >> centered_;
    }
}

void LaplaceEquations::applyBoundaryConditions() {
    float* data_float = reinterpret_cast<float*>(heatmap_.data);
    std::memset(data_float, 0, static_cast<size_t>(imageW_) * imageH_ * sizeof(float));

    int ini_x1, fin_x1, ini_x3, fin_x3;
    int ini_y2, fin_y2, ini_y4, fin_y4;

    computeHorizontalSpan(imageW_, width_pct_1_, centered_, false, ini_x1, fin_x1);
    computeVerticalSpan(imageH_, height_pct_2_, centered_, true, ini_y2, fin_y2);
    computeHorizontalSpan(imageW_, width_pct_3_, centered_, true, ini_x3, fin_x3);
    computeVerticalSpan(imageH_, height_pct_4_, centered_, false, ini_y4, fin_y4);

    long int bottom_row_offset = static_cast<long int>(imageH_ - 1) * imageW_;

    // 1: Top edge (i = 0)
    for (int j = ini_x1; j < fin_x1; j++) {
        data_float[j] = temp_1_;
    }

    // 2: Right edge (j = imageW_ - 1)
    for (int i = ini_y2; i < fin_y2; i++) {
        long int row_offset = static_cast<long int>(i) * imageW_;
        data_float[row_offset + (imageW_ - 1)] = temp_2_;
    }

    // 3: Bottom edge (i = imageH_ - 1)
    for (int j = ini_x3; j < fin_x3; j++) {
        data_float[bottom_row_offset + j] = temp_3_;
    }

    // 4: Left edge (j = 0)
    for (int i = ini_y4; i < fin_y4; i++) {
        long int row_offset = static_cast<long int>(i) * imageW_;
        data_float[row_offset] = temp_4_;
    }
}

void LaplaceEquations::displayResult() {
    cv::Mat I_Temp = heatmap_.clone();
    cv::Mat I_Norm, I_Gray, I_RGB;

    cv::normalize(heatmap_, I_Norm, 1.0, 0.0, cv::NORM_MINMAX);
    I_Norm.convertTo(I_Gray, CV_8UC1, 255, 0);
    cv::applyColorMap(I_Gray, I_RGB, cv::COLORMAP_HOT);

    cv::namedWindow("Malla 2D", cv::WINDOW_GUI_NORMAL);
    cv::namedWindow("Malla 2D COLORMAP_HOT", cv::WINDOW_GUI_NORMAL);
    cv::setMouseCallback("Malla 2D", onMouseClick, &I_Temp);
    cv::setMouseCallback("Malla 2D COLORMAP_HOT", onMouseClick, &I_Temp);
    cv::imshow("Malla 2D", I_Gray);
    cv::imshow("Malla 2D COLORMAP_HOT", I_RGB);
    cv::waitKey(0);
}
