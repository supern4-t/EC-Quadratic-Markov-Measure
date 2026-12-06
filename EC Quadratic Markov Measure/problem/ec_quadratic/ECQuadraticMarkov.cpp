#include "problem/ec_quadratic/ECQuadraticMarkov.h"

#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <opencv2/opencv.hpp>

#include "problem/ProblemRegistry.h"
#include "shared/types.h"

namespace {

const bool registered = []() {
    ProblemRegistry::instance().registerFactory(
        ProblemType::ECQuadraticMarkov,
        []() { return std::make_unique<ECQuadraticMarkov>(); });
    return true;
}();

} // namespace

double ECQuadraticMarkov::eval(int x, int y, int c) {
    const int W = denoised_image_.cols;
    const int H = denoised_image_.rows;
    const int C = denoised_image_.channels();

    const float g_val = noisy_image_.ptr<float>(y)[x * C + c];

    double sum = 0.0;
    int count = 0;

    // 4-vecindad (rho = 1): cardinal neighbors
    static constexpr int dx4[4] = { 0,  0, -1, 1 };
    static constexpr int dy4[4] = { -1, 1,  0, 0 };

    for (int k = 0; k < 4; ++k) {
        int nx = x + dx4[k];
        int ny = y + dy4[k];
        if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
            sum += static_cast<double>(denoised_image_.ptr<float>(ny)[nx * C + c]);
            ++count;
        }
    }

    // 8-vecindad (rho = sqrt(2)): add diagonal neighbors
    if (neighborhood_ == 8) {
        static constexpr int dx8[4] = { -1,  1, -1, 1 };
        static constexpr int dy8[4] = { -1, -1,  1, 1 };
        for (int k = 0; k < 4; ++k) {
            int nx = x + dx8[k];
            int ny = y + dy8[k];
            if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
                sum += static_cast<double>(denoised_image_.ptr<float>(ny)[nx * C + c]);
                ++count;
            }
        }
    }

    const double lam = static_cast<double>(lambda_);
    return (static_cast<double>(g_val) + lam * sum) / (1.0 + lam * static_cast<double>(count));
}

cv::Mat& ECQuadraticMarkov::getGrid() {
    return denoised_image_;
}

void ECQuadraticMarkov::loadImage() {
    cv::Mat loaded = cv::imread(image_path_, cv::IMREAD_COLOR);
    if (loaded.empty()) {
        throw std::runtime_error("No se pudo cargar la imagen: " + image_path_);
    }
    loaded.convertTo(noisy_image_, CV_32FC3);
}

void ECQuadraticMarkov::configure(const std::string& inputPath, float lambda, int neighborhood) {
    image_path_ = inputPath;
    lambda_ = lambda;
    neighborhood_ = neighborhood;

    if (lambda_ < 0.0f) {
        throw std::runtime_error("lambda debe ser >= 0.");
    }
    if (neighborhood_ != 4 && neighborhood_ != 8) {
        throw std::runtime_error("La vecindad debe ser 4 (rho=1) u 8 (rho=sqrt(2)).");
    }
    loadImage();
}

void ECQuadraticMarkov::promptUser() {
    std::cout << "Introduce la ruta de la imagen de entrada (con ruido):\n";
    std::getline(std::cin >> std::ws, image_path_);
    loadImage();

    std::cout << "Introduce lambda (peso de suavizado, ej. 1.0) y vecindad (4 u 8):\n";
    if (!(std::cin >> lambda_ >> neighborhood_)) {
        std::cin.clear();
        std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
        throw std::runtime_error("Parametros invalidos para lambda o vecindad.");
    }

    if (lambda_ < 0.0f) {
        throw std::runtime_error("lambda debe ser >= 0.");
    }
    if (neighborhood_ != 4 && neighborhood_ != 8) {
        throw std::runtime_error("La vecindad debe ser 4 (rho=1) u 8 (rho=sqrt(2)).");
    }
}

void ECQuadraticMarkov::applyBoundaryConditions() {
    if (noisy_image_.empty()) {
        throw std::runtime_error("No hay imagen cargada para inicializar.");
    }
    // f^(0) = g
    denoised_image_ = noisy_image_.clone();
}

void ECQuadraticMarkov::saveResult(const std::string& path) {
    cv::Mat denoised_u8;
    denoised_image_.convertTo(denoised_u8, CV_8UC3);
    if (!cv::imwrite(path, denoised_u8)) {
        throw std::runtime_error("No se pudo guardar la imagen en: " + path);
    }
}

void ECQuadraticMarkov::displayResult() {
    cv::Mat noisy_u8, denoised_u8;
    noisy_image_.convertTo(noisy_u8, CV_8UC3);
    denoised_image_.convertTo(denoised_u8, CV_8UC3);

    cv::imwrite("denoised_output.png", denoised_u8);
    std::cout << "\nImagen suavizada guardada en denoised_output.png\n";

    cv::namedWindow("Imagen Original (g)", cv::WINDOW_GUI_NORMAL);
    cv::namedWindow("Imagen Suavizada (f)", cv::WINDOW_GUI_NORMAL);
    cv::imshow("Imagen Original (g)", noisy_u8);
    cv::imshow("Imagen Suavizada (f)", denoised_u8);
    cv::waitKey(0);
}
