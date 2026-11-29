#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>

// OpenCV
#include <opencv2/opencv.hpp>

const int imageW = 1024;
const int imageH = 1024;

// 8 boundary parameters + `centered` flag:
// (temp_1 °C, width_pct_1 along top edge),
// (temp_2 °C, height_pct_2 along right edge),
// (temp_3 °C, width_pct_3 along bottom edge),
// (temp_4 °C, height_pct_4 along left edge),
// centered: true -> centered spans, false -> cornered spans
void condicionesIniciales(unsigned char* data,
    float temp_1, float width_pct_1,
    float temp_2, float height_pct_2,
    float temp_3, float width_pct_3,
    float temp_4, float height_pct_4,
    bool centered);
void Laplace_Jacobi(unsigned char* data, int MaxIter, float tol);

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
        }
        else if (align_right) {
            start_x = std::max(0, total_w - span);
            end_x = total_w;
        }
        else {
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
        }
        else if (align_bottom) {
            start_y = std::max(0, total_h - span);
            end_y = total_h;
        }
        else {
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
}  // namespace

int main(void) {
    std::chrono::high_resolution_clock::time_point t_ini, t_fin;
    std::chrono::duration<double> proc_time;

    // 8 boundary condition parameters: (temp in °C, percentage span)
    float temp_1 = 200.0f, width_pct_1 = 50.0f;
    float temp_2 = 200.0f, height_pct_2 = 50.0f;
    float temp_3 = 200.0f, width_pct_3 = 50.0f;
    float temp_4 = 200.0f, height_pct_4 = 50.0f;
    bool centered = true;

    std::cout << "Introduce 9 valores [temp1(C) ancho1(%) temp2(C) alto2(%) "
        "temp3(C) ancho3(%) temp4(C) alto4(%) centrado (true/false)]:\n";
    if (!(std::cin >> temp_1 >> width_pct_1
        >> temp_2 >> height_pct_2
        >> temp_3 >> width_pct_3
        >> temp_4 >> height_pct_4
        >> std::boolalpha >> centered)) {
        std::cin.clear();
        std::cin >> centered;
    }

    int MaxIter = 50000;   // Máximo de Iteraciones del método de Jacobi
    float tol = 1e-6f;     // Tolerancia

    // Crear la imagen o malla 2D con condiciones iniciales de temperatura (°C)
    cv::Mat I, I_Temp, I_Gray, I_RGB;
    I = cv::Mat::zeros(imageH, imageW, CV_32FC1);
    I_Gray.create(imageH, imageW, CV_8UC1);
    I_RGB.create(imageH, imageW, CV_8UC3);

    // Condiciones iniciales
    condicionesIniciales(I.data,
        temp_1, width_pct_1,
        temp_2, height_pct_2,
        temp_3, width_pct_3,
        temp_4, height_pct_4,
        centered);

    // Resolviendo Ec. de Laplace
    t_ini = std::chrono::high_resolution_clock::now();
    Laplace_Jacobi(I.data, MaxIter, tol);
    t_fin = std::chrono::high_resolution_clock::now();
    proc_time = std::chrono::duration_cast<std::chrono::duration<double>>(t_fin - t_ini);
    std::printf("\nTiempo de procesamiento: %lf segundos.\n", proc_time.count());

    // Conservar temperaturas reales en °C antes de normalizar para visualización
    I_Temp = I.clone();

    // Mostrar resultados
    cv::normalize(I, I, 1.0, 0.0, cv::NORM_MINMAX);
    I.convertTo(I_Gray, CV_8UC1, 255, 0);
    cv::applyColorMap(I_Gray, I_RGB, cv::COLORMAP_HOT);

    cv::namedWindow("Malla 2D", cv::WINDOW_GUI_NORMAL);
    cv::namedWindow("Malla 2D COLORMAP_HOT", cv::WINDOW_GUI_NORMAL);
    cv::setMouseCallback("Malla 2D", onMouseClick, &I_Temp);
    cv::setMouseCallback("Malla 2D COLORMAP_HOT", onMouseClick, &I_Temp);
    cv::imshow("Malla 2D", I_Gray);
    cv::imshow("Malla 2D COLORMAP_HOT", I_RGB);
    cv::waitKey(0);

    // Liberar memoria
    I.release();
    I_Gray.release();
    I_RGB.release();

    return 0;
}

void condicionesIniciales(unsigned char* data,
    float temp_1, float width_pct_1,
    float temp_2, float height_pct_2,
    float temp_3, float width_pct_3,
    float temp_4, float height_pct_4,
    bool centered) {
    float* data_float = reinterpret_cast<float*>(data);
    std::memset(data_float, 0, static_cast<size_t>(imageW) * imageH * sizeof(float));

    int ini_x1, fin_x1, ini_x3, fin_x3;
    int ini_y2, fin_y2, ini_y4, fin_y4;

    computeHorizontalSpan(imageW, width_pct_1, centered, false, ini_x1, fin_x1);  // Top: left-aligned when cornered
    computeVerticalSpan(imageH, height_pct_2, centered, true, ini_y2, fin_y2);     // Right: bottom-aligned when cornered
    computeHorizontalSpan(imageW, width_pct_3, centered, true, ini_x3, fin_x3);   // Bottom: right-aligned when cornered
    computeVerticalSpan(imageH, height_pct_4, centered, false, ini_y4, fin_y4);    // Left: top-aligned when cornered

    long int bottom_row_offset = static_cast<long int>(imageH - 1) * imageW;

    // 1: Top edge (i = 0)
    for (int j = ini_x1; j < fin_x1; j++) {
        data_float[j] = temp_1;
    }

    // 2: Right edge (j = imageW - 1)
    for (int i = ini_y2; i < fin_y2; i++) {
        long int row_offset = static_cast<long int>(i) * imageW;
        data_float[row_offset + (imageW - 1)] = temp_2;
    }

    // 3: Bottom edge (i = imageH - 1)
    for (int j = ini_x3; j < fin_x3; j++) {
        data_float[bottom_row_offset + j] = temp_3;
    }

    // 4: Left edge (j = 0)
    for (int i = ini_y4; i < fin_y4; i++) {
        long int row_offset = static_cast<long int>(i) * imageW;
        data_float[row_offset] = temp_4;
    }
}

void Laplace_Jacobi(unsigned char* data, int MaxIter, float tol) {
    float* u_kp0 = reinterpret_cast<float*>(data);
    float* u_kp1;
    int k;
    float mse = 1e7f;  // error cuadrático medio
    long int tam_imag = static_cast<long int>(imageW) * imageH;
    size_t size_imag_bytes = static_cast<size_t>(tam_imag) * sizeof(float);
    u_kp1 = static_cast<float*>(std::malloc(size_imag_bytes));
    std::memset(u_kp1, 0, size_imag_bytes);

    for (k = 0; k < MaxIter && mse > tol; k++) {
        mse = 0.0f;
        for (int i = 1; i < imageH - 1; i++) {  // Vamos a procesar dejando un margen de 1 pixel
            for (int j = 1; j < imageW - 1; j++) {
                long int idx_11 = static_cast<long int>(i) * imageW + j;
                long int idx_01 = static_cast<long int>(i - 1) * imageW + j;
                long int idx_10 = static_cast<long int>(i) * imageW + j - 1;
                long int idx_21 = static_cast<long int>(i + 1) * imageW + j;
                long int idx_12 = static_cast<long int>(i) * imageW + j + 1;
                u_kp1[idx_11] = (u_kp0[idx_01] + u_kp0[idx_10] + u_kp0[idx_21] + u_kp0[idx_12]) / 4.0f;

                float resta = u_kp1[idx_11] - u_kp0[idx_11];
                mse += resta * resta;
            }
        }
        mse /= static_cast<float>(tam_imag);
        if (k % 5000 == 0) {
            std::printf("\niter: %d, mse: %.10f", k, mse);
        }
        // Actualizamos u_kp0
        for (int i = 1; i < imageH - 1; i++) {
            for (int j = 1; j < imageW - 1; j++) {
                long int idx_11 = static_cast<long int>(i) * imageW + j;
                u_kp0[idx_11] = u_kp1[idx_11];
            }
        }
    }
    std::printf("\nNúmero de Iteraciones: %d, mse: %e", k, mse);
    std::free(u_kp1);
}