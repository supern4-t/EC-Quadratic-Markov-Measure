#include "gauss_seidel_rb_kernel.h"
#include <cstdio>
#include <cuda_runtime.h>

#define BLOCK_SIZE_X 32
#define BLOCK_SIZE_Y 32
#define TPB 1024

// División techo.
static int iDivUp(int a, int b) {
    return ((a % b) != 0) ? (a / b + 1) : (a / b);
}

__global__ void GSRB_kernel(float* u_kp1_dev, int imageW, int imageH, int ban_RB) {
    long int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx > 0 && idx < imageW - 1 && idy > 0 && idy < imageH - 1) { // Margen de 1 pixel
        if ((idx + idy) % 2 == ban_RB) {                            // Red o Black
            long int idx_11 = (long int)idy * imageW + idx;
            long int idx_01 = (long int)(idy - 1) * imageW + idx;
            long int idx_10 = (long int)idy * imageW + idx - 1;
            long int idx_21 = (long int)(idy + 1) * imageW + idx;
            long int idx_12 = (long int)idy * imageW + idx + 1;
            u_kp1_dev[idx_11] = (u_kp1_dev[idx_01] + u_kp1_dev[idx_10] +
                u_kp1_dev[idx_21] + u_kp1_dev[idx_12]) / 4.0f;
        }
    }
}

static __global__ void mse_kernel(float* mse_dev, float* u_kp0_dev, float* u_kp1_dev, long int tam_imag) {
    const long int idx = threadIdx.x + blockDim.x * blockIdx.x;
    if (idx >= tam_imag) return;
    const int s_idx = threadIdx.x;

    float blockSum = 0.0f;
    __shared__ float s_difc[TPB];
    float dif = u_kp0_dev[idx] - u_kp1_dev[idx];
    s_difc[s_idx] = blockSum = dif * dif;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (s_idx < s) {
            s_difc[s_idx] = blockSum = blockSum + s_difc[s_idx + s];
        }
        __syncthreads();
    }
    if (s_idx == 0) {
        atomicAdd(mse_dev, blockSum);
    }
}

static __global__ void actualizar_kernel(float* u_kp0_dev, float* u_kp1_dev, long int tam_imag) {
    const long int idx = threadIdx.x + blockDim.x * blockIdx.x;
    if (idx >= tam_imag) return;

    u_kp0_dev[idx] = u_kp1_dev[idx];
}

void Laplace_GSRB_GPU(unsigned char* data, int MaxIter, float tol, const int imageW, const int imageH) {
    float* u_kp0 = reinterpret_cast<float*>(data);
    int k;
    float mse = 1e7f; // error cuadrático medio
    long int tam_imag = static_cast<long int>(imageW) * imageH;
    size_t size_imag_bytes = static_cast<size_t>(tam_imag) * sizeof(float);

    // Apuntadores a GPU
    float* u_kp0_dev, * u_kp1_dev;
    float* mse_dev;
    cudaMalloc((void**)&u_kp0_dev, size_imag_bytes);
    cudaMalloc((void**)&u_kp1_dev, size_imag_bytes);
    cudaMalloc((void**)&mse_dev, sizeof(float));

    // Copiar memoria host->device
    cudaMemcpy(u_kp0_dev, u_kp0, size_imag_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(u_kp1_dev, u_kp0_dev, size_imag_bytes, cudaMemcpyDeviceToDevice);

    // Configuración de hilos
    dim3 block2D(BLOCK_SIZE_X, BLOCK_SIZE_Y, 1);
    dim3 grid2D(iDivUp(imageW, BLOCK_SIZE_X), iDivUp(imageH, BLOCK_SIZE_Y), 1);
    int grid1D = iDivUp(tam_imag, TPB);

    // Método iterativo - Gauss Seidel Red&Black
    for (k = 0; k < MaxIter && mse > tol; k++) {
        // GSRB
        GSRB_kernel << <grid2D, block2D >> > (u_kp1_dev, imageW, imageH, 0);
        GSRB_kernel << <grid2D, block2D >> > (u_kp1_dev, imageW, imageH, 1);
        // Error cuadrático promedio
        cudaMemset(mse_dev, 0, sizeof(float));
        mse_kernel << <grid1D, TPB >> > (mse_dev, u_kp0_dev, u_kp1_dev, tam_imag);
        // Copiar mse device -> host
        cudaMemcpy(&mse, mse_dev, sizeof(float), cudaMemcpyDeviceToHost);
        mse /= static_cast<float>(tam_imag);
        if (k % 5000 == 0) {
            std::printf("\niter: %d, mse: %.10f", k, mse);
        }
        // actualizamos u_kp0
        actualizar_kernel << <grid1D, TPB >> > (u_kp0_dev, u_kp1_dev, tam_imag);
    }
    // Copiar memoria device->host
    cudaMemcpy(u_kp0, u_kp0_dev, size_imag_bytes, cudaMemcpyDeviceToHost);

    std::printf("\nNumero de Iteraciones: %d, mse: %e", k, mse);

    cudaFree(u_kp0_dev);
    cudaFree(u_kp1_dev);
    cudaFree(mse_dev);
}

__global__ void EC_GSRB_kernel(
    float* u_kp1_dev,
    const float* g_dev,
    float lambda,
    int neighborhood,
    int channels,
    int imageW,
    int imageH,
    int ban_RB)
{
    long int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx > 0 && idx < imageW - 1 && idy > 0 && idy < imageH - 1) {
        if ((idx + idy) % 2 == ban_RB) {
            for (int c = 0; c < channels; ++c) {
                long int c_idx = (idy * imageW + idx) * channels + c;
                float sum =
                    u_kp1_dev[((idy - 1) * imageW + idx) * channels + c] +
                    u_kp1_dev[((idy + 1) * imageW + idx) * channels + c] +
                    u_kp1_dev[(idy * imageW + (idx - 1)) * channels + c] +
                    u_kp1_dev[(idy * imageW + (idx + 1)) * channels + c];
                int count = 4;

                if (neighborhood == 8) {
                    sum +=
                        u_kp1_dev[((idy - 1) * imageW + (idx - 1)) * channels + c] +
                        u_kp1_dev[((idy - 1) * imageW + (idx + 1)) * channels + c] +
                        u_kp1_dev[((idy + 1) * imageW + (idx - 1)) * channels + c] +
                        u_kp1_dev[((idy + 1) * imageW + (idx + 1)) * channels + c];
                    count = 8;
                }

                u_kp1_dev[c_idx] = (g_dev[c_idx] + lambda * sum) / (1.0f + lambda * static_cast<float>(count));
            }
        }
    }
}

void EC_GSRB_GPU(
    unsigned char* f_data,
    const unsigned char* g_data,
    float lambda,
    int neighborhood,
    int channels,
    int MaxIter,
    float tol,
    bool stopWhenConverged,
    int imageW,
    int imageH,
    int blockX,
    int blockY,
    int* outIter,
    float* outMse)
{
    float* u_kp0 = reinterpret_cast<float*>(f_data);
    const float* g_host = reinterpret_cast<const float*>(g_data);
    int k = 0;
    float mse = 1e7f;
    long int tam_elem = static_cast<long int>(imageW) * imageH * channels;
    size_t size_bytes = static_cast<size_t>(tam_elem) * sizeof(float);

    float* u_kp0_dev = nullptr;
    float* u_kp1_dev = nullptr;
    float* g_dev = nullptr;
    float* mse_dev = nullptr;
    cudaMalloc((void**)&u_kp0_dev, size_bytes);
    cudaMalloc((void**)&u_kp1_dev, size_bytes);
    cudaMalloc((void**)&g_dev, size_bytes);
    cudaMalloc((void**)&mse_dev, sizeof(float));

    cudaMemcpy(u_kp0_dev, u_kp0, size_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(u_kp1_dev, u_kp0_dev, size_bytes, cudaMemcpyDeviceToDevice);
    cudaMemcpy(g_dev, g_host, size_bytes, cudaMemcpyHostToDevice);

    dim3 block2D(blockX > 0 ? blockX : BLOCK_SIZE_X, blockY > 0 ? blockY : BLOCK_SIZE_Y, 1);
    dim3 grid2D(iDivUp(imageW, block2D.x), iDivUp(imageH, block2D.y), 1);
    int grid1D = iDivUp(tam_elem, TPB);

    for (k = 0; k < MaxIter && (!stopWhenConverged || mse > tol); ++k) {
        EC_GSRB_kernel<<<grid2D, block2D>>>(u_kp1_dev, g_dev, lambda, neighborhood, channels, imageW, imageH, 0);
        EC_GSRB_kernel<<<grid2D, block2D>>>(u_kp1_dev, g_dev, lambda, neighborhood, channels, imageW, imageH, 1);

        cudaMemset(mse_dev, 0, sizeof(float));
        mse_kernel<<<grid1D, TPB>>>(mse_dev, u_kp0_dev, u_kp1_dev, tam_elem);
        cudaMemcpy(&mse, mse_dev, sizeof(float), cudaMemcpyDeviceToHost);
        mse /= static_cast<float>(tam_elem);

        if (k % 5000 == 0) {
            std::printf("\niter: %d, mse: %.10f", k, mse);
        }

        actualizar_kernel<<<grid1D, TPB>>>(u_kp0_dev, u_kp1_dev, tam_elem);
    }

    cudaMemcpy(u_kp0, u_kp0_dev, size_bytes, cudaMemcpyDeviceToHost);
    std::printf("\nNumero de Iteraciones: %d, mse: %e", k, mse);

    if (outIter) *outIter = k;
    if (outMse) *outMse = mse;

    cudaFree(u_kp0_dev);
    cudaFree(u_kp1_dev);
    cudaFree(g_dev);
    cudaFree(mse_dev);
}

bool queryCudaCapabilities(int& maxThreadsPerBlock) {
    int deviceCount = 0;
    if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount <= 0) {
        maxThreadsPerBlock = 0;
        return false;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        maxThreadsPerBlock = 0;
        return false;
    }
    maxThreadsPerBlock = prop.maxThreadsPerBlock;
    return true;
}