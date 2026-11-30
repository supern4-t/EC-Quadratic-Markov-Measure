#include "jacobi_kernel.h"
#include <cstdio>
#include <cuda_runtime.h>

#define BLOCK_SIZE_X 32
#define BLOCK_SIZE_Y 32
#define TPB 1024

// División techo.
static int iDivUp(int a, int b) {
    return ((a % b) != 0) ? (a / b + 1) : (a / b);
}

__global__ void Jacobi_kernel(float* u_kp0_dev, float* u_kp1_dev, int imageW, int imageH) {
    long int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx > 0 && idx < imageW - 1 && idy > 0 && idy < imageH - 1) { // Vamos a procesar dejando un margen de 1 pixel
        long int idx_11 = (long int)idy * imageW + idx;
        long int idx_01 = (long int)(idy - 1) * imageW + idx;
        long int idx_10 = (long int)idy * imageW + idx - 1;
        long int idx_21 = (long int)(idy + 1) * imageW + idx;
        long int idx_12 = (long int)idy * imageW + idx + 1;
        u_kp1_dev[idx_11] = (u_kp0_dev[idx_01] + u_kp0_dev[idx_10] + u_kp0_dev[idx_21] + u_kp0_dev[idx_12]) / 4.0f;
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

void Laplace_Jacobi_GPU(unsigned char* data, int MaxIter, float tol, const int imageW, const int imageH) {
    float* u_kp0 = reinterpret_cast<float*>(data);
    //float* u_kp1;
    int k;
    float mse = 1e7; // error cuadrático medio
    long int tam_imag = imageW * imageH;
    size_t size_imag_bytes = tam_imag * sizeof(float);
    //u_kp1 = (float*)malloc(size_imag_bytes);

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

    // Método iterativo - Jacobi
    for (k = 0; k < MaxIter && mse > tol; k++) {
        // Jacobi
        Jacobi_kernel << <grid2D, block2D >> > (u_kp0_dev, u_kp1_dev, imageW, imageH);
        // Error cuadrático promedio
        cudaMemset(mse_dev, 0, sizeof(float));
        mse_kernel << <grid1D, TPB >> > (mse_dev, u_kp0_dev, u_kp1_dev, tam_imag);
        // Copiar mse device -> host
        cudaMemcpy(&mse, mse_dev, sizeof(float), cudaMemcpyDeviceToHost);
        mse /= tam_imag;
        if (k % 5000 == 0) {
            printf("\niter: %d, mse: %.10f", k, mse);
        }
        // actualizamos u_kp0
        actualizar_kernel << <grid1D, TPB >> > (u_kp0_dev, u_kp1_dev, tam_imag);
    }
    // Copiar memoria device->host
    cudaMemcpy(u_kp0, u_kp0_dev, size_imag_bytes, cudaMemcpyDeviceToHost);

    printf("\nNumero de Iteraciones: %d, mse: %e", k, mse);

    cudaFree(u_kp0_dev);
    cudaFree(u_kp1_dev);
    cudaFree(mse_dev);
}