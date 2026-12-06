#ifndef GAUSS_SEIDEL_RB_KERNEL__H
#define GAUSS_SEIDEL_RB_KERNEL__H

void Laplace_GSRB_GPU(unsigned char* data, int MaxIter, float tol, const int imageW, const int imageH);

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
    float* outMse);

bool queryCudaCapabilities(int& maxThreadsPerBlock);

#endif // GAUSS_SEIDEL_RB_KERNEL__H
