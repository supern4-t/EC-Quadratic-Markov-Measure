#ifndef GAUSS_SEIDEL_RB_KERNEL__H
#define GAUSS_SEIDEL_RB_KERNEL__H

void Laplace_GSRB_GPU(unsigned char* data, int MaxIter, float tol, const int imageW, const int imageH);

#endif // GAUSS_SEIDEL_RB_KERNEL__H
