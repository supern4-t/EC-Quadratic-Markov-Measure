#ifndef JACOBI_KERNEL__H
#define JACOBI_KERNEL__H

void Laplace_Jacobi_GPU(unsigned char* data, int MaxIter, float tol, const int imageW, const int imageH);

#endif // JACOBI_KERNEL__H