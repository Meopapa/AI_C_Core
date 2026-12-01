#ifndef TENSOR_H
#define TENSOR_H

#include <stddef.h>

typedef struct Tensor
{
    double *data;
    int *shape;
    int ndim;
} Tensor;

#define T_SIZE sizeof(Tensor)

size_t TENSOR_TensorSize(const Tensor *tensor);
size_t TENSOR_Index(const Tensor *tensor, const int *indices);
int TENSOR_Create(Tensor **tensor, int ndim, const int *shape);
int TENSOR_Init(Tensor **tensor);
int TENSOR_Free(Tensor **tensor);
double TENSOR_ScalarMul(const Tensor *tensor_1, const Tensor *tensor_2);
int TENSOR_MatMul(Tensor *A, Tensor *B, Tensor *C);
int TENSOR_Add(Tensor *tensor_1, const Tensor *tensor_2);
Tensor *TENSOR_Sub(const Tensor *tensor_1, const Tensor *tensor_2);
int TENSOR_Unsqueeze(Tensor *tensor, int dim);
int TENSOR_Transpose(Tensor *tensor, const int *permutation, int ndim);
int TENSOR_Reshape(Tensor *tensor, int ndim, const int *new_shape);
int TENSOR_Mul(double num, Tensor *tensor);
int TENSOR_Padding(Tensor *tensor, int pad_row, int pad_column, int pad_depth);
int TENSOR_conv2d(const Tensor *input, Tensor *output, const Tensor *kernel,
                  const Tensor *bias, int stride_h, int stride_w,
                  int pad_h, int pad_w, int groups);
int TENSOR_Linear(const Tensor *input, Tensor *output, const Tensor *weight,
                  const Tensor *bias);
int TENSOR_Gather(const Tensor *input, Tensor *output, const int *indices,
                  int index_count, int dim);

#endif
