#ifndef TENSOR_H
#define TENSOR_H

#include <stdio.h>
#include <stdlib.h>

typedef struct Tensor
{
    double *data;
    int row, collumn, depth;
}Tensor;

#define T_SIZE sizeof(Tensor)

static inline int TENSOR_TensorSize(int row, int collumn, int depth);
static inline int TENSOR_Index(int c, int h, int w, int height, int width);
int TENSOR_Create(Tensor *tensor, int row, int collumn, int depth);
int TENSOR_Init(Tensor **tensor);
int TENSOR_Free(Tensor **tensor);

#endif