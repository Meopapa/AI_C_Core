#ifndef ACTIVATION_H
#define ACTIVATION_H

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <assert.h>
#include "D:\AI_C\lib\tensor.h"

int TENSOR_Sigmoid(Tensor *t);
int TENSOR_Softmax(Tensor *t, int dim, int method);
int TENSOR_ReLU(Tensor *t);
int TENSOR_GELU(Tensor *t);
int TENSOR_Tanh(Tensor *t);
int TENSOR_Swish(Tensor *t);
int TENSOR_HardSigmoid(Tensor *t);
int TENSOR_HardSwish(Tensor *t);
int TENSOR_LeakyReLU(Tensor *t, double alpha);
int TENSOR_BiasNorm(Tensor *x, Tensor *bias, double log_scale);
int TENSOR_Swoosh(Tensor *t, char type);

#endif 