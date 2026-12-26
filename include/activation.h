#ifndef ACTIVATION_H
#define ACTIVATION_H

#include "tensor.h"

int TENSOR_Sigmoid(Tensor *tensor);
int TENSOR_Softmax(Tensor *tensor, int dim, int method);
int TENSOR_ReLU(Tensor *tensor);
int TENSOR_GELU(Tensor *tensor);
int TENSOR_Tanh(Tensor *tensor);
int TENSOR_Swish(Tensor *tensor);
int TENSOR_HardSigmoid(Tensor *tensor);
int TENSOR_HardSwish(Tensor *tensor);
int TENSOR_LeakyReLU(Tensor *tensor, double alpha);
int TENSOR_BiasNorm(Tensor *tensor, const Tensor *bias, double log_scale);
int TENSOR_Swoosh(Tensor *tensor, char type);
int TENSOR_BatchNorm(Tensor *tensor,
                     const Tensor *weight,
                     const Tensor *bias,
                     const Tensor *running_mean,
                     const Tensor *running_var,
                     double eps);

#endif
