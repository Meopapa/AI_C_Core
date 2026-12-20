#ifndef SNN_H
#define SNN_H

#include "tensor.h"

int SNN_Reset(Tensor *voltage, double reset);
int SNN_MultiStepLIF(const Tensor *input, Tensor *spikes, Tensor *voltage,
                     double tau, double threshold, double reset);
int SNN_Conv2d(const Tensor *input, Tensor *output, const Tensor *kernel,
               const Tensor *bias, int stride_h, int stride_w,
               int pad_h, int pad_w, int groups);
int SNN_Conv1d(const Tensor *input, Tensor *output, const Tensor *kernel,
               const Tensor *bias, int stride, int padding, int groups);
int SNN_Maxpool2d(Tensor* input, Tensor* output, int kernel_h, int kernel_w, 
                  int stride_h, int stride_w, int pad_h, int pad_w, int dilation_h, int dilation_w);
#endif