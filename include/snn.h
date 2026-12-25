#ifndef SNN_H
#define SNN_H

#include "tensor.h"

// [SUA] Bo khai bao SNN_Reset va SNN_Conv2d, chi giu 3 ham chinh: LIF, Conv1d, Maxpool2d
int SNN_MultiStepLIF(const Tensor *input, Tensor *spikes, Tensor *voltage,
                     double tau, double threshold, double reset);
int SNN_Conv1d(const Tensor *input, Tensor *output, const Tensor *kernel,
               const Tensor *bias, int stride, int padding, int groups);
// [SUA] Them const cho tham so input de dong nhat voi toan bo he thong (tensor.h, snn.h)
int SNN_Maxpool2d(const Tensor *input, Tensor *output,
                  int kernel_h, int kernel_w,
                  int stride_h, int stride_w,
                  int pad_h, int pad_w,
                  int dilation_h, int dilation_w);

#endif
