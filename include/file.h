#ifndef FILE_H
#define FILE_H

#include "tensor.h"

int FILE_ReadTensor(Tensor *tensor, const char *path);
int FILE_WriteTensor(const Tensor *tensor, const char *path);

#endif
