#include "file.h"

#include <stdio.h>

int FILE_ReadTensor(Tensor *tensor, const char *path)
{
    if (!tensor || !tensor->data || !path) return 0;
    size_t size = TENSOR_TensorSize(tensor);
    if (!size) return 0;

    FILE *file = fopen(path, "rb");
    if (!file) return 0;

    int success = fread(tensor->data, sizeof(*tensor->data), size, file) == size;
    if (success && fgetc(file) != EOF) success = 0;
    if (ferror(file)) success = 0;
    if (fclose(file) != 0) success = 0;
    return success;
}

int FILE_WriteTensor(const Tensor *tensor, const char *path)
{
    if (!tensor || !tensor->data || !path) return 0;
    size_t size = TENSOR_TensorSize(tensor);
    if (!size) return 0;

    FILE *file = fopen(path, "wb");
    if (!file) return 0;

    int success = fwrite(tensor->data, sizeof(*tensor->data), size, file) == size;
    if (fclose(file) != 0) success = 0;
    return success;
}
