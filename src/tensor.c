#include "D:\AI\lib\tensor.h"

// Create tensor
static inline int TENSOR_TensorSize(int row, int collumn, int depth)
{
    return row * collumn * depth;
}

int TENSOR_Create(Tensor *tensor, int row, int collumn, int depth)
{
    if(tensor == NULL || !(row*row + collumn*collumn + depth*depth)) return 0;

    tensor = malloc(T_SIZE);
    tensor->data = malloc(TENSOR_TensorSize_Location(row, collumn, depth));
    tensor->row = row;
    tensor->collumn = collumn;
    tensor->depth = depth;

    return 1;
}

int TENSOR_Init(Tensor **tensor)
{
    if(tensor == NULL || *tensor == NULL) return 0;

    for(int i = 0; i < TENSOR_TensorSize_Location((*tensor)->row, (*tensor)->collumn, (*tensor)->depth); i++)
        (*tensor)->data[i] = 0.0;
    
    return 1;
}

int TENSOR_Free(Tensor **tensor)
{
    free((*tensor)->data);
    free(tensor);

    return 1;
}

// Location
static inline int TENSOR_Index(int c, int h, int w, int height, int width) 
{
    return (c * height * width) + (h * width) + w;
}

// Operation
double TENSOR_MulConv(Tensor *tensor_1, Tensor *tensor_2)
{
    if(tensor_1 == NULL || tensor_2 == NULL) return 0.0;

    double sum;
    
    sum = 0.0;
    for(int i = 0; i < TENSOR_TensorSize_Location(tensor_1->row, tensor_1->collumn, tensor_1->depth); i++)
        sum += tensor_1->data[i] * tensor_2->data[i];

    return sum;
}