#include "D:\AI_C\lib\tensor.h"

// Create tensor
int TENSOR_Create(Tensor **tensor, int row, int collumn, int depth)
{
    if(tensor == NULL || !(row * row + collumn * collumn + depth * depth)) return 0;

    // Cấp phát struct Tensor
    *tensor = (Tensor *)malloc(T_SIZE);
    if (*tensor == NULL) return 0;
    
    (*tensor)->row = row;
    (*tensor)->collumn = collumn;
    (*tensor)->depth = depth;
    
    // Cấp phát mảng data 1D
    (*tensor)->data = (double *)malloc(TENSOR_TensorSize(*tensor) * sizeof(double));
    if ((*tensor)->data == NULL) {
        free(*tensor); // Chống rò rỉ nếu malloc thứ 2 thất bại
        *tensor = NULL;
        return 0;
    }
    return 1;
}

int TENSOR_Init(Tensor **tensor)
{
    if(tensor == NULL || *tensor == NULL) return 0;

    for(int i = 0; i < TENSOR_TensorSize(*tensor); i++)
        (*tensor)->data[i] = 0.0;
    
    return 1;
}

int TENSOR_Free(Tensor **tensor)
{
    if (tensor == NULL || *tensor == NULL) return 0;
    
    free((*tensor)->data); // Giải phóng mảng trước
    free(*tensor);         // Giải phóng struct sau
    *tensor = NULL;        // Tránh lỗi Use-After-Free
    return 1;
}

// Location
int TENSOR_Index(int r, int c, int d, Tensor *tensor) 
{
    return (d * tensor->row * tensor->collumn) + (r * tensor->collumn) + c;
}

int TENSOR_TensorSize(Tensor *tensor)
{
    return tensor->row * tensor->collumn * tensor->depth;
}

// Operation
double TENSOR_ScalarMul(Tensor *tensor_1, Tensor *tensor_2)
{
    if(tensor_1 == NULL || tensor_2 == NULL) return 0.0;
    if(TENSOR_TensorSize(tensor_1) != TENSOR_TensorSize(tensor_2)) return 0.0;
    if(tensor_1->row != tensor_2->row || tensor_1->collumn != tensor_2->collumn || tensor_1->depth != tensor_2->depth) return 0.0;

    double sum;
    
    sum = 0.0;
    for(int i = 0; i < TENSOR_TensorSize(tensor_1); i++)
        sum += tensor_1->data[i] * tensor_2->data[i];

    return sum;
}

Tensor *TENSOR_Matmul(Tensor *tensor_1, Tensor *tensor_2)
{
    if(tensor_1 == NULL || tensor_2 == NULL) return NULL;
    if(tensor_1->collumn != tensor_2->row || tensor_1->depth != tensor_2->depth) return NULL;

    Tensor *t = NULL;
    double num = 0.0;

    if (!TENSOR_Create(&t, tensor_1->row, tensor_2->collumn, tensor_1->depth)) return NULL;
    TENSOR_Init(&t);

    for(int m = 0; m < tensor_1->depth; m++)
    {
        for(int i = 0; i < tensor_1->row; i++)
        {
            for(int k = 0; k < tensor_2->row; k++)
            {
                num = tensor_1->data[TENSOR_Index(i,k,m,tensor_1)];
                for(int j = 0; j < tensor_2->collumn; j++)
                {
                    t->data[TENSOR_Index(i,j,m,t)] += num * tensor_2->data[TENSOR_Index(k,j,m,tensor_2)];
                }
            }
        }
    }

    return t;
}

Tensor *TENSOR_Add(Tensor *tensor_1, Tensor *tensor_2)
{
    if(tensor_1 == NULL || tensor_2 == NULL) return NULL;
    if(tensor_1->row != tensor_2->row || tensor_1->collumn != tensor_2->collumn || tensor_1->depth != tensor_2->depth) return NULL;

    Tensor* t = NULL;

    if (!TENSOR_Create(&t, tensor_1->row, tensor_1->collumn, tensor_1->depth)) return NULL;
    TENSOR_Init(&t);

    for(int i = 0; i < TENSOR_TensorSize(tensor_1); i++) t->data[i] = tensor_1->data[i] + tensor_2->data[i];
    
    return t;
}

Tensor *TENSOR_Sub(Tensor *tensor_1, Tensor *tensor_2)
{
    if(tensor_1 == NULL || tensor_2 == NULL) return NULL;
    if(tensor_1->row != tensor_2->row || tensor_1->collumn != tensor_2->collumn || tensor_1->depth != tensor_2->depth) return NULL;

    Tensor* t = NULL;

    if (!TENSOR_Create(&t, tensor_1->row, tensor_1->collumn, tensor_1->depth)) return NULL;
    TENSOR_Init(&t);

    for(int i = 0; i < TENSOR_TensorSize(tensor_1); i++) t->data[i] = tensor_1->data[i] - tensor_2->data[i];
    
    return t;
}

int TENSOR_Transpose(Tensor *tensor, int *dim, int n)
{
    if(tensor == NULL) return 0;
    if(!(tensor->row && tensor->collumn && tensor->depth)) return 0;
    if(n!=3) return 0;
    if(dim[0]*dim[1]*dim[2] != TENSOR_TensorSize(tensor)) return 0;

    Tensor *t = NULL;

    TENSOR_Create(&t, tensor->row, tensor->collumn, tensor->depth);

    for(int i = 0; i < TENSOR_TensorSize(tensor); i++) t->data[i] = tensor->data[i];

    for(int i = 0; i < dim[2]; i++)
    {
        for(int j = 0; j < dim[1]; j++)
        {
            for(int k = 0; k < dim[0]; k++)
            {
                tensor->data[i*dim[0]*dim[1] + j*dim[0] + k] = t->data[TENSOR_Index(k, j, i, t)];
            }
        }
    }

    TENSOR_Free(&t);

    return 1;
}

int TENSOR_Reshape(Tensor *tensor, int new_row, int new_collumn, int new_depth)
{
    if(tensor == NULL) return 0;
    if(!(tensor->row && tensor->collumn && tensor->depth)) return 0;

    tensor->row = new_row;
    tensor->collumn = new_collumn;
    tensor->depth = new_depth;

    return 1;
}

int TENSOR_Mul(double num, Tensor *tensor)
{
    if(tensor == NULL) return 0;
    if(!(tensor->row && tensor->collumn && tensor->depth)) return 0;

    if(num == 1) return 1;

    for(int i = 0; i < TENSOR_TensorSize(tensor); i++) tensor->data[i] *= num;

    return 0;
}

int TENSOR_Unsqueeze(Tensor *tensor, int dim)
{
    assert(tensor && "Pointer error");
    
    int a;
    a = dim;

    switch(dim)
    {
        case 0:
            tensor->dim = tensor->depth;
            tensor->depth = tensor->collumn;
            tensor->collumn = tensor->row;
            tensor->row = a;
            break;
        case 1:
            tensor->dim = tensor->depth;
            tensor->depth = tensor->collumn;
            tensor->collumn = a;
            break;
        case 2:
            tensor->dim = tensor->depth;
            tensor->depth = a;
            break;
        case 3:
        default:
            break;
    }

    return 1;
}