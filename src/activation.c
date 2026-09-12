#include "D:\AI_C\lib\activation.h"

int TENSOR_Sigmoid(Tensor *t)
{
    assert(t != NULL && "tensor is null");
    assert((t->dim1 && t->dim2 && t->dim3 && t->dim4) && "tensor dimension invalid");

    int n = t->dim1 * t->dim2 * t->dim3 * t->dim4;

    for(int i = 0; i < n; i++) t->data[i] = 1.0/(1.0 + exp(-t->data[i]));

    return 1;
}

int softmax_transpose(Tensor *t, int dim)
{
    assert(t && "tensor is null");
    assert(dim >= 0 && dim < 4 && "invalid dimension");

    switch(dim) 
    {
        case 0:
            TENSOR_Transpose(t, (int[]){1,2,3,0}, 4);
            break;
        case 1:
            TENSOR_Transpose(t, (int[]){0,2,3,1}, 4);
            break;
        case 2:
            TENSOR_Transpose(t, (int[]){0,1,3,2}, 4);
            break;
        case 3:
            break;
        default:
            assert(0 && "invalid dimension");
    }

    for(int i1 = 0; i1 < t->dim1; i1++) 
    {
        for(int i2 = 0; i2 < t->dim2; i2++)
        {
            for(int i3 = 0; i3 < t->dim3; i3++)
            {
                int offset = TENSOR_Index(i1, i2, i3, 0, t);
                double max = t->data[offset];
                for(int i4 = 1; i4 < t->dim4; i4++) if(t->data[offset + i4] > max) max = t->data[offset + i4];

                double sum = 0.0;
                for(int i4 = 0; i4 < t->dim4; i4++) 
                {
                    t->data[offset + i4] = exp(t->data[offset + i4] - max);
                    sum += t->data[offset + i4];
                }

                for(int i4 = 0; i4 < t->dim4; i4++) t->data[offset + i4] /= sum;
            }
        }
    }

    switch(dim) 
    {
        case 0:
            TENSOR_Transpose(t, (int[]){3,0,1,2}, 4);
            break;
        case 1:
            TENSOR_Transpose(t, (int[]){0,3,1,2}, 4);
            break;
        case 2:
            TENSOR_Transpose(t, (int[]){0,1,3,2}, 4);
            break;
        case 3:
            break;
        default:
            assert(0 && "invalid dimension");
    }

    return 1;
}

int softmax_stride(Tensor *t, int dim)
{
    assert(t && "tensor is null");
    assert(dim >= 0 && dim < 4 && "invalid dimension");

    int outer = 1;
    int target = 1;
    int inner = 1;

    switch(dim)
    {
        case 0:
            outer = 1;
            target = t->dim1;
            inner = t->dim2 * t->dim3 * t->dim4;
            break;
        case 1:
            outer = t->dim1;
            target = t->dim2;
            inner = t->dim3 * t->dim4;
            break;
        case 2:
            outer = t->dim1 * t->dim2;
            target = t->dim3;
            inner = t->dim4;
            break;
        case 3:
            outer = t->dim1 * t->dim2 * t->dim3;
            target = t->dim4;
            inner = 1;
            break;
    }

    for(int o = 0; o < outer; o++) 
    {
        for(int i = 0; i < inner; i++) 
        {
            int base_offset = o * (target * inner) + i;

            double max = t->data[base_offset];
            for(int j = 1; j < target; j++) {
                double val = t->data[base_offset + j * inner];
                if(val > max) max = val;
            }

            double sum = 0.0;
            for(int j = 0; j < target; j++) {
                double exp_val = exp(t->data[base_offset + j * inner] - max);
                t->data[base_offset + j * inner] = exp_val;
                sum += exp_val;
            }

            for(int j = 0; j < target; j++) {
                t->data[base_offset + j * inner] /= sum;
            }
        }
    }

    return 1;
}

int TENSOR_Softmax(Tensor *t, int dim, int method) {
    assert(t != NULL && "tensor is null");
    assert((t->dim1 > 0 && t->dim2 > 0 && t->dim3 > 0 && t->dim4 > 0) && "tensor dimension invalid");
    
    /*
    for(int i = 0; i < t->dim3; i++) {
        for(int j = 0; j < t->dim1; j++) {
            
            int offset = TENSOR_Index(j, 0, i, 1, t);
            
            double max = t->data[offset];
            for(int k = 1; k < t->dim2; k++) {
                if(t->data[offset + k] > max) {
                    max = t->data[offset + k];
                }
            }

            double sum = 0.0;
            for(int k = 0; k < t->dim2; k++) {
                t->data[offset + k] = exp(t->data[offset + k] - max);
                sum += t->data[offset + k];
            }

            for(int k = 0; k < t->dim2; k++) {
                t->data[offset + k] /= sum;
            }
        }
    }
    */

    if(method == 0) return softmax_transpose(t, dim);
    else if(method == 1) return softmax_stride(t, dim);
    else assert(0 && "invalid method");
    
    return 1;
}

int TENSOR_ReLU(Tensor *t)
{
    assert(t != NULL && "tensor is null");
    assert((t->dim1 && t->dim2 && t->dim3 && t->dim4) && "tensor dimension invalid");

    int n = t->dim1 * t->dim2 * t->dim3 * t->dim4;

    for(int i = 0; i < n; i++) if(t->data[i] < 0.0) t->data[i] = 0.0;

    return 1;
}

int TENSOR_Swoosh(Tensor *t, char type)
{
    assert(t && "Pointer error");
    assert(!(type-108 && type-114 ) && "None type 'r' or 'l'");

    double offset, linear, block;

    if(!(type - 108))
    {
        offset = 4.0;
        linear = 0.08;
        block = 0.035;
    }
    if(!(type - 114))
    {
        offset = 1.0;
        linear = 0.08;
        block = 0.313261687;
    }

    for(int i = 0; i < TENSOR_TensorSize(t); i++) t->data[i] = log(1+exp(t->data[i] - offset)) - linear*t->data[i] - block;

    return 1;
}

int TENSOR_Tanh(Tensor *t)
{
    assert(t != NULL && "tensor is null");
    assert((t->dim1 && t->dim2 && t->dim3 && t->dim4) && "tensor dimension invalid");

    int n = t->dim1 * t->dim2 * t->dim3 * t->dim4;

    for(int i = 0; i < n; i++) t->data[i] = tanh(t->data[i]);

    return 1;
}

int TENSOR_BiasNorm(Tensor *x, Tensor *bias, double log_scale)
{
    assert(x && bias && "Pointer error");
    assert(x->dim4 == bias->dim1 || x->dim4 == bias->dim4); 

    int outer_size = x->dim1 * x->dim2 * x->dim3; 
    int num_channels = x->dim4; 
    double eps = 1e-10;
    double exp_log_scale = exp(log_scale);

    for (int i = 0; i < outer_size; i++) 
    {
        int offset = i * num_channels;
        double sum_sq_diff = 0.0;

        for (int c = 0; c < num_channels; c++) 
        {
            double diff = x->data[offset + c] - bias->data[c];
            sum_sq_diff += diff * diff;
        }
        
        double mean_sq_diff = sum_sq_diff / num_channels;
        
        double inv_std = 1.0 / sqrt(mean_sq_diff + eps);
        double final_scale = inv_std * exp_log_scale;

        for (int c = 0; c < num_channels; c++) x->data[offset + c] *= final_scale;
    }

    return 1;
}

