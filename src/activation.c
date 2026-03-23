#include "D:\AI_C\lib\activation.h"

int TENSOR_Sigmoid(Tensor *t)
{
    assert(t != NULL && "tensor is null");
    assert((t->row && t->collumn && t->depth) && "tensor dim invalid");

    int n = t->row * t->collumn * t->depth;

    for(int i = 0; i < n; i++) t->data[i] = 1.0/(1.0 + exp(-t->data[i]));

    return 1;
}

int TENSOR_Softmax(Tensor *t) {
    assert(t != NULL && "tensor is null");
    assert((t->row > 0 && t->collumn > 0 && t->depth > 0) && "tensor dim invalid");

    for(int i = 0; i < t->depth; i++) {
        for(int j = 0; j < t->row; j++) {
            
            int offset = TENSOR_Index(j, 0, i, t);
            
            double max = t->data[offset];
            for(int k = 1; k < t->collumn; k++) {
                if(t->data[offset + k] > max) {
                    max = t->data[offset + k];
                }
            }

            double sum = 0.0;
            for(int k = 0; k < t->collumn; k++) {
                t->data[offset + k] = exp(t->data[offset + k] - max);
                sum += t->data[offset + k];
            }

            for(int k = 0; k < t->collumn; k++) {
                t->data[offset + k] /= sum;
            }
        }
    }
    return 1;
}

int TENSOR_ReLU(Tensor *t)
{
    assert(t != NULL && "tensor is null");
    assert((t->row && t->collumn && t->depth) && "tensor dim invalid");

    int n = t->row * t->collumn * t->depth;

    for(int i = 0; i < n; i++) if(t->data[i] < 0.0) t->data[i] = 0.0;

    return 1;
}