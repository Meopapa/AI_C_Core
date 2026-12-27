#include "tensor.h"
#include "snn.h"
#include "activation.h"

#include <limits.h>
#include <stddef.h>

typedef struct ConvParams
{
    const Tensor *weight; 
    const Tensor *bias;   
} ConvParams;

typedef struct BNParams
{
    const Tensor *weight;      
    const Tensor *bias;        
    const Tensor *running_mean; 
    const Tensor *running_var;  
} BNParams;

typedef struct SpMLPParams
{
    ConvParams fc1_conv;
    BNParams   fc1_bn;
    ConvParams fc2_conv;
    BNParams   fc2_bn;
} SpMLPParams;


int Layer_SpMLP(const Tensor *input, Tensor *output, const SpMLPParams *params)
{
    if (!input || !output || !params ||
        !input->data || !input->shape ||
        !output->data || !output->shape ||
        input->data == output->data)
        return 0;

    if (input->ndim != 5 || output->ndim != 5 ||
        !params->fc1_conv.weight || !params->fc1_conv.weight->shape ||
        params->fc1_conv.weight->ndim != 4 ||
        !params->fc2_conv.weight || !params->fc2_conv.weight->shape ||
        params->fc2_conv.weight->ndim != 4)
        return 0;

    // input[T, B, C_in, H, W]
    int T = input->shape[0];       
    int B = input->shape[1];        
    int C_in = input->shape[2];    
    int H = input->shape[3];        
    int W = input->shape[4];        

    // weight1[C_hidden, C_in, 1, 1]
    // weight2[C_out, C_hidden, 1, 1]
    int C_hidden = params->fc1_conv.weight->shape[0];
    int C_out = params->fc2_conv.weight->shape[0];

    if (T <= 0 || B <= 0 || C_in <= 0 || H <= 0 || W <= 0 ||
        C_hidden <= 0 || C_out <= 0 || T > INT_MAX / B)
        return 0;

    // output[T, B, C_out, H, W]
    if (output->shape[0] != T || output->shape[1] != B ||
        output->shape[2] != C_out || output->shape[3] != H || output->shape[4] != W)
        return 0;

    if (params->fc1_conv.weight->shape[1] != C_in ||
        params->fc1_conv.weight->shape[2] != 1 ||
        params->fc1_conv.weight->shape[3] != 1 ||
        params->fc2_conv.weight->shape[1] != C_hidden ||
        params->fc2_conv.weight->shape[2] != 1 ||
        params->fc2_conv.weight->shape[3] != 1)
        return 0;

    int TB = T * B;
    Tensor *conv1_out = NULL;
    Tensor *lif1_out  = NULL;
    Tensor *conv2_out = NULL;

    int conv1_in_shape[4]  = {TB, C_in, H, W};
    int conv1_out_shape[4] = {TB, C_hidden, H, W};

    // flatten(): input[T, B, C_in, H, W] -> conv1_in[TB, C_in, H, W]
    Tensor conv1_in;
    conv1_in.data  = input->data;
    conv1_in.shape = conv1_in_shape;
    conv1_in.ndim  = 4;

    if (!TENSOR_Create(&conv1_out, 4, conv1_out_shape))
        return 0;

    // fc1_conv()
    if (!TENSOR_conv2d(&conv1_in, conv1_out,
                       params->fc1_conv.weight, params->fc1_conv.bias,
                       1, 1, 0, 0, 1))
    {
        TENSOR_Free(&conv1_out);
        return 0;
    }

    // fc1_bn() 
    if (!TENSOR_BatchNorm(conv1_out,
                          params->fc1_bn.weight, params->fc1_bn.bias,
                          params->fc1_bn.running_mean, params->fc1_bn.running_var,
                          1e-5))
    {
        TENSOR_Free(&conv1_out);
        return 0;
    }

    // reshape: conv1_out[TB, C_hidden, H, W] -> lif1_in[T, B, C_hidden, H, W]
    int lif1_shape[5] = {T, B, C_hidden, H, W};
    Tensor lif1_in;
    lif1_in.data  = conv1_out->data;
    lif1_in.shape = lif1_shape;
    lif1_in.ndim  = 5;

    // fc1_lif()
    if (!TENSOR_Create(&lif1_out, 5, lif1_shape))
    {
        TENSOR_Free(&conv1_out);
        return 0;
    }
    if (!SNN_MultiStepLIF(&lif1_in, lif1_out, 2.0, 1.0, 0.0))
    {
        TENSOR_Free(&lif1_out);
        TENSOR_Free(&conv1_out);
        return 0;
    }
    TENSOR_Free(&conv1_out);




    // flatten(): lif1_out[T, B, C_hidden, H, W] -> conv2_in[TB, C_hidden, H, W]
    int conv2_in_shape[4]  = {TB, C_hidden, H, W};
    int conv2_out_shape[4] = {TB, C_out, H, W};

    Tensor conv2_in;
    conv2_in.data  = lif1_out->data;
    conv2_in.shape = conv2_in_shape;
    conv2_in.ndim  = 4;

    if (!TENSOR_Create(&conv2_out, 4, conv2_out_shape))
    {
        TENSOR_Free(&lif1_out);
        return 0;
    }

    // fc2_conv()
    if (!TENSOR_conv2d(&conv2_in, conv2_out,
                       params->fc2_conv.weight, params->fc2_conv.bias,
                       1, 1, 0, 0, 1))
    {
        TENSOR_Free(&conv2_out);
        TENSOR_Free(&lif1_out);
        return 0;
    }
    TENSOR_Free(&lif1_out);

    // fc2_bn() 
    if (!TENSOR_BatchNorm(conv2_out,
                          params->fc2_bn.weight, params->fc2_bn.bias,
                          params->fc2_bn.running_mean, params->fc2_bn.running_var,
                          1e-5))
    {
        TENSOR_Free(&conv2_out);
        return 0;
    }

    // reshape: conv2_out[TB, C_out, H, W] -> lif2_in[T, B, C_out, H, W]
    int lif2_shape[5] = {T, B, C_out, H, W};
    Tensor lif2_in;
    lif2_in.data  = conv2_out->data;
    lif2_in.shape = lif2_shape;
    lif2_in.ndim  = 5;

    // fc2_lif() -> output
    if (!SNN_MultiStepLIF(&lif2_in, output, 2.0, 1.0, 0.0))
    {
        TENSOR_Free(&conv2_out);
        return 0;
    }

    TENSOR_Free(&conv2_out);
    return 1;
}
