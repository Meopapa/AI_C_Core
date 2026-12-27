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

typedef struct FFLiDiffAttnParams
{
    int           num_heads;
    const Tensor *q_conv_weight;
    BNParams      q_bn;
    const Tensor *k_conv_weight;
    BNParams      k_bn;
    ConvParams    proj_conv;
    BNParams      proj_bn;
} FFLiDiffAttnParams;


// input_3d[T*B, C, H*W] -> Conv1d() -> BatchNorm1d() -> reshape -> MultiStepLIF() -> spikes_out
static int linear_unit(const Tensor *input_3d,
                       Tensor *spikes_out,
                       const Tensor *conv_weight,
                       const Tensor *conv_bias,
                       const BNParams *bn)
{
    if (!input_3d || !input_3d->data || !input_3d->shape || input_3d->ndim != 3 ||
        !spikes_out || !spikes_out->data || !spikes_out->shape ||
        !conv_weight || !bn)
        return 0;

    Tensor *conv_out = NULL;
    if (!TENSOR_Create(&conv_out, 3, input_3d->shape))
        return 0;

    // conv1d()
    if (!SNN_Conv1d(input_3d, conv_out, conv_weight, conv_bias, 1, 0, 1))
    {
        TENSOR_Free(&conv_out);
        return 0;
    }

    // bn1d()
    if (!TENSOR_BatchNorm(conv_out,
                          bn->weight, bn->bias,
                          bn->running_mean, bn->running_var,
                          1e-5))
    {
        TENSOR_Free(&conv_out);
        return 0;
    }

    // reshape: conv_out[T*B, C, H*W] -> lif_in[T, B, C, H*W]
    Tensor lif_in;
    lif_in.data  = conv_out->data;
    lif_in.shape = spikes_out->shape;
    lif_in.ndim  = spikes_out->ndim;

    // lif() -> spikes_out
    if (!SNN_MultiStepLIF(&lif_in, spikes_out, 2.0, 1.0, 0.0))
    {
        TENSOR_Free(&conv_out);
        return 0;
    }

    TENSOR_Free(&conv_out);
    return 1;
}


int Layer_FFLiDiffAttn(const Tensor *input,
                       Tensor *output,
                       const FFLiDiffAttnParams *params)
{
    if (!input || !output || !params ||
        !input->data || !input->shape ||
        !output->data || !output->shape ||
        input->data == output->data)
        return 0;

    if (input->ndim != 5 || output->ndim != 5 ||
        !params->q_conv_weight || !params->q_conv_weight->data || !params->q_conv_weight->shape ||
        params->q_conv_weight->ndim != 3 ||
        !params->k_conv_weight || !params->k_conv_weight->data || !params->k_conv_weight->shape ||
        params->k_conv_weight->ndim != 3 ||
        !params->proj_conv.weight || !params->proj_conv.weight->data || !params->proj_conv.weight->shape ||
        params->proj_conv.weight->ndim != 3)
        return 0;

    // input[T, B, C, H, W]
    int T = input->shape[0];
    int B = input->shape[1];
    int C = input->shape[2];
    int H = input->shape[3];
    int W = input->shape[4];
    int num_heads = params->num_heads;

    if (T <= 0 || B <= 0 || C <= 0 || H <= 0 || W <= 0 || num_heads <= 0 ||
        T > INT_MAX / B || H > INT_MAX / W ||
        num_heads > INT_MAX / 2 || C % (2 * num_heads) != 0)
        return 0;

    // output[T, B, C, H, W]
    if (output->shape[0] != T || output->shape[1] != B ||
        output->shape[2] != C || output->shape[3] != H || output->shape[4] != W)
        return 0;

    // q_conv_weight, k_conv_weight, proj_conv.weight đều có kích thước [C, C, 1]
    if (params->q_conv_weight->shape[0] != C ||
        params->q_conv_weight->shape[1] != C ||
        params->q_conv_weight->shape[2] != 1 ||
        params->k_conv_weight->shape[0] != C ||
        params->k_conv_weight->shape[1] != C ||
        params->k_conv_weight->shape[2] != 1 ||
        params->proj_conv.weight->shape[0] != C ||
        params->proj_conv.weight->shape[1] != C ||
        params->proj_conv.weight->shape[2] != 1)
        return 0;

    if (params->proj_conv.bias &&
        (!params->proj_conv.bias->data || !params->proj_conv.bias->shape ||
         params->proj_conv.bias->ndim != 1 || params->proj_conv.bias->shape[0] != C))
        return 0;

    int TB = T * B;
    int N = H * W;
    int channels_per_head   = C / num_heads;
    int channels_per_branch = channels_per_head / 2;

    Tensor *q_spikes = NULL;
    Tensor *attn     = NULL;
    Tensor *k_spikes = NULL;

    // x = x.flatten(3) -> [T, B, C, N]; x_for_qkv = x.flatten(0, 1) -> [T * B, C, N]
    int qkv_shape[3]    = {TB, C, N};
    int linear_shape[4] = {T, B, C, N};
    int attn_shape[5]   = {T, B, num_heads, 1, N};

    Tensor x_for_qkv;
    x_for_qkv.data  = input->data;
    x_for_qkv.shape = qkv_shape;
    x_for_qkv.ndim  = 3;

    //q_conv -> q_bn -> reshape[T, B, C, N] -> q_lif
    if (!TENSOR_Create(&q_spikes, 4, linear_shape))
        return 0;

    if (!linear_unit(&x_for_qkv, q_spikes,
                     params->q_conv_weight, NULL, &params->q_bn))
    {
        TENSOR_Free(&q_spikes);
        return 0;
    }

    // q_spikes[T, B, C, N] -> q1, q2[T, B, num_heads, channels_per_branch, N]
    // channel_sum(q1) - channel_sum(q2) -> attn[T, B, num_heads, 1, N]
    if (!TENSOR_Create(&attn, 5, attn_shape))
    {
        TENSOR_Free(&q_spikes);
        return 0;
    }

    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < B; ++b) {
            for (int h = 0; h < num_heads; ++h) {
                for (int n = 0; n < N; ++n) {
                    double diff = 0.0;
                    for (int d = 0; d < channels_per_branch; ++d) {
                        int q1_coords[4] = {t, b, h * channels_per_branch + d, n};
                        int q2_coords[4] = {t, b, C / 2 + h * channels_per_branch + d, n};
                        diff += q_spikes->data[TENSOR_Index(q_spikes, q1_coords)] -
                                q_spikes->data[TENSOR_Index(q_spikes, q2_coords)];
                    }
                    int attn_coords[5] = {t, b, h, 0, n};
                    attn->data[TENSOR_Index(attn, attn_coords)] = diff;
                }
            }
        }
    }
    TENSOR_Free(&q_spikes);

    // attn_lif()
    if (!SNN_MultiStepLIF(attn, attn, 2.0, 0.5, 0.0))
    {
        TENSOR_Free(&attn);
        return 0;
    }

    // k_conv -> k_bn -> reshape[T, B, C, N] -> k_lif
    if (!TENSOR_Create(&k_spikes, 4, linear_shape))
    {
        TENSOR_Free(&attn);
        return 0;
    }

    if (!linear_unit(&x_for_qkv, k_spikes,
                     params->k_conv_weight, NULL, &params->k_bn))
    {
        TENSOR_Free(&k_spikes);
        TENSOR_Free(&attn);
        return 0;
    }

    // attn[T, B, num_heads, 1, N] * k[T, B, num_heads, channels_per_head, N] -> k_spikes[T, B, C, N]
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < B; ++b) {
            for (int h = 0; h < num_heads; ++h) {
                for (int n = 0; n < N; ++n) {
                    int attn_coords[5] = {t, b, h, 0, n};
                    double mask = attn->data[TENSOR_Index(attn, attn_coords)];
                    for (int d = 0; d < channels_per_head; ++d) {
                        int k_coords[4] = {t, b, h * channels_per_head + d, n};
                        k_spikes->data[TENSOR_Index(k_spikes, k_coords)] *= mask;
                    }
                }
            }
        }
    }
    TENSOR_Free(&attn);

    // proj_in[TB, C, N] -> proj_conv -> proj_bn -> reshape[T, B, C, H, W] -> proj_lif
    Tensor proj_in;
    proj_in.data  = k_spikes->data;
    proj_in.shape = qkv_shape;
    proj_in.ndim  = 3;

    if (!linear_unit(&proj_in, output,
                     params->proj_conv.weight, params->proj_conv.bias,
                     &params->proj_bn))
    {
        TENSOR_Free(&k_spikes);
        return 0;
    }

    TENSOR_Free(&k_spikes);
    return 1;
}
