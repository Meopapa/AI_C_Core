#ifndef SPILIFORMER_H
#define SPILIFORMER_H

#include"tensor.h"
typedef struct {
    const Tensor *proj_w;
    const Tensor *proj_b;
    const Tensor *proj1_w;
    const Tensor *proj1_b;
    const Tensor *proj2_w;
    const Tensor *proj2_b;
    const Tensor *proj_res_w;
    const Tensor *proj_res_b;
} PatchEmbedInitParams;

typedef struct {
    const Tensor *q_w;
    const Tensor *q_b;
    const Tensor *k_w;
    const Tensor *k_b;
    const Tensor *v_w;
    const Tensor *v_b;
    const Tensor *proj_w;
    const Tensor *proj_b;
    int num_head;
} FB_LiDiff_Forward_Params;

int PatchEmbedInit_forward(const Tensor *input, Tensor *output,
                           const PatchEmbedInitParams *params);

int FB_LiDiff_Attention(const Tensor *input, const Tensor *feedback,
                        Tensor *output, const FB_LiDiff_Forward_Params *para);
#endif