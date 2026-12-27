#include "spiliformer.h"
#include "snn.h"
#include <stddef.h>
#include <string.h>

static int check_conv1d_weight(const Tensor *w, int C) {
    if (!w || !w->shape || !w->data) return 0;
    if (w->ndim == 3)
        return (w->shape[0] == C && w->shape[1] == C && w->shape[2] == 1);
    else if (w->ndim == 4)
        return (w->shape[0] == C && w->shape[1] == C && w->shape[2] == 1 && w->shape[3] == 1);
    return 0;
}

int FB_LiDiff_Attention(const Tensor *input, const Tensor *feedback,
    Tensor *output, const FB_LiDiff_Forward_Params *para) {
    if (!input || !output || !para ||
       !input->shape || !input->data || !output->shape || !output->data ||
       input->ndim != 5 || output->ndim != 5)
        return 0;

    int T = input->shape[0];
    int B = input->shape[1];
    int C = input->shape[2];
    int H = input->shape[3];
    int W = input->shape[4];
    int Head_num = para->num_head;

    if (T <= 0 || B <= 0 || C <= 0 || H <= 0 || W <= 0 ||
        Head_num <= 0 || C % Head_num != 0)
        return 0;

    if (output->shape[0] != T || output->shape[1] != B ||
        output->shape[2] != C || output->shape[3] != H || output->shape[4] != W)
        return 0;

    if (!check_conv1d_weight(para->q_w, C) || !check_conv1d_weight(para->k_w, C) ||
        !check_conv1d_weight(para->v_w, C) || !check_conv1d_weight(para->proj_w, C))
        return 0;

    int N = H * W;
    int Dh = C / Head_num;

    if (feedback) {
        if (!feedback->shape || !feedback->data || feedback->ndim != 4 ||
            feedback->shape[0] != T || feedback->shape[1] != B ||
            feedback->shape[2] != N || feedback->shape[3] != C)
            return 0;
    }

    int w_4d_shape[4] = {C, C, 1, 1};
    int x_conv_shape[4] = {T * B, C, 1, N};
    int tbcn[4] = {T, B, C, N};
    int head_n_d[5] = {T, B, Head_num, N, Dh};
    int head_d_n[5] = {T, B, Head_num, Dh, N};
    int head_d_d[5] = {T, B, Head_num, Dh, Dh};
    int out_5d_shape[5] = {T, B, C, H, W};
    int per_34[5] = {0, 1, 2, 4, 3};
    int per_feed[4] = {0, 1, 3, 2};

    Tensor qw_4d = {para->q_w->data, w_4d_shape, 4};
    Tensor kw_4d = {para->k_w->data, w_4d_shape, 4};
    Tensor vw_4d = {para->v_w->data, w_4d_shape, 4};
    Tensor pw_4d = {para->proj_w->data, w_4d_shape, 4};
    Tensor x_4d = {input->data, x_conv_shape, 4};

    const double tau = 2.0, U_reset = 0.0, U_thres = 1.0, U_thres_attn = 0.5, scale = 0.125;

    Tensor *q_c = NULL, *q = NULL;
    Tensor *k_c = NULL, *k_t = NULL;
    Tensor *v_c = NULL, *v = NULL, *kv = NULL, *fb_t = NULL;
    Tensor *attn = NULL, *attn_s = NULL, *proj_c = NULL;
    int check = 0;

    if (!TENSOR_Create(&q_c, 4, x_conv_shape)) goto cleanup;
    if (!TENSOR_conv2d(&x_4d, q_c, &qw_4d, para->q_b, 1, 1, 0, 0, 1)) goto cleanup;
    if (!TENSOR_Reshape(q_c, 4, tbcn)) goto cleanup;
    if (!TENSOR_Create(&q, 4, tbcn)) goto cleanup;
    if (!SNN_MultiStepLIF(q_c, q, tau, U_thres, U_reset)) goto cleanup;

    TENSOR_Free(&q_c);

    if (!TENSOR_Reshape(q, 5, head_d_n)) goto cleanup;
    if (!TENSOR_Transpose(q, per_34, 5)) goto cleanup;

    if (!TENSOR_Create(&k_c, 4, x_conv_shape)) goto cleanup;
    if (!TENSOR_conv2d(&x_4d, k_c, &kw_4d, para->k_b, 1, 1, 0, 0, 1)) goto cleanup;
    if (!TENSOR_Reshape(k_c, 4, tbcn)) goto cleanup;
    if (!TENSOR_Create(&k_t, 4, tbcn)) goto cleanup;
    if (!SNN_MultiStepLIF(k_c, k_t, tau, U_thres, U_reset)) goto cleanup;

    TENSOR_Free(&k_c);

    if (!TENSOR_Reshape(k_t, 5, head_d_n)) goto cleanup;

    const Tensor *v_in = &x_4d;
    if (feedback) {
        if (!TENSOR_Create(&fb_t, 4, feedback->shape)) goto cleanup;
        memcpy(fb_t->data, feedback->data, TENSOR_TensorSize(feedback) * sizeof(double));
        if (!TENSOR_Transpose(fb_t, per_feed, 4)) goto cleanup;
        if (!TENSOR_Reshape(fb_t, 4, x_conv_shape)) goto cleanup;
        if (!TENSOR_Add(fb_t, &x_4d)) goto cleanup;
        v_in = fb_t;
    }

    if (!TENSOR_Create(&v_c, 4, x_conv_shape)) goto cleanup;
    if (!TENSOR_conv2d(v_in, v_c, &vw_4d, para->v_b, 1, 1, 0, 0, 1)) goto cleanup;

    TENSOR_Free(&fb_t);

    if (!TENSOR_Reshape(v_c, 4, tbcn)) goto cleanup;
    if (!TENSOR_Create(&v, 4, tbcn)) goto cleanup;
    if (!SNN_MultiStepLIF(v_c, v, tau, U_thres, U_reset)) goto cleanup;

    TENSOR_Free(&v_c);

    if (!TENSOR_Reshape(v, 5, head_d_n)) goto cleanup;
    if (!TENSOR_Transpose(v, per_34, 5)) goto cleanup;

    if (!TENSOR_Create(&kv, 5, head_d_d)) goto cleanup;
    if (!TENSOR_MatMul(k_t, v, kv)) goto cleanup;

    TENSOR_Free(&k_t);
    TENSOR_Free(&v);

    if (!TENSOR_Create(&attn, 5, head_n_d)) goto cleanup;
    if (!TENSOR_MatMul(q, kv, attn)) goto cleanup;

    TENSOR_Free(&q);
    TENSOR_Free(&kv);

    if (!TENSOR_Mul(scale, attn)) goto cleanup;
    if (!TENSOR_Transpose(attn, per_34, 5)) goto cleanup;
    if (!TENSOR_Reshape(attn, 4, tbcn)) goto cleanup;

    if (!TENSOR_Create(&attn_s, 4, tbcn)) goto cleanup;
    if (!SNN_MultiStepLIF(attn, attn_s, tau, U_thres_attn, U_reset)) goto cleanup;

    TENSOR_Free(&attn);

    if (!TENSOR_Reshape(attn_s, 4, x_conv_shape)) goto cleanup;
    if (!TENSOR_Create(&proj_c, 4, x_conv_shape)) goto cleanup;
    if (!TENSOR_conv2d(attn_s, proj_c, &pw_4d, para->proj_b, 1, 1, 0, 0, 1)) goto cleanup;

    TENSOR_Free(&attn_s);

    if (!TENSOR_Reshape(proj_c, 5, out_5d_shape)) goto cleanup;
    if (!SNN_MultiStepLIF(proj_c, output, tau, U_thres, U_reset)) goto cleanup;

    check = 1;

cleanup:
    TENSOR_Free(&q_c);
    TENSOR_Free(&q);
    TENSOR_Free(&k_c);
    TENSOR_Free(&k_t);
    TENSOR_Free(&v_c);
    TENSOR_Free(&v);
    TENSOR_Free(&kv);
    TENSOR_Free(&fb_t);
    TENSOR_Free(&attn);
    TENSOR_Free(&attn_s);
    TENSOR_Free(&proj_c);
    return check;
}
