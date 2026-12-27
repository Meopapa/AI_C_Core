#include"spiliformer.h"
#include"snn.h"
#include<stddef.h>

int PatchEmbedInit_forward(const Tensor* input, Tensor* output, 
                           const PatchEmbedInitParams* params){
    if(!input || !output || !params || 
        !input->shape || !input->data || !output->shape || !output->data ||
        input->ndim != 5 || output->ndim != 5 ||
        !params->proj_w || !params->proj_b || !params->proj1_w || !params->proj1_b ||
        !params->proj2_w || !params->proj2_b || !params->proj_res_w || !params->proj_res_b)
        return 0;
    
    if(params->proj_w->ndim != 4 || !params->proj_w->data || !params->proj_w->shape || 
        params->proj1_w->ndim!= 4 || !params->proj1_w->data || !params->proj1_w->shape ||
        params->proj2_w->ndim!= 4 || !params->proj2_w->data || !params->proj2_w->shape ||
        params->proj_res_w->ndim!= 4 || !params->proj_res_w->data || !params->proj_res_w->shape)
        return 0;
        
    if(params->proj_w->shape[2] != 3 || params->proj_w->shape[3] != 3 ||
       params->proj1_w->shape[2] != 3 || params->proj1_w->shape[3] != 3 ||
       params->proj2_w->shape[2] != 3 || params->proj2_w->shape[3] != 3 ||
       params->proj_res_w->shape[2] != 1 || params->proj_res_w->shape[3] != 1)
       return 0;
    
    int T = input->shape[0];
    int B = input->shape[1];
    int C_in = input->shape[2];
    int H = input->shape[3];
    int W = input->shape[4];

    if(T<=0 || B<=0 || C_in<= 0 || H<=0 || W<=0
       || H%4 != 0 || W%4 != 0)
       return 0;
    
    int C_mid = params->proj_w->shape[0];
    int C_out = params->proj1_w->shape[0];

    int h_2 = H/2; int w_2 = W/2;
    int h_4 = H/4; int w_4 = W/4;

    if(output->shape[0] != T || output->shape[1] != B || output->shape[2] != C_out
       || output->shape[3] != h_4 || output->shape[4] != w_4)
       return 0;
    
    Tensor *t_c0 = NULL, *t_p0 = NULL, *x_feat = NULL;
    Tensor *t_c1 = NULL, *t_p1 = NULL, *t_s1 = NULL, *t_c2 = NULL;
    Tensor *t_res_c = NULL, *x_res = NULL;
    int check  = 0;

    const double tau = 2.0, U_reset = 0.0, U_thres = 1.0;
    int in_4d_shape[4] = {T*B, C_in, H, W};
    Tensor in_4d = {input->data, in_4d_shape, 4};

    int s_c0[4] = {T*B, C_mid, H, W};
    if(!TENSOR_Create(&t_c0, 4, s_c0)) goto cleanup;
    if(!TENSOR_conv2d(&in_4d, t_c0, params->proj_w, params->proj_b, 1, 1, 1, 1, 1)) goto cleanup;

    int s_p0_4d[4] = {T*B, C_mid, h_2, w_2};
    int s_p0_5d[5] = {T, B, C_mid, h_2, w_2};
    if(!TENSOR_Create(&t_p0, 4, s_p0_4d)) goto cleanup;
    if(!SNN_Maxpool2d(t_c0, t_p0, 3, 3, 2, 2, 1, 1, 1, 1)) goto cleanup;
    TENSOR_Free(&t_c0);

    if(!TENSOR_Reshape(t_p0, 5, s_p0_5d)) goto cleanup;
    if(!TENSOR_Create(&x_feat, 5, s_p0_5d)) goto cleanup;
    if(!SNN_MultiStepLIF(t_p0, x_feat, tau, U_thres, U_reset)) goto cleanup;
    TENSOR_Free(&t_p0);

    if(!TENSOR_Reshape(x_feat, 4, s_p0_4d)) goto cleanup;
    int s_c1[4] = {T*B, C_out, h_2, w_2};
    if(!TENSOR_Create(&t_c1, 4, s_c1)) goto cleanup;
    if(!TENSOR_conv2d(x_feat, t_c1, params->proj1_w, params->proj1_b, 1, 1, 1, 1, 1)) goto cleanup;

    int s_out_4d[4] = {T*B, C_out, h_4, w_4};
    int s_out_5d[5] = {T, B, C_out, h_4, w_4};
    if(!TENSOR_Create(&t_p1, 4, s_out_4d)) goto cleanup;
    if(!SNN_Maxpool2d(t_c1, t_p1, 3, 3, 2, 2, 1, 1, 1, 1)) goto cleanup;
    TENSOR_Free(&t_c1);

    if(!TENSOR_Reshape(t_p1, 5, s_out_5d)) goto cleanup;
    if(!TENSOR_Create(&t_s1, 5, s_out_5d)) goto cleanup;
    if(!SNN_MultiStepLIF(t_p1, t_s1, tau, U_thres, U_reset)) goto cleanup;
    TENSOR_Free(&t_p1);

    if(!TENSOR_Reshape(t_s1, 4, s_out_4d)) goto cleanup;
    if(!TENSOR_Create(&t_c2, 4, s_out_4d)) goto cleanup;
    if(!TENSOR_conv2d(t_s1, t_c2, params->proj2_w, params->proj2_b, 1, 1, 1, 1, 1)) goto cleanup;
    TENSOR_Free(&t_s1);

    if(!TENSOR_Reshape(t_c2, 5, s_out_5d)) goto cleanup;
    if(!SNN_MultiStepLIF(t_c2, output, tau, U_thres, U_reset)) goto cleanup;
    TENSOR_Free(&t_c2);

    if(!TENSOR_Create(&t_res_c, 4, s_out_4d)) goto cleanup;
    if(!TENSOR_conv2d(x_feat, t_res_c, params->proj_res_w, params->proj_res_b, 2, 2, 0, 0, 1)) goto cleanup;
    TENSOR_Free(&x_feat);

    if(!TENSOR_Reshape(t_res_c, 5, s_out_5d)) goto cleanup;
    if(!TENSOR_Create(&x_res, 5, s_out_5d)) goto cleanup;
    if(!SNN_MultiStepLIF(t_res_c, x_res, tau, U_thres, U_reset)) goto cleanup;
    TENSOR_Free(&t_res_c);

    if(!TENSOR_Add(output, x_res)) goto cleanup;
    check = 1;

    cleanup:
       TENSOR_Free(&t_c0);
       TENSOR_Free(&t_p0);
       TENSOR_Free(&x_feat);
       TENSOR_Free(&t_c1);
       TENSOR_Free(&t_p1);
       TENSOR_Free(&t_s1);
       TENSOR_Free(&t_c2);
       TENSOR_Free(&t_res_c);
       TENSOR_Free(&x_res);
       return check;
}