#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "D:\AI\lib\matrix.h"
#include "D:\AI\lib\tensor.h"
#include "D:\AI\lib\activation.h"

#define EPOCHS 5000
#define DATASET 1000
#define PIXELROW 32
#define PIXELCOL 32
#define LABELS 10
#define FCL_FEATURES 100
#define BUFFER_LEN 3073
#define LAYER_FCL 4
#define LAYER_CONV 4

/* PROTOTYPE
=========================================================================================================================*/
// Optional 
double WEIGHTINIT_RandNormal(double mean, double std_dev);
void WEIGHTINIT_Convo(Tensor **w_conv, Matrix *b_conv, double **channel, int layers);
void WEIGHTINIT_FCL(Matrix *w_fcl, Matrix *b_fcl, double *neuron, int layers);

// Data 
void DATA_FileRead(char *filename, Tensor **z, Matrix *y);
void DATA_Standardization(Tensor **z, int dataset_size);

// Loss
double LOSS_CrossEntropy(double y_pre, double y_output);

// Convolutional LAYER
void CONV_FeedForward(Tensor ***z_conv, Tensor ***a_conv, Tensor **w_conv, Matrix b_convo, double **channel);
void CONV_Backprop();

// Flattening
void TRANS_Flattening(Tensor **z_conv_last, Matrix *z_fcl_input);

// FCL
void FCL_FeedForward(Matrix **z_fcl, Matrix **a_fcl, Matrix *w, Matrix *y_pre, Matrix b_fcl, double *neuron);
void FCL_Backprop();

/* CODE
=======================================================================================================*/
// Init Weight
double WEIGHTINIT_RandNormal(double mean, double std_dev) // N(mean, std_dev)
{
    static int hasSpare = 0;
    static double spare;
    
    if(hasSpare) {
        hasSpare = 0;
        return mean + std_dev * spare;
    }
    
    hasSpare = 1;
    static double u, v, s;
    do {
        u = (rand() / ((double)RAND_MAX)) * 2.0 - 1.0;
        v = (rand() / ((double)RAND_MAX)) * 2.0 - 1.0;
        s = u * u + v * v;
    } while(s >= 1.0 || s == 0.0);
    
    s = sqrt(-2.0 * log(s) / s);
    spare = v * s;
    return mean + std_dev * u * s;
}

void WEIGHTINIT_Convo(Tensor **w_conv, Matrix *b_conv, double **channel, int layers) 
{
    srand(time(NULL)); // Seed random

    for (int i = 0; i < layers - 1; i++) {
        // 1. Tính Std Dev cho He Init
        // n_in = Kernel_H * Kernel_W * Input_Depth
        double n_in = 3.0 * 3.0 * channel[i][2]; 
        double std_dev = sqrt(2.0 / n_in);

        int num_filters = (int)channel[i+1][2]; // Số lượng filter ở lớp sau

        // 2. Init Weights (Kernels)
        for (int j = 0; j < num_filters; j++) {
            // w_conv[i][j] là 1 filter có size [3][3][Input_Depth]
            // Lưu ý: Bạn cần hàm lấy size từ Tensor hoặc loop thủ công 3x3xDepth
            
            // Giả sử Tensor lưu data dạng mảng 1 chiều phẳng
            int filter_size = 3 * 3 * (int)channel[i][2]; 
            
            for (int k = 0; k < filter_size; k++) {
                w_conv[i][j].data[k] = WEIGHTINIT_RandNormal(0.0, std_dev);
            }
        }

        // 3. Init Bias (Thường set bằng 0)
        for (int j = 0; j < num_filters; j++) {
            // b_conv là Matrix, truy cập kiểu mảng 2 chiều [layer][index]
            // Lưu ý: b_conv.data[i] là con trỏ double*
            b_conv->data[i][j] = 0.0; 
        }
    }
    printf("Khoi tao Weights CONV thanh cong (He Init).\n");
}

void WEIGHTINIT_FCL(Matrix *w_fcl, Matrix *b_fcl, double *neuron, int layers) 
{
    for (int i = 0; i < layers - 1; i++) {
        double n_in = neuron[i];
        double std_dev = sqrt(2.0 / n_in);

        // Duyệt qua ma trận trọng số w_fcl[i] (Kích thước: neuron[i] x neuron[i+1])
        for (int row = 0; row < neuron[i]; row++) {
            for (int col = 0; col < neuron[i+1]; col++) {
                // w_fcl[i].data[row][col]
                w_fcl[i].data[row][col] = WEIGHTINIT_RandNormal(0.0, std_dev);
            }
        }

        // Init Bias bằng 0
        for (int j = 0; j < neuron[i+1]; j++) {
            b_fcl->data[i][j] = 0.0;
        }
    }
    printf("Khoi tao Weights FCL thanh cong (He Init).\n");
}

// Data
void DATA_FileRead(char *filename, Tensor **z, Matrix *y)
{
    if(filename == NULL || z == NULL || y == NULL) return;

    uint8_t buffer[BUFFER_LEN];
    int channel, picture, row, collumn;
    FILE *fp;

    fp = fopen(filename, "rb");
    if(fp == NULL) return;

    picture = 0;

    while(fread(buffer, 1, BUFFER_LEN, fp) == BUFFER_LEN && (picture++) < DATASET)
    {
        for(int k=0; k<LABELS; k++) y->data[picture][k] = 0;
        
        if(buffer[0] < LABELS) 
            y->data[picture][(int)buffer[0]] = 1.0;
        
        for(int index = 0 ; index < BUFFER_LEN -1; index++)
            z[picture]->data[index] = (double)buffer[index + 1];

        // for(channel = 0; channel < 3; channel++)
        // {
        //     for(row = 0; row < PIXELROW; row++)
        //     {
        //         for(collumn = 0; collumn < PIXELCOL; collumn++)
        //         {
        //             int index = (channel * PIXELROW * PIXELCOL) + (row * PIXELCOL) + collumn;
        //             z[picture]->data[index] = (double)buffer[index + 1];
        //         }
        //     }
        // }
    }
    return;
}

void DATA_Standardization(Tensor **z, int dataset_size)
{
    // Duyệt qua toàn bộ ảnh trong dataset
    for(int i = 0; i < dataset_size; i++)
    {
        // Duyệt qua từng phần tử trong Tensor ảnh (32x32x3 = 3072 pixels)
        // Lưu ý: z[i] là Tensor của ảnh thứ i
        // size của tensor có thể lấy từ biến global hoặc tính lại
        int total_pixels = 3 * 32 * 32; 

        for(int k = 0; k < total_pixels; k++)
        {
            // Cách 1: Min-Max Scaling (Về khoảng 0 -> 1) - Khuyên dùng cho ReLU
            z[i]->data[k] = z[i]->data[k] / 255.0;

            // Cách 2: Mean Normalization (Về khoảng -1 -> 1)
            // z[i]->data[k] = (z[i]->data[k] / 127.5) - 1.0;
        }
    }
    printf("Da chuan hoa du lieu (Standardization) ve [0, 1].\n");
}

// Loss
double LOSS_CrossEntropy(double y_pre, double y_output)
{
    return y_output*log(y_pre) + (1 - y_output)*log(1 - y_pre);
}

// Convo
void CONV_Convo_Acti(Tensor z_conv, Tensor *a_conv, Tensor w_conv, double b_convo, int channel)
{
    if(a_conv == NULL) return;

    double z, map[9];
    int index, index_;
    
    for(int j = 0; j < z_conv.collumn * z_conv.row; j++)
    {
        z = b_convo;

        for(int i = 0; i < z_conv.depth; i++)
        {
            index_ = j + i * z_conv.collumn * z_conv.row;

            for(int  k = 0; k < 9; k++)
            {
                int index = index_ + z_conv.collumn * ((k / 3) - 1) + (k % 3 - 1); 

                if(index > (i + 1) * z_conv.collumn * z_conv.row - 1 || index < i * z_conv.collumn * z_conv.row || index / z_conv.collumn != ((index_ / z_conv.collumn + ((k / 3) - 1)))) map[k] = 0.0;
                else map[k] = z_conv.data[index];

                z += w_conv.data[i * w_conv.collumn * w_conv.row + k] * map[k]; 
            }
        }
        a_conv->data[j + a_conv->collumn*a_conv->row*channel] = ACTIVATION_ReLU(z);
    }
}

double CONV_MaxPool_Largest(double a1, double a2, double a3, double a4)
{
    a1 = (a1 > a2) ? a1 : a2;
    a3 = (a3 > a4) ? a3 : a4;
    return (a1 > a3) ? a1 : a3;
}

void CONV_Maxpool(Tensor a_conv, Tensor *z_conv, int channel)
{
    for(int i = channel * a_conv.collumn * a_conv.row; i < a_conv.collumn * a_conv.row * (channel + 1); i += 2 + ((i+2)/a_conv.collumn - i/a_conv.collumn) * a_conv.collumn)
        z_conv->data[i / (2 * a_conv.collumn) * a_conv.collumn / 2 + (i % (2 * a_conv.collumn) / 2)] = CONV_MaxPool_Largest(a_conv.data[i], a_conv.data[i + 1], a_conv.data[i + a_conv.collumn], a_conv.data[i + a_conv.collumn + 1]);
}

void CONV_FeedForward(Tensor ***z_conv, Tensor ***a_conv, Tensor **w_conv, Matrix b_convo, double **channel)
{
    if(z_conv == NULL || *z_conv == NULL || **z_conv == NULL) return;
    if(a_conv == NULL || *a_conv == NULL || **a_conv == NULL) return;
    if(w_conv == NULL || *w_conv == NULL) return;
    if(channel == NULL || *channel == NULL) return;

    for(int i = 0; i < LAYER_CONV - 1; i++)
    {
        for(int j = 0; j < DATASET; j++)
        {
            for(int k = 0; k < (int)channel[i + 1][2]; k++)
            {
                CONV_Convo_Acti(*z_conv[i][j], a_conv[i][j], w_conv[i][k], b_convo.data[i][k], k);
                CONV_Maxpool(*a_conv[i][j], z_conv[i + 1][j], k);
            }
        }
    }
}

void CONV_Backprop(Tensor ***a, Tensor ***z, Tensor **w, Tensor **e)
{
    
}

// Trans
void TRANS_Flattening(Tensor **z_conv_last, Matrix *z_fcl_input)
{
    if(!z_conv_last || !z_fcl_input) return;

    for(int i = 0; i < DATASET; i++)
    {
        for(int j = 0; j < z_conv_last[i]->collumn*z_conv_last[i]->row*z_conv_last[i]->depth; j++)
            z_fcl_input->data[i][j] = z_conv_last[i]->data[j];
    }
}

// FCL
// Sửa prototype: Nhận con trỏ cho tất cả các ma trận, thêm Bias
void FCL_Linear(Matrix *a_pre, Matrix *z, Matrix *w, double *b)
{
    if (b == NULL || !a_pre || !z || !w) return;

    MATRIX_Mul(a_pre, w, &z); 

    for(int i = 0; i < z->row; i++)
    {
        for(int j = 0; j < z->col; j++)
            z->data[i][j] += b[j];
    }
}

void FCL_ActivationLayer(Matrix *z, Matrix *a, int layer)
{
    if(!z || !a) return;

    for(int i = 0; i < z->row; i++)
    {
        if(layer == LAYER_FCL - 1) ACTIVATION_Softmax_Row(z->data[i], a->data[i], z->col);
        else
        {
        for(int j = 0; j < z->col; j++)
            a->data[i][j] = ACTIVATION_ReLU(z->data[i][j]);
        }
    }
}

void FCL_FeedForward(Matrix **z_fcl, Matrix **a_fcl, Matrix *w, Matrix *y_pre, Matrix b_fcl, double *neuron)
{
    if(!z_fcl || !*z_fcl) return;
    if(!a_fcl || !*a_fcl) return;
    if(!w || !y_pre || !neuron) return;

    for(int i = 0; i < LAYER_FCL - 1; i++)
    {
        if(i == 0) FCL_Linear(z_fcl[i], z_fcl[i + 1], &w[i], b_fcl.data[i]);
        else FCL_Linear(a_fcl[i - 1], z_fcl[i + 1], &w[i], b_fcl.data[i]);
        FCL_ActivationLayer(z_fcl[i + 1], a_fcl[i], i + 1);
    }
}

void FCL_Backprop(Matrix *a, Matrix **e, Matrix *w, Matrix *z, Matrix *b, double *neuron)
{
    Matrix *w_t, *a_t;

    w_t = malloc(SIZE);
    a_t = malloc(SIZE);

    for(int i = LAYER_FCL - 2; i > 0; i--)
    {
        MATRIX_Init(w[i].row, w[i].col, &w_t);
        MATRIX_SetElement(w[i].data, &w_t);
        MATRIX_trans(&w_t);
        MATRIX_Mul(w_t, e[i + 1], &e[i]);

        for(int j = 0; j < DATASET; j++)
        {
            for(int k = 0; k < (int)neuron[i]; k++)
            {
                if(i == LAYER_FCL - 2) ;
                else e[i]->data[j][k] *= ACTIVATION_ReLU(z[i].data[i][j]);
            }
        }
    }
}

// Main
int main()
{
    Matrix *z_fcl, *a_fcl, *w_fcl, *e_fcl, y_output, y_predict, b_fcl, b_conv;  
    Tensor ***z_conv, ***a_conv, **w_conv, **e_conv;
    double *neuron, **channel;
    int *pooling;

    z_fcl = malloc(LAYER_FCL * sizeof(Matrix*));
    a_fcl = malloc((LAYER_FCL - 1) * sizeof(Matrix*));
    w_fcl = malloc((LAYER_FCL - 1) * sizeof(Matrix*));
    e_fcl = malloc((LAYER_FCL - 1) * sizeof(Matrix*));
    b_fcl.data = malloc((LAYER_FCL - 1) * sizeof(double*));

    z_conv = malloc(LAYER_CONV * sizeof(Tensor**));
    a_conv = malloc((LAYER_CONV - 1) * sizeof(Tensor**));
    w_conv = malloc((LAYER_CONV - 1) * sizeof(Tensor**));
    e_conv = malloc((LAYER_CONV - 1) * sizeof(Tensor**));
    b_conv.data = malloc((LAYER_CONV - 1) * sizeof(double*));
    pooling = malloc(LAYER_CONV * sizeof(int));

    neuron = malloc(LAYER_FCL * sizeof(double));
    channel = malloc(LAYER_CONV * sizeof(double*));

    y_output.data = malloc(DATASET * sizeof(double*));
    y_predict.data = malloc(DATASET * sizeof(double*));

    // Channel and Label
    for(int i = 0; i < LAYER_CONV; i++)
        channel[i] = malloc(3 * sizeof(double)); // channel[i][1]: row, [2]: collumn, [3]: depth
    
    channel[0][0] = 32;
    channel[0][1] = 32;
    channel[0][2] = 3;

    channel[1][0] = 16;
    channel[1][1] = 16;
    channel[1][2] = 32;

    channel[2][0] = 8;
    channel[2][1] = 8;
    channel[2][2] = 64;

    channel[3][0] = 4;
    channel[3][1] = 4;
    channel[3][2] = 128;

    neuron[0] = 2048;
    neuron[1] = 512;
    neuron[2] = 128;
    neuron[3] = 10;

    // Label
    for(int i = 0; i < DATASET; i++)
    {
        y_output.data[i] = malloc(LABELS * sizeof(double*));
        y_predict.data[i] = malloc(LABELS * sizeof(double*));
    }

    // FCL 
    for(int i = 0; i < LAYER_FCL; i++)
    {
        z_fcl[i].data = malloc(DATASET * sizeof(double*));
        z_fcl[i].row = DATASET;
        z_fcl[i].col = neuron[i];
        for(int j = 0; j < DATASET; j++)
            z_fcl[i].data[j] = malloc(neuron[i] * sizeof(double));
    }

    for(int i = 0; i < LAYER_FCL - 1; i++)
    {
        a_fcl[i].data = malloc(DATASET * sizeof(double*));
        a_fcl[i].row = DATASET;
        a_fcl[i].col = neuron[i + 1];
        for(int j = 0; j < DATASET; j++)
            a_fcl[i].data[j] = malloc(neuron[i + 1] * sizeof(double));
    }

    for(int i = 0; i < LAYER_FCL - 1; i++)
    {
        w_fcl[i].data = malloc(neuron[i] * sizeof(double*));
        w_fcl[i].row = neuron[i];
        w_fcl[i].col = neuron[i + 1];
        for(int j = 0; j < neuron[i]; j++)
            w_fcl[i].data[j] = malloc(neuron[i + 1] * sizeof(double));
    }

    for(int i = 0; i < LAYER_FCL - 1; i++)
    {
        e_fcl[i].data = malloc(DATASET * sizeof(double*));
        e_fcl[i].row = DATASET;
        e_fcl[i].col = neuron[i + 1];
        for(int j = 0; j < DATASET; j++)
            e_fcl[i].data[j] = malloc(neuron[i + 1] * sizeof(double));
    }

    for(int i = 0; i < LAYER_FCL - 1; i++)
        b_fcl.data[i] = malloc(neuron[i + 1] * sizeof(double));

    // CONV
    for(int i = 0; i < LAYER_CONV; i++)
    {
        z_conv[i] = malloc(DATASET * sizeof(Tensor*));
        for(int j = 0; j < DATASET; j++)
        {
            z_conv[i][j] = malloc(sizeof(Tensor));
            z_conv[i][j]->data = malloc(TENSOR_TensorSize(channel[i][0], channel[i][1], channel[i][2]) * sizeof(double));
            z_conv[i][j]->collumn = channel[i][0];
            z_conv[i][j]->row = channel[i][1];
            z_conv[i][j]->depth = channel[i][2];
        }
    }

    for(int i = 0; i < LAYER_CONV - 1; i++)
    {
        a_conv[i] = malloc(DATASET * sizeof(Tensor*));
        for(int j = 0; j < DATASET; j++)
        {
            a_conv[i][j] = malloc(sizeof(Tensor));
            a_conv[i][j]->data = malloc(TENSOR_TensorSize(channel[i + 1][0], channel[i + 1][1], channel[i + 1][2]) * sizeof(double));
            a_conv[i][j]->collumn = channel[i + 1][0];
            a_conv[i][j]->row = channel[i + 1][1];
            a_conv[i][j]->depth = channel[i + 1][2];
        }
    }

    for(int i = 0; i < LAYER_CONV - 1; i++)
    {
        w_conv[i] = malloc(channel[i + 1][2] * sizeof(Tensor));
        for(int j = 0; j < channel[i + 1][2]; j++)
        {
            w_conv[i][j].data = malloc(TENSOR_TensorSize(3, 3, channel[i][2]) * sizeof(double));
            w_conv[i][j].collumn = 3;
            w_conv[i][j].row = 3;
            w_conv[i][j].depth = channel[i][2];
        }
    }

    for(int i = 0; i < LAYER_CONV - 1; i++)
    {
        e_conv[i] = malloc(DATASET * sizeof(Tensor*));
        for(int j = 0; j < DATASET; j++)
        {
            e_conv[i][j].data = malloc(TENSOR_TensorSize(channel[i + 1][0], channel[i + 1][1], channel[i + 1][2]) * sizeof(double));
            e_conv[i][j].collumn = channel[i + 1][0];
            e_conv[i][j].row = channel[i + 1][1];
            e_conv[i][j].depth = channel[i + 1][2];
        }
    }

    for(int i = 0; i < LAYER_CONV - 1; i++)
        b_conv.data[i] = malloc(channel[i+1][2] * sizeof(double));

    for(int i = 0; i < LAYER_CONV; i++)
        pooling[i] = 2;
}