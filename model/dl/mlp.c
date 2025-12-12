#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "D:\AI\src\matrix.c"

#define DATASET 768
#define FEATURES 8
#define LAYER 4
#define LABELS 1
#define STRLEN 2048
#define EPOCH 200

// Read Dataset
void CSV_Read(char* filename, double **x, double *y);

// Normalization 
void Data_Standardization(double **x, int rows, int cols);

// Initialize
double Init_Xavier(int fan_in, int fan_out);
double Init_He(int fan_in);
double Rand_Normal();

// MLP 
double MLP_ReLU(double z);
double MLP_Sigmoid(double z);

void MLP_FeedForward(double ***z, double ***a, double *y_pre, double ***w, double **b, int *neuron);
double MLP_LossSigmoid(double y_pre, double y);
void MLP_Bias(Matrix *z, double *b);

void REGU_L2();

void MLP_Train();
void MLP_Backprop();

int MATRIX_MatrixTypeConvert(double **mx, int row, int collumn, Matrix *matrix);
//-----------------------------------------------------------------------------------------//

void CSV_Read(char* filename, double **x, double *y)
{
    if(x == NULL || *x == NULL || y == NULL)
    {
        printf("Loi truyen con tro");
        return;
    }

    char buffer[STRLEN], *token;
    double value[FEATURES];
    int collumn, row;
    FILE *fp;

    row = 0;

    fp = fopen(filename, "r");
    if(fp == NULL)
    {
        printf("Khong mo duoc file");
        return;
    }

    fgets(buffer, sizeof(buffer), fp);
    while(fgets(buffer, sizeof(buffer), fp))
    {
        if(buffer[0] == '\n' || buffer[0] == '\0') continue;
        buffer[strlen(buffer) - 1] = '\0';

        collumn = 0;

        token = strtok(buffer, ",");
        value[0] = atof(token);

        for(int i = 1; i < FEATURES; i++)
        {
            token = strtok(NULL, ",");
            value[i] = atof(token);
        }

        token = strtok(NULL, ",");
        y[row] = atof(token);

        for(int i = 0; i < FEATURES; i++)
        {
            x[row][i] = value[i];
        }

        row++;
    }
    return;
}

void Data_Standardization(double **x, int rows, int cols)
{
    // Duyệt qua từng cột (feature)
    for (int j = 0; j < cols; j++)
    {
        double mean = 0.0;
        double sum = 0.0;
        double sd = 0.0;

        // 1. Tính giá trị trung bình (Mean)
        for (int i = 0; i < rows; i++)
        {
            sum += x[i][j];
        }
        mean = sum / rows;

        // 2. Tính độ lệch chuẩn (Standard Deviation)
        for (int i = 0; i < rows; i++)
        {
            sd += pow(x[i][j] - mean, 2);
        }
        sd = sqrt(sd / rows);

        // Tránh chia cho 0 nếu cột đó toàn giá trị giống nhau
        if (sd < 1e-9) sd = 1.0;

        // 3. Áp dụng công thức: (x - mean) / sd
        for (int i = 0; i < rows; i++)
        {
            x[i][j] = (x[i][j] - mean) / sd;
        }
    }
    printf("Da chuan hoa du lieu (Standardization) xong.\n");
}

// Hàm sinh số ngẫu nhiên theo phân phối chuẩn N(0, 1)
// Sử dụng thuật toán Box-Muller Transform
double Rand_Normal() 
{
    double u1 = ((double)rand() / RAND_MAX);
    double u2 = ((double)rand() / RAND_MAX);
    
    // Tránh log(0)
    if (u1 < 1e-10) u1 = 1e-10;
    
    // Z = sqrt(-2 * ln(u1)) * cos(2 * pi * u2)
    return sqrt(-2.0 * log(u1)) * cos(2.0 * 3.1415926535 * u2);
}

// 1. He Initialization (Cho ReLU)
// Trả về số ngẫu nhiên có độ lệch chuẩn sqrt(2/n)
double Init_He(int fan_in) 
{
    return Rand_Normal() * sqrt(2.0 / (double)fan_in);
}

// 2. Xavier Initialization (Cho Sigmoid)
// Trả về số ngẫu nhiên Uniform trong khoảng [-limit, limit]
double Init_Xavier(int fan_in, int fan_out) 
{
    double limit = sqrt(6.0 / (double)(fan_in + fan_out));
    double random_0_1 = (double)rand() / RAND_MAX;
    return (random_0_1 * 2.0 * limit) - limit;
}

double MLP_ReLU(double z)
{
    return (z > 0) ? z : 0;
}

double MLP_Sigmoid(double z)
{
    return 1.0 / (1.0 + exp(- z));
} 

void MLP_Bias(Matrix *z, double *b)
{
    for(int i = 0; i < z->row; i++) 
    {
        for(int j = 0; j < z->col; j++) 
            z->data[i][j] += b[j];
    }
}

int MATRIX_MatrixTypeConvert(double **mx, int row, int collumn, Matrix *matrix)
{
    if( mx == NULL || *mx == NULL || matrix == NULL) return 0;

    matrix->col = collumn;

    matrix->row = row;

    matrix->data = mx;
    
    return 1;
}

void MLP_FeedForward(double ***z, double ***a, double *y_pre, double ***w, double **b, int *neuron)
{
    if(z == NULL || *z == NULL || **z == NULL) {printf("z error"); return;}
    if(neuron == NULL || y_pre == NULL || b == NULL || *b == NULL) {printf("neuron or y_pre or b error"); return;}
    if(a == NULL || *a == NULL || **a == NULL) {printf("a error"); return;}
    if(w == NULL || *w == NULL || **w == NULL) {printf("w error"); return;}

    Matrix *a_pre, *w_layer, *z_next;

    a_pre = malloc(SIZE);
    w_layer = malloc(SIZE);
    z_next = malloc(SIZE);

    if( a_pre == NULL || w_layer == NULL || z_next == NULL )
    {
        printf("Cap phat loi roi\n");
        return;
    }

    MATRIX_MatrixTypeConvert(z[0], DATASET, neuron[0], a_pre);
    MATRIX_MatrixTypeConvert(w[0], neuron[0], neuron[1], w_layer);
    MATRIX_MatrixTypeConvert(z[1], DATASET, neuron[1], z_next);

    // for(int i = 0; i < a_pre->row; i++)
    // {
    //     for(int j = 0; j < a_pre->col; j++)
    //         printf("%f ", a_pre->data[i][j]);
    // }

    MATRIX_Mul(a_pre, w_layer, &z_next);

    MLP_Bias(z_next, b[0]);

    for(int i = 0; i < DATASET; i++)
    {
        for(int j = 0; j < neuron[1]; j++)
            a[0][i][j] = MLP_ReLU(z[1][i][j]);
    }

    MATRIX_MatrixTypeConvert(a[0], DATASET, neuron[1], a_pre);
    MATRIX_MatrixTypeConvert(w[1], neuron[1], neuron[2], w_layer);    
    MATRIX_MatrixTypeConvert(z[2], DATASET, neuron[2], z_next);

    MATRIX_Mul(a_pre, w_layer, &z_next);

    MLP_Bias(z_next, b[1]);

    for(int i = 0; i < DATASET; i++)
    {
        for(int j = 0; j < neuron[2]; j++)
            a[1][i][j] = MLP_ReLU(z[2][i][j]);
    }
    
    MATRIX_MatrixTypeConvert(a[1], DATASET, neuron[2], a_pre);
    MATRIX_MatrixTypeConvert(w[2], neuron[2], neuron[3], w_layer);    
    MATRIX_MatrixTypeConvert(z[3], DATASET, neuron[3], z_next);

    MATRIX_Mul(a_pre, w_layer, &z_next);

    MLP_Bias(z_next, b[2]);

    for(int i = 0; i < DATASET; i++)
    {
        for(int j = 0; j < neuron[3]; j++)
            y_pre[i] = MLP_Sigmoid(z[3][i][j]);
    }

    a_pre->data = NULL;
    w_layer->data = NULL;
    z_next->data = NULL;

    free(a_pre);
    free(w_layer);
    free(z_next);

    return;
}

double MLP_LossSigmoid(double y_pre, double y)
{
    return -(y * log(y_pre) + (1-y) * log(1 - y_pre));
}

void MLP_Backprop(double ***z, double ***w, double ***a, double *y, double *y_pre, int *neuron)
{
    if(z == NULL || *z == NULL || **z == NULL) {printf("z error"); return;}
    if(neuron == NULL || y_pre == NULL || y == NULL) {printf("neuron or y_pre or y error"); return;}
    if(a == NULL || *a == NULL || **a == NULL) {printf("a error"); return;}
    if(w == NULL || *w == NULL || **w == NULL) {printf("w error"); return;}

    double ***dw, **db, ***e, *mx_tr, lr, loss;
    Matrix *e_pre, *w_cur, *e_cur, *w_gd, *b_gd;

    e_pre = malloc(SIZE);
    w_cur = malloc(SIZE);
    e_cur = malloc(SIZE);
    w_gd = malloc(SIZE);
    b_gd = malloc(SIZE);

    if(e_pre == NULL || e_cur == NULL || w_cur == NULL || w_gd == NULL || b_gd == NULL) return;

    lr = 0.005;
    loss = 0.0;

    dw = malloc((LAYER - 1) * sizeof(double**));
    for(int i = 0; i < LAYER - 1; i++)
    {
        dw[i] = malloc(neuron[i] * sizeof(double*));
        for(int j = 0; j < neuron[i]; j++)
            dw[i][j] = malloc(neuron[i + 1] * sizeof(double));
    }

    db = malloc((LAYER - 1) * sizeof(double*));
    for(int i = 0; i < LAYER - 1; i++)
        db[i] = malloc(neuron[i + 1]);

    e = malloc((LAYER - 1) * sizeof(double**));
    for(int i = 0; i < LAYER - 1; i++)
    {
        e[i] = malloc(DATASET * sizeof(double*));
        for(int j = 0; j < DATASET; j++)
            e[i][j] = malloc(neuron[i + 1] * sizeof(double));
    }

        for(int i = 0; i < DATASET; i++)
        {
            for(int j = 0; j < neuron[3]; j++)
                e[2][i][j] = (2.0 / DATASET) * (y[i] - y_pre[i]) * MLP_Sigmoid(z[3][i][j]) * (1 - MLP_Sigmoid(z[3][i][j])); 
        }

        for(int i = LAYER - 3; i >= 0; i--)
        {
            MATRIX_MatrixTypeConvert(e[i], DATASET, neuron[i+1], e_pre);
            MATRIX_MatrixTypeConvert(e[i + 1], DATASET, neuron[i+2], e_cur);
            MATRIX_MatrixTypeConvert(w[i + 1], neuron[i+1], neuron[i+2], w_cur);

            mx_tr = MATRIX_trans(&w_cur);

            MATRIX_Mul(e_cur, mx_tr, &e_pre);
        }

        MATRIX_MatrixTypeConvert(z[0], DATASET, neuron[0], e_pre);
        MATRIX_MatrixTypeConvert(e[1], DATASET, neuron[1], e_cur);
        MATRIX_MatrixTypeConvert(dw[0], neuron[0], neuron[1], w_gd);

        mx_tr = MATRIX_trans(&e_pre);

        MATRIX_Mul(e_pre, e_cur, &w_gd);

        for(int i = 0; i < LAYER - 2; i++)
        {
            MATRIX_MatrixTypeConvert(a[i], DATASET, neuron[i+1], e_pre);
            MATRIX_MatrixTypeConvert(e[i + 1], DATASET, neuron[i+2], e_cur);
            MATRIX_MatrixTypeConvert(dw[i + 1], neuron[i+1], neuron[i+2], w_gd);

            mx_tr = MATRIX_trans(&e_pre);

            MATRIX_Mul(e_pre, e_cur, &w_gd);
        }

        for(int i = 0; i < LAYER - 1; i++)
        {
            MATRIX_MatrixTypeConvert(dw[i], neuron[i], neuron[i+1], w_gd);
            MATRIX_MatrixTypeConvert(w[i], neuron[i], neuron[i+1], w_cur);

            MATRIX_ScalarMul(-lr, &w_gd);

            MATRIX_Add(w_cur, w_gd, &w_cur);
        }
        
        e_cur = NULL;
        e_pre = NULL;
        w_cur = NULL;
        w_gd = NULL;
        b_gd = NULL;

        free(e_cur);
        free(e_pre);
        free(w_cur);
        free(w_gd);
        free(b_gd);
}

int main(int agrc, char* agrv[])
{
    double ***z, *y, ***a, *y_pre, ***w, **b;
    char* filename;
    int *neuron;

    srand(time(NULL));

    neuron = malloc(LAYER * sizeof(int));
    neuron[0] = FEATURES;
    for(int i = 1; i < LAYER - 1; i++)
    {
        printf("Nhap so neuron cho lop an thu %d: ", i);
        scanf("%d", &neuron[i]);
        getc(stdin);
    }
    neuron[LAYER - 1] = LABELS;

    y = malloc(DATASET * sizeof(double));
    y_pre = malloc(DATASET * sizeof(double));
    b = malloc((LAYER - 1) * sizeof(double*));
    z = malloc(LAYER * sizeof(double**));
    a = malloc((LAYER - 2) * sizeof(double**));
    w = malloc((LAYER - 1) * sizeof(double**));

    for(int i = 0; i < LAYER; i++)
    {
        z[i] = malloc(DATASET * sizeof(double*));
        for(int j = 0; j < DATASET; j++)
            z[i][j] = malloc(neuron[i] * sizeof(double));
    }

    for(int i = 0; i < LAYER - 1; i++)
    {
        w[i] = malloc(neuron[i] * sizeof(double*));
        for(int j = 0; j < neuron[i]; j++)
            w[i][j] = malloc(neuron[i + 1] * sizeof(double));
    }

    for(int i = 0; i < LAYER - 2; i++)
    {
        a[i] = malloc(DATASET * sizeof(double*));
        for(int j = 0; j < DATASET; j++)
            a[i][j] = malloc(neuron[i + 1] * sizeof(double));
    }

    for(int i = 0; i < LAYER - 1; i++)
        b[i] = malloc(neuron[i+1] * sizeof(double));

    if(z == NULL || *z == NULL || **z == NULL) printf("z error");
    if(y == NULL || y_pre == NULL || b == NULL || *b == NULL) printf("y or y_pre or b error");
    if(a == NULL || *a == NULL || **a == NULL) printf("a error");
    if(w == NULL || *w == NULL || **w == NULL) printf("w error");

    // 1. Khởi tạo Z, Y, Y_pre bằng 0
    for(int i = 0; i < LAYER; i++)
    {
        for(int j = 0; j < DATASET; j++)
        {
            for(int k = 0; k < neuron[i]; k++)
                z[i][j][k] = 0.0;
            y[j] = 0.0;
            y_pre[j] = 0.0;
        }
    }

    // 2. Khởi tạo Trọng số W (Dùng thuật toán He & Xavier)
    for(int i = 0; i < LAYER - 1; i++) 
    {
        int fan_in = neuron[i];      // Số neuron lớp hiện tại
        int fan_out = neuron[i + 1]; // Số neuron lớp kế tiếp

        for(int j = 0; j < fan_in; j++)
        {
            for(int k = 0; k < fan_out; k++)
            {
                if (i < LAYER - 2) {
                    // Các lớp ẩn (Hidden Layers) dùng ReLU -> Dùng He Init
                    w[i][j][k] = Init_He(fan_in);
                } else {
                    // Lớp cuối cùng nối ra Output dùng Sigmoid -> Dùng Xavier Init
                    w[i][j][k] = Init_Xavier(fan_in, fan_out);
                }
            }
        }
    }

    // 3. Khởi tạo Bias bằng 0
    for(int i = 0; i < LAYER - 1; i++)
    {
        for(int j = 0; j < neuron[i + 1]; j++)
            b[i][j] = 0.0;
    }
    
    // 4. Reset ma trận A về 0
    for(int i = 0; i < LAYER - 2; i++)
    {
        for(int j = 0; j < DATASET; j++)
        {
            for(int k = 0; k < neuron[i + 1]; k++)
                a[i][j][k] = 0.0;
        }
    }

    filename = "D:\\AI\\data\\mlp_diabetes.csv";

    CSV_Read(filename, z[0], y);

    // for(int i = 0; i < DATASET; i++)
    // {
    //     for(int k = 0; k < neuron[i]; k++)
    //         printf("%f ", z[1][i][k]);
    //     printf("\n");
    // }

    printf("Doc xong data\n");

    Data_Standardization(z[0], DATASET, FEATURES);
    for(int i = 0; i < EPOCH; i++)
    {
        MLP_FeedForward(z, a, y_pre, w, b, neuron);
        MLP_Backprop(z, w, a, y, y_pre, neuron);
    }
    // for(int j = 0; j < DATASET; j++)
    // {
        // for(int k = 0; k < neuron[0]; k++)
        //     printf("%f ", z[0][j][k]);
        // printf("\n");

        // printf("%f, %f\n", y[j], y_pre[j]);

    //     for(int k = 0; k < neuron[2]; k++)
    //         printf("%f\n", a[1][j][k]);
    // }

    // printf("Tinh xong feedforward\n");
}