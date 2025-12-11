#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include "D:\AI\src\matrix.c"

#define DATASET 768
#define FEATURES 8
#define LAYER 4
#define LABELS 1
#define STRLEN 2048

// Read Dataset
void CSV_Read(char* filename, double **x, double *y);

// Normalization 
void Data_Standardization(double **x, int rows, int cols);

// MLP 
double MLP_ReLU(double z);
double MLP_Sigmoid(double z);

void MLP_FeedForward();
void MLP_Loss();
void MLP_Activation();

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

double MLP_ReLU(double z)
{
    return (z > 0) ? z : 0;
}

double MLP_Sigmoid(double z)
{
    return 1.0 / (1.0 + exp(- z));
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
    printf("Helo\n");

    if(z == NULL || *z == NULL || **z == NULL) {printf("z error"); return;}
    if(neuron == NULL || y_pre == NULL || b == NULL || *b == NULL) {printf("neuron or y_pre or b error"); return;}
    if(a == NULL || *a == NULL || **a == NULL) {printf("a error"); return;}
    if(w == NULL || *w == NULL || **w == NULL) {printf("w error"); return;}

    printf("ngol\n");

    Matrix *a_pre, *w_layer, *z_next;

    a_pre = malloc(SIZE);
    w_layer = malloc(SIZE);
    z_next = malloc(SIZE);

    if( a_pre == NULL || w_layer == NULL || z_next == NULL )
    {
        printf("Cap phat loi roi\n");
        return;
    }

    printf("bat dau feedforward\n");

    MATRIX_MatrixTypeConvert(z[0], DATASET, neuron[0], a_pre);
    MATRIX_MatrixTypeConvert(w[0], neuron[0], neuron[1], w_layer);
    MATRIX_MatrixTypeConvert(z[1], DATASET, neuron[1], z_next);

    // for(int i = 0; i < a_pre->row; i++)
    // {
    //     for(int j = 0; j < a_pre->col; j++)
    //         printf("%f ", a_pre->data[i][j]);
    // }

    MATRIX_Mul(a_pre, w_layer, &z_next);

    for(int i = 0; i < DATASET; i++)
    {
        for(int j = 0; j < neuron[1]; j++)
            a[0][i][j] = MLP_ReLU(z[1][i][j]);
    }

    MATRIX_MatrixTypeConvert(a[0], DATASET, neuron[1], a_pre);
    MATRIX_MatrixTypeConvert(w[1], neuron[1], neuron[2], w_layer);    
    MATRIX_MatrixTypeConvert(z[2], DATASET, neuron[2], z_next);

    MATRIX_Mul(a_pre, w_layer, &z_next);

    for(int i = 0; i < DATASET; i++)
    {
        for(int j = 0; j < neuron[2]; j++)
            a[1][i][j] = MLP_ReLU(z[2][i][j]);
    }
    
    MATRIX_MatrixTypeConvert(a[1], DATASET, neuron[2], a_pre);
    MATRIX_MatrixTypeConvert(w[2], neuron[2], neuron[3], w_layer);    
    MATRIX_MatrixTypeConvert(z[3], DATASET, neuron[3], z_next);

    MATRIX_Mul(a_pre, w_layer, &z_next);

    for(int i = 0; i < DATASET; i++)
    {
        for(int j = 0; j < neuron[3]; j++)
            y_pre[i] = MLP_Sigmoid(z[3][i][j]);
    }

    free(a_pre);
    free(w_layer);
    free(z_next);

    return;
}

void MLP_Loss(){}

int main(int agrc, char* agrv[])
{
    double ***z, *y, ***a, *y_pre, ***w, **b;
    char* filename;
    int *neuron;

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
    w = malloc(LAYER * sizeof(double**));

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

    w[LAYER - 1] = malloc(neuron[LAYER - 2] * sizeof(double));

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

    for(int i = 0; i < LAYER; i++)
    {
        for(int j = 0; j < DATASET; j++)
        {
            for(int k = 0; k < neuron[i]; k++)
                z[i][j][k] = 0.0;
            y[j] = 0.0;
            y_pre[j] = 0.0;
        }

        for(int j = 0; j < neuron[i]; j++)
        {
            for(int k = 0; k < neuron[i + 1]; k++)
                w[i][j][k] = 1.0;
        }
    }

    for(int i = 0; i < LAYER - 1; i++)
    {
        for(int j = 0; j < neuron[i + 1]; j++)
            b[i][j] = 1.0;
    }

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

    printf("Doc xong data\n");

    // for(int j = 0; j < DATASET; j++)
    // {
    //     for(int k = 0; k < neuron[0]; k++)
    //         printf("%f ", z[0][j][k]);
    //     printf("\n");
    // }

    Data_Standardization(z[0], DATASET, FEATURES);

    MLP_FeedForward(z, a, y_pre, w, b, neuron);

    printf("Tinh xong feedforward\n");

    for(int i = 0; i < DATASET; i++)
        printf("%f ", y_pre[i]);
}