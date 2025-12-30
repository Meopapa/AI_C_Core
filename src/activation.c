#include <stdio.h>
#include <math.h>
#include <float.h>
#include "../lib/activation.h"

static inline double ACTIVATION_Sigmoid(double z)
{
    return 1.0 / (1.0 + exp(-z));
}

double ACTIVATION_Softmax_FindMax(double *row, int length) 
{
    double max_val = -DBL_MAX; 
    for(int j = 0; j < length; j++)
        if (row[j] > max_val) max_val = row[j];
    return max_val;
}

double ACTIVATION_Softmax_CalculateSumExp(double *row, int length, double max_val) 
{
    double sum = 0.0;
    for(int j = 0; j < length; j++) 
        sum += exp(row[j] - max_val);
    return sum;
}

static inline double ACTIVATION_Softmax_ComputeValue(double val, double max_val, double sum_exp) 
{
    return exp(val - max_val) / sum_exp;
}

void ACTIVATION_Softmax_Row(double *z_row, double *a_row, int length)
{
    // 1. Tìm Max (để ổn định số học, tránh tràn số khi exp)
    double max_val = SOFTMAX_FindMax(z_row, length);

    // 2. Tính tổng exp
    double sum_exp = SOFTMAX_CalculateSumExp(z_row, length, max_val);

    // 3. Tính từng phần tử
    for(int j = 0; j < length; j++) {
        a_row[j] = SOFTMAX_ComputeValue(z_row[j], max_val, sum_exp);
    }
}

static inline double ACTIVATION_ReLU(double z)
{
    return (z > 0.0) ? z : 0.0;
}