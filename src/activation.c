#include <stdio.h>
#include <math.h>
#include <float.h>
#include "../lib/activation.h"

static inline double ACTIVATION_Sigmoid(double z)
{
    return 1.0 / (1.0 + exp(-z));
}

double SOFTMAX_FindMax(double *row, int length) 
{
    double max_val = -DBL_MAX; 
    for(int j = 0; j < length; j++)
        if (row[j] > max_val) max_val = row[j];
    return max_val;
}

double SOFTMAX_CalculateSumExp(double *row, int length, double max_val) 
{
    double sum = 0.0;
    for(int j = 0; j < length; j++) 
        sum += exp(row[j] - max_val);
    return sum;
}

static inline double SOFTMAX_ComputeValue(double val, double max_val, double sum_exp) 
{
    return exp(val - max_val) / sum_exp;
}

static inline double ACTIVATION_ReLU(double z)
{
    return (z > 0.0) ? z : 0.0;
}