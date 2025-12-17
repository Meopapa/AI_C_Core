#ifndef ACTIVATION_H
#define ACTIVATION_H

static inline double ACTIVATION_Sigmoid(double z);
double SOFTMAX_FindMax(double *row, int length);
double SOFTMAX_CalculateSumExp(double *row, int length, double max_val); 
static inline double SOFTMAX_ComputeValue(double val, double max_val, double sum_exp); 
static inline double ACTIVATION_ReLU(double z);

#endif 