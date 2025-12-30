#ifndef ACTIVATION_H
#define ACTIVATION_H

static inline double ACTIVATION_Sigmoid(double z);
double ACTIVATION_Softmax_FindMax(double *row, int length);
double ACTIVATION_Softmax_CalculateSumExp(double *row, int length, double max_val); 
static inline double ACTIVATION_Softmax_ComputeValue(double val, double max_val, double sum_exp); 
void ACTIVATION_Softmax_Row(double *z_row, double *a_row, int length);
static inline double ACTIVATION_ReLU(double z);

#endif 