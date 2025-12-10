#ifndef OP_H
#define OP_H

// Operation for vector
void OPER_VecAdd(double* vector_1, double* vector_2, double* vector_sum, int features);
void OPER_VecSub(double* vector_minuend, double* vector_subtrahend, double* vector_differ, int features);
double OPER_VecMul(double* vector_hori, double* vector_verti, double** vector_mul, int features);
void OPER_VecTrans(double* vector_hori, double** vector_verti, double* vector_hori_2, int features);
void OPER_VecMulNum(double* vector_hori, double** vector_verti, int features, double number);

#endif