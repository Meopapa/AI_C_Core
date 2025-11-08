#ifndef OP_H
#define OP_H

// Operation for vector
void OPER_VecAdd(float* vector_1, float* vector_2, float* vector_sum, int features);
void OPER_VecSub(float* vector_minuend, float* vector_subtrahend, float* vector_differ, int features);
float OPER_VecMul(float* vector_hori, float* vector_verti, float** vector_mul, int features);
void OPER_VecTrans(float* vector_hori, float** vector_verti, float* vector_hori_2, int features);
void OPER_VecMulNum(float* vector_hori, float** vector_verti, int features, float number);

#endif