#ifndef MATRIX_H
#define MATRIX_H

#include <stdio.h>

typedef struct Matrix
{
    int row;
    int col;
    double** data;
}Matrix;

#define SIZE sizeof(Matrix)

void MATRIX_Create(int row, int column, Matrix* matrix);
void MATRIX_Free(Matrix* matrix);
Matrix* MATRIX_Add(Matrix* matrix_1, Matrix* matrix_2);
Matrix* MATRIX_Mul(Matrix* matrix_left, Matrix* matrix_right);
Matrix* MATRIX_trans(Matrix matrix);
void MATRIX_SetElement(double** array);
double MATRIX_Get(Matrix* matrix);
void MATRIX_Print(Matrix* matrix);
double MATRIX_Determinant(Matrix* matrix);
//void MATRIX_Inverse();

Matrix* MATRIX_PointwiseMul(Matrix* matrix_1, Matrix* matrix_2);
void MATRIX_ScalarMul(int number, Matrix* matrix);

#endif