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
#define L1 320 * 1024
#define L2 2048 * 1024
#define ELEMENT sizeof(double)

int MATRIX_Create(int row, int column, Matrix** matrix);
int MATRIX_Init(int row, int column, Matrix** matrix);
int MATRIX_Free(Matrix** matrix);
int MATRIX_Add(Matrix* matrix_1, Matrix* matrix_2, Matrix** matrix_sum);
int MATRIX_Mul(Matrix* matrix_left, Matrix* matrix_right, Matrix** matrix_mul);
Matrix* MATRIX_trans(Matrix** matrix);
int MATRIX_SetElement(double** array, Matrix** matrix);
double MATRIX_Get(int x, int y, Matrix* matrix);
void MATRIX_Print(Matrix* matrix);
double MATRIX_Determinant(Matrix* matrix);
//void MATRIX_Inverse();

Matrix* MATRIX_PointwiseMul(Matrix* matrix_1, Matrix* matrix_2);
int MATRIX_ScalarMul(int number, Matrix** matrix);

#endif