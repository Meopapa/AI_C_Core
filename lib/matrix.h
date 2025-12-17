#ifndef MATRIX_H
#define MATRIX_H

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

typedef struct Matrix
{
    int row;
    int col;
    double** data;
} Matrix;

// Macros
#define SIZE sizeof(Matrix)
#define L1 (32 * 1024)        // 32KB L1 Cache
#define L2 (256 * 1024)      // 256KB L2 Cache
#define ELEMENT sizeof(double)

// Function Prototypes
int MATRIX_Create(int row, int column, Matrix** matrix);
int MATRIX_Init(int row, int column, Matrix** matrix);
int MATRIX_Free(Matrix** matrix);
int MATRIX_SetElement(double** array, Matrix** matrix);
double MATRIX_Get(int x, int y, Matrix* matrix);
void MATRIX_Print(Matrix* matrix);

// Operations
int MATRIX_Add(Matrix* matrix_1, Matrix* matrix_2, Matrix** matrix_sum);
int MATRIX_Mul(Matrix* matrix_left, Matrix* matrix_right, Matrix** matrix_mul);
Matrix* MATRIX_trans(Matrix** matrix); // Returns pointer to new matrix
double MATRIX_Determinant(Matrix* matrix);
int MATRIX_ScalarMul(double number, Matrix** matrix); // Changed int to double
int MATRIX_SwapRow(Matrix** matrix, int row1, int row2);
double MATRIX_Trace(Matrix* matrix);

// Nhân từng phần tử (Hadamard product): m_out[i][j] = m1[i][j] * m2[i][j]
int MATRIX_PointwiseMul(Matrix* matrix_1, Matrix* matrix_2, Matrix** matrix_out);

#endif