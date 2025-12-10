#include <stdio.h>
#include <stdlib.h>
#include "..\lib\operation.h"

void OPER_VecAdd(double* vector_1, double* vector_2, double* vector_sum, int features)
{
    if(features <= 0) return;

    if(vector_1 == NULL || vector_2 == NULL || vector_sum == NULL) return;

    for(int i = 0; i < features; i++)
    {
        vector_sum[i] = vector_1[i] + vector_2[i];
    }
}

void OPER_VecSub(double* vector_minuend, double* vector_subtrahend, double* vector_differ, int features)
{
    if(features <= 0) return;

    if(vector_differ == NULL || vector_minuend == NULL || vector_subtrahend == NULL) return;

    for(int i = 0; i < features; i++)
    {
        vector_differ[i] = vector_minuend[i] - vector_subtrahend[i];
    }
}

double OPER_VecMul(double* vector_hori, double* vector_verti, double** vector_mul, int features)
{
    if(features <= 0) return 0;

    if(vector_hori == NULL || vector_verti == NULL) return 0;

    double result;
    result = 0;

    if (vector_mul == NULL) 
    {
        for (int i = 0; i < features; i++) 
        {
            result += vector_hori[i] * vector_verti[i];
        }
    } 
    else 
    {
        for (int i = 0; i < features; i++) 
        {
            for(int j = 0; j < features; j++)
            {
                vector_mul[i][j] = vector_hori[i]*vector_verti[j];
            }
        }
    }

    return result;
}

void OPER_VecTrans(double* vector_hori, double** vector_verti, double* vector_hori_2, int features)
{
    if(features <= 0) return;

    if(vector_verti == NULL) return;

    if(vector_hori_2 == NULL && vector_hori != NULL)
    {
        for(int i = 0; i < features; i++)
        {
            vector_verti[i][0] = vector_hori[i];
        }
    }
    else if(vector_hori == NULL && vector_hori_2 != NULL)
    {
        for(int i = 0; i < features; i++)
        {
            vector_hori_2[i] = vector_verti[i][0];
        }
    }
}

void OPER_VecMulNum(double* vector_hori, double** vector_verti, int features, double number)
{
    if(features <= 0) return;

    if(vector_hori == NULL && vector_verti == NULL) return;

    if(vector_hori == NULL)
    {
        for(int i = 0; i < features; i++)
        {
            vector_verti[i][0] *= number;  
        }
    }
    else
    {
        for(int i = 0; i < features; i++)
        {
            vector_hori[i] *= number;
        }
    }
}

int main()
{
    int features = 3;
    double A[] = {1.0, 2.0, 3.0};
    double B[] = {4.0, 5.0, 6.0};

    double sum[3];
    double diff[3];
    double result;
    double** mul_matrix;
    double** vec_trans;
    double vec_hori_2[3];

    // --- Cấp phát cho ma trận 3x3 ---
    mul_matrix = malloc(features * sizeof(double*));
    for (int i = 0; i < features; i++)
        mul_matrix[i] = malloc(features * sizeof(double));

    // --- Cấp phát cho vector chuyển vị (3x1) ---
    vec_trans = malloc(features * sizeof(double*));
    for (int i = 0; i < features; i++)
        vec_trans[i] = malloc(sizeof(double));

    // ====== TEST CÁC HÀM ======

    printf("Vector A: ");
    for (int i = 0; i < features; i++) printf("%.2f ", A[i]);
    printf("\nVector B: ");
    for (int i = 0; i < features; i++) printf("%.2f ", B[i]);
    printf("\n\n");

    // --- Cộng ---
    OPER_VecAdd(A, B, sum, features);
    printf("A + B = ");
    for (int i = 0; i < features; i++) printf("%.2f ", sum[i]);
    printf("\n");

    // --- Trừ ---
    OPER_VecSub(A, B, diff, features);
    printf("A - B = ");
    for (int i = 0; i < features; i++) printf("%.2f ", diff[i]);
    printf("\n");

    // --- Nhân vô hướng (dot product) ---
    result = OPER_VecMul(A, B, NULL, features);
    printf("A . B = %.2f\n", result);

    // --- Nhân ngoài (outer product) ---
    OPER_VecMul(A, B, mul_matrix, features);
    printf("A (outer) B =\n");
    for (int i = 0; i < features; i++)
    {
        for (int j = 0; j < features; j++)
            printf("%.2f ", mul_matrix[i][j]);
        printf("\n");
    }

    // --- Chuyển vị (row -> col) ---
    OPER_VecTrans(A, vec_trans, NULL, features);
    printf("Transpose(A) =\n");
    for (int i = 0; i < features; i++)
        printf("[%.2f]\n", vec_trans[i][0]);

    // --- Chuyển vị ngược (col -> row) ---
    OPER_VecTrans(NULL, vec_trans, vec_hori_2, features);
    printf("Transpose back = ");
    for (int i = 0; i < features; i++) printf("%.2f ", vec_hori_2[i]);
    printf("\n");

    // --- Nhân vector với số ---
    OPER_VecMulNum(A, NULL, features, 2.0);
    printf("A * 2 = ");
    for (int i = 0; i < features; i++) printf("%.2f ", A[i]);
    printf("\n");

    // ====== GIẢI PHÓNG BỘ NHỚ ======
    for (int i = 0; i < features; i++)
    {
        free(mul_matrix[i]);
        free(vec_trans[i]);
    }
    free(mul_matrix);
    free(vec_trans);

    return 0;
}