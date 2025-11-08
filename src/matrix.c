#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "../lib/matrix.h"

int MATRIX_Create(int row, int column, Matrix** matrix)
{
    *matrix = malloc(SIZE);
    (*matrix)->data = malloc(row * sizeof(double*));
    if(*matrix == NULL) return 0;
    for(int i = 0; i < row; i++)
    {
        (*matrix)->data[i] = malloc(column * sizeof(double));
        if((*matrix)->data[i] == NULL) return 0;
    }

    return 1;
}

int MATRIX_Init(int row, int column, Matrix** matrix)
{
    if(matrix == NULL || *matrix == NULL) return 0;

    for(int i = 0; i < row; i++)
    {
        for(int j = 0; j < column; j++)
            (*matrix)->data[i][j] = 0;
    }

    (*matrix)->col = column;
    (*matrix)->row = row;

    return 1;
}

int MATRIX_SetElement(double** array, Matrix** matrix)
{
    if(array == NULL || matrix == NULL || *matrix == NULL) return 0;

    for(int i = 0; i < (*matrix)->row; i++)
    {
        for(int j = 0; j < (*matrix)->col; j++)
            (*matrix)->data[i][j] = array[i][j];
    }

    return 1;
}

int MATRIX_Free(Matrix** matrix)
{
    if(matrix == NULL || *matrix == NULL) return 0;

    for(int i = 0; i < (*matrix)->row; i++)
        free((*matrix)->data[i]);
    free((*matrix)->data);
    free(*matrix);
}

int MATRIX_Add(Matrix* matrix_1, Matrix* matrix_2, Matrix** matrix_sum)
{
    if(matrix_1 == NULL || matrix_2 == NULL || matrix_sum == NULL) return 0;
    if(matrix_1->row != matrix_2->row || matrix_1->col != matrix_2->col) return 0;

    MATRIX_Create(matrix_1->row, matrix_1->col, matrix_sum);
    MATRIX_Init(matrix_1->row, matrix_1->col, matrix_sum);

    for(int i = 0; i < matrix_1->row; i++)
    {
        for(int j = 0; j < matrix_1->col; j++)
            (*matrix_sum)->data[i][j] = matrix_1->data[i][j] + matrix_2->data[i][j];
    }

    return 1;
}


void MATRIX_Mul_BlockCompute(size_t cache_bytes, size_t elem_size, int M, int N, int K, int *blkM, int *blkN, int *blkK) 
{
    size_t elems = cache_bytes / elem_size / 3;
    double scale = cbrt((double)elems / (M * N * K));
    *blkM = fmax(1, fmin(M, (int)(M * scale)));
    *blkN = fmax(1, fmin(N, (int)(N * scale)));
    *blkK = fmax(1, fmin(K, (int)(K * scale)));
}

int MATRIX_Mul(Matrix* matrix_left, Matrix* matrix_right, Matrix** matrix_mul)
{
    if(matrix_right == NULL || matrix_left == NULL || matrix_mul == NULL) return 0;
    if(matrix_left->col != matrix_right->row || matrix_left->row != (*matrix_mul)->row || matrix_right->col != (*matrix_mul)->col) return 0;

    int block_l2_left, block_l2_right, block_l2_centre;
    int block_l1_left, block_l1_right, block_l1_centre;

    compute_block_dim(L2, ELEMENT, matrix_left->row, matrix_right->col, matrix_left->col, &block_l2_left, &block_l2_right, &block_l2_centre);
    compute_block_dim(L1, ELEMENT, block_l2_left, block_l2_right, block_l2_centre, &block_l1_left, &block_l1_right, &block_l1_centre);

    for (int II = 0; II < matrix_left->row; II += block_l2_left)
        for (int JJ = 0; JJ < matrix_right->col; JJ += block_l2_right)
            for (int KK = 0; KK < matrix_left->col; KK += block_l2_centre)
                for (int ii = II; ii < II + block_l2_left && ii < matrix_left->row; ii += block_l1_left)
                    for (int jj = JJ; jj < JJ + block_l2_right && jj < matrix_right->col; jj += block_l1_right)
                        for (int kk = KK; kk < KK + block_l2_centre && kk < matrix_left->col; kk += block_l1_centre)
                            for (int i = ii; i < ii + block_l1_left && i < matrix_left->row; i++)
                                for (int k = kk; k < kk + block_l1_centre && k < matrix_left->col; k++) 
                                {
                                    double aik = matrix_left->data[i][k];
                                    for (int j = jj; j < jj + block_l1_right && j < matrix_right->col; j++)
                                        (*matrix_mul)->data[i][j] += aik * matrix_right->data[k][j];
                                }
}

Matrix* MATRIX_trans(Matrix** matrix)
{
    if(matrix == NULL || *matrix == NULL) return 0;

    Matrix* matrix_trans;

    MATRIX_Create((*matrix)->col, (*matrix)->row, &matrix_trans);
    MATRIX_Init((*matrix)->col, (*matrix)->row, &matrix_trans);

    for(int i = 0; i < (*matrix)->col; i++)
        for(int j = 0; j < (*matrix)->row; j++)
            matrix_trans->data[i][j] = (*matrix)->data[j][i];

    return matrix_trans;
}

double MATRIX_Get(int x, int y, Matrix* matrix)
{
    return matrix->data[x][y];
}

void MATRIX_Print(Matrix* matrix)
{
    printf("Matrix:\n");
    for(int i = 0; i < matrix->row; i++)
    {
        for(int j = 0; j < matrix->col; j++)
        {
            printf("%.3lf, ", matrix->data[i][j]);
        }
        printf("\n");
    }
}

double MATRIX_Determinant(Matrix* matrix)
{
    if (matrix->row != matrix->col) return 0;

    Matrix* temp;
    int n;
    double det;

    det = 1;
    n = matrix->row;

    MATRIX_Create(matrix->row, matrix->col, &temp);
    MATRIX_Init(matrix->row, matrix->col, &temp);
    MATRIX_SetElement(matrix->data, &temp);

    for (int i = 0; i < n; i++) 
    {
        int pivot_row;

        pivot_row = i;
        for (int k = i + 1; k < n; k++) 
            if (fabs(temp->data[k][i]) > fabs(temp->data[pivot_row][i])) pivot_row = k;

        if (fabs(temp->data[pivot_row][i]) < 1e-9) return 0;

        if (pivot_row != i) 
        {
            MATRIX_SwapRow(&temp, i, pivot_row);
            det = -det; 
        }

        double pivot = temp->data[i][i];
        det *= pivot;

        for (int j = i + 1; j < n; j++) 
        {
            double ratio = temp->data[j][i] / pivot;
            for (int k = i; k < n; k++) 
            {
                temp->data[j][k] -= ratio * temp->data[i][k];
            }
        }
    }

    MATRIX_Free(temp);

    return det;
}

int MATRIX_SwapRow(Matrix** matrix, int row1, int row2)
{
    if (row1 == row2) return 0;  

    int n;

    n = (*matrix)->col;
    for (int j = 0; j < n; j++)
    {
        double temp = (*matrix)->data[row1][j];
        (*matrix)->data[row1][j] = (*matrix)->data[row2][j];
        (*matrix)->data[row2][j] = temp;
    }
}


double MATRIX_Trace(Matrix* matrix)
{
    if(matrix == NULL || matrix->col != matrix->row) return 0;
    
    double trace;

    trace = 0;
    for(int i = 0; i < matrix->col; i++)
        trace += matrix->data[i][i];
    return trace;
}

// Matrix* MATRIX_PointwiseMul(Matrix* matrix_1, Matrix* matrix_2)
// {}

int MATRIX_ScalarMul(int number, Matrix** matrix)
{
    if(matrix == NULL || *matrix == NULL) return 0;

    for(int i = 0; i < (*matrix)->row; i++)
        for(int j = 0; j < (*matrix)->col; j++)
            (*matrix)->data[i][j] *= number;
    
    return 1;
}

int main(){}