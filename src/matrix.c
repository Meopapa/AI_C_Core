#include "D:\AI\lib\matrix.h"
#include <math.h>
#include <string.h> // Dùng cho memcpy nếu cần

// Macro kích thước Cache L1 (nếu chưa có trong .h)
#ifndef L1
#define L1 32768 // 32KB
#endif
#ifndef ELEMENT
#define ELEMENT 8 // sizeof(double)
#endif
#ifndef MIN
#define MIN(a,b) (((a)<(b))?(a):(b))
#endif

// --- 1. CẤP PHÁT LIỀN MẠCH (QUAN TRỌNG) ---
int MATRIX_Create(int row, int column, Matrix** matrix)
{
    *matrix = (Matrix*)malloc(sizeof(Matrix)); // Dùng sizeof(Matrix) thay vì SIZE
    if (*matrix == NULL) return 0;

    (*matrix)->row = row;
    (*matrix)->col = column;

    // 1. Cấp phát mảng con trỏ dòng (Row Pointers)
    (*matrix)->data = (double**)malloc(row * sizeof(double*));
    if ((*matrix)->data == NULL) {
        free(*matrix);
        return 0;
    }

    // 2. Cấp phát TOÀN BỘ dữ liệu trong 1 khối liền mạch (Contiguous Block)
    // Đây là chìa khóa để tăng tốc độ tính toán
    double* block_data = (double*)calloc(row * column, sizeof(double)); 
    if (block_data == NULL) {
        free((*matrix)->data);
        free(*matrix);
        return 0;
    }

    // 3. Gán con trỏ dòng trỏ vào đúng vị trí trong khối dữ liệu
    for (int i = 0; i < row; i++)
    {
        (*matrix)->data[i] = block_data + (i * column);
    }

    return 1;
}

// --- 2. GIẢI PHÓNG BỘ NHỚ (SỬA LẠI CHO KHỚP CREATE) ---
int MATRIX_Free(Matrix** matrix)
{
    if (matrix == NULL || *matrix == NULL) return 0;

    // Chỉ cần free khối dữ liệu đầu tiên (vì nó chứa toàn bộ data)
    if ((*matrix)->data) {
        if ((*matrix)->data[0]) {
            free((*matrix)->data[0]); // Free khối block_data
        }
        free((*matrix)->data); // Free mảng con trỏ dòng
    }
    
    free(*matrix); // Free struct
    *matrix = NULL;
    return 1;
}

int MATRIX_Init(int row, int column, Matrix** matrix)
{
    if (matrix == NULL || *matrix == NULL) return 0;
    // Vì dùng calloc ở Create nên dữ liệu đã là 0. 
    // Tuy nhiên nếu tái sử dụng ma trận thì cần reset.
    // Dùng memset nhanh hơn vòng lặp for
    memset((*matrix)->data[0], 0, row * column * sizeof(double));
    return 1;
}

int MATRIX_SetElement(double** array, Matrix** matrix)
{
    if (array == NULL || matrix == NULL || *matrix == NULL) return 0;
    for (int i = 0; i < (*matrix)->row; i++)
        for (int j = 0; j < (*matrix)->col; j++)
            (*matrix)->data[i][j] = array[i][j];
    return 1;
}

// --- 3. CÁC PHÉP TOÁN CƠ BẢN ---

int MATRIX_Add(Matrix* matrix_1, Matrix* matrix_2, Matrix** matrix_sum)
{
    if (!matrix_1 || !matrix_2 || !matrix_sum) return 0;
    if (matrix_1->row != matrix_2->row || matrix_1->col != matrix_2->col) return 0;

    if (*matrix_sum == NULL) {
        if (!MATRIX_Create(matrix_1->row, matrix_1->col, matrix_sum)) return 0;
    }

    int total_elements = matrix_1->row * matrix_1->col;
    double *ptr1 = matrix_1->data[0];
    double *ptr2 = matrix_2->data[0];
    double *ptrSum = (*matrix_sum)->data[0];

    // Tối ưu: Duyệt mảng 1 chiều thay vì 2 chiều
    for (int i = 0; i < total_elements; i++)
    {
        ptrSum[i] = ptr1[i] + ptr2[i];
    }

    return 1;
}

// --- 4. NHÂN MA TRẬN (CACHE BLOCKING) ---
// Code của bạn đã logic, giữ nguyên logic nhưng tận dụng bộ nhớ liền mạch
void compute_block_dim(int cache_bytes, int elem_size, int M, int N, int K, int *blkM, int *blkN, int *blkK) 
{
    int target_block_size = sqrt(cache_bytes / (3.0 * elem_size));
    if (target_block_size < 16) target_block_size = 16;
    *blkM = MIN(M, target_block_size);
    *blkN = MIN(N, target_block_size);
    *blkK = MIN(K, target_block_size);
}

int MATRIX_Mul(Matrix* matrix_left, Matrix* matrix_right, Matrix** matrix_mul)
{
    if (!matrix_right || !matrix_left || !matrix_mul) return 0;
    if (matrix_left->col != matrix_right->row) return 0;

    int M = matrix_left->row;
    int N = matrix_right->col;
    int K = matrix_left->col;

    if (*matrix_mul == NULL) {
        MATRIX_Create(M, N, matrix_mul);
    } else if ((*matrix_mul)->row != M || (*matrix_mul)->col != N) {
        // Tái tạo nếu kích thước sai (hoặc return lỗi tùy bạn)
        MATRIX_Free(matrix_mul);
        MATRIX_Create(M, N, matrix_mul);
    }
    
    // Reset về 0
    MATRIX_Init(M, N, matrix_mul);

    int bM, bN, bK;
    compute_block_dim(L1, ELEMENT, M, N, K, &bM, &bN, &bK);

    for (int i0 = 0; i0 < M; i0 += bM)
    {
        int i_limit = MIN(i0 + bM, M);
        for (int k0 = 0; k0 < K; k0 += bK)
        {
            int k_limit = MIN(k0 + bK, K);
            for (int j0 = 0; j0 < N; j0 += bN)
            {
                int j_limit = MIN(j0 + bN, N);

                // Kernel nhân ma trận
                for (int i = i0; i < i_limit; i++)
                {
                    // Pre-fetch dòng i của ma trận trái để dùng liên tục
                    double *ptr_left_row = matrix_left->data[i];
                    double *ptr_mul_row = (*matrix_mul)->data[i];

                    for (int k = k0; k < k_limit; k++)
                    {
                        double a_val = ptr_left_row[k];
                        // Pointer tới dòng k của ma trận phải
                        double *ptr_right_row = matrix_right->data[k];
                        
                        // Vòng lặp trong cùng vector hóa tốt hơn nhờ bộ nhớ liền mạch
                        for (int j = j0; j < j_limit; j++)
                        {
                            ptr_mul_row[j] += a_val * ptr_right_row[j];
                        }
                    }
                }
            }
        }
    }
    return 1;
}

// --- 5. CÁC HÀM KHÁC ---

int MATRIX_PointwiseMul(Matrix* matrix_1, Matrix* matrix_2, Matrix** matrix_out)
{
    if (!matrix_1 || !matrix_2 || !matrix_out) return 0;
    if (matrix_1->row != matrix_2->row || matrix_1->col != matrix_2->col) return 0;

    if (*matrix_out == NULL) MATRIX_Create(matrix_1->row, matrix_1->col, matrix_out);
    
    int size = matrix_1->row * matrix_1->col;
    double *p1 = matrix_1->data[0];
    double *p2 = matrix_2->data[0];
    double *pOut = (*matrix_out)->data[0];

    for(int i = 0; i < size; i++) pOut[i] = p1[i] * p2[i];

    return 1;
}

// Sửa lại hàm Transpose để an toàn hơn về bộ nhớ
int MATRIX_Transpose(Matrix* matrix_in, Matrix** matrix_out)
{
    if (!matrix_in || !matrix_out) return 0;

    int rows = matrix_in->row;
    int cols = matrix_in->col;

    if (*matrix_out == NULL) {
        MATRIX_Create(cols, rows, matrix_out);
    } else if ((*matrix_out)->row != cols || (*matrix_out)->col != rows) {
        return 0; // Kích thước không khớp
    }

    for (int i = 0; i < cols; i++)
        for (int j = 0; j < rows; j++)
            (*matrix_out)->data[i][j] = matrix_in->data[j][i];

    return 1;
}

double MATRIX_Trace(Matrix* matrix)
{
    if (!matrix || matrix->col != matrix->row) return 0;
    double trace = 0;
    for (int i = 0; i < matrix->col; i++)
        trace += matrix->data[i][i];
    return trace;
}

int MATRIX_ScalarMul(double number, Matrix** matrix)
{
    if (!matrix || !*matrix) return 0;
    int size = (*matrix)->row * (*matrix)->col;
    double *ptr = (*matrix)->data[0];
    
    for (int i = 0; i < size; i++) ptr[i] *= number;
    return 1;
}

// Helper Swap Row (Giữ nguyên logic pointer swap - Rất nhanh)
int MATRIX_SwapRow(Matrix** matrix, int row1, int row2)
{
    if (!matrix || !*matrix) return 0;
    if (row1 == row2) return 1;
    
    double* tempPtr = (*matrix)->data[row1];
    (*matrix)->data[row1] = (*matrix)->data[row2];
    (*matrix)->data[row2] = tempPtr;
    return 1;
}

// Determinant (Logic giữ nguyên, chỉ sửa gọi Free)
double MATRIX_Determinant(Matrix* matrix)
{
    if (matrix->row != matrix->col) return 0;
    Matrix* temp = NULL;
    double det = 1.0;
    int n = matrix->row;

    MATRIX_Create(n, n, &temp);
    // Copy dữ liệu
    memcpy(temp->data[0], matrix->data[0], n * n * sizeof(double));

    for (int i = 0; i < n; i++)
    {
        int pivot = i;
        for (int k = i + 1; k < n; k++)
            if (fabs(temp->data[k][i]) > fabs(temp->data[pivot][i])) pivot = k;

        if (fabs(temp->data[pivot][i]) < 1e-9) {
            MATRIX_Free(&temp);
            return 0;
        }

        if (pivot != i) {
            MATRIX_SwapRow(&temp, i, pivot);
            det = -det;
        }

        det *= temp->data[i][i];

        for (int j = i + 1; j < n; j++) {
            double ratio = temp->data[j][i] / temp->data[i][i];
            for (int k = i; k < n; k++) {
                temp->data[j][k] -= ratio * temp->data[i][k];
            }
        }
    }

    MATRIX_Free(&temp);
    return det;
}

void MATRIX_Print(Matrix* matrix)
{
    if (!matrix) return;
    printf("Matrix (%dx%d):\n", matrix->row, matrix->col);
    for (int i = 0; i < matrix->row; i++) {
        for (int j = 0; j < matrix->col; j++) {
            printf("%8.3lf ", matrix->data[i][j]);
        }
        printf("\n");
    }
}