#include "D:\AI\lib\matrix.h"

int MATRIX_Create(int row, int column, Matrix** matrix)
{
    *matrix = (Matrix*)malloc(SIZE);
    if (*matrix == NULL) return 0;

    (*matrix)->row = row;
    (*matrix)->col = column;

    (*matrix)->data = (double**)malloc(row * sizeof(double*));
    if ((*matrix)->data == NULL) {
        free(*matrix);
        return 0;
    }

    for (int i = 0; i < row; i++)
    {
        (*matrix)->data[i] = (double*)malloc(column * sizeof(double));
        // Error Handling: If a row fails, free everything allocated so far
        if ((*matrix)->data[i] == NULL) {
            for (int k = 0; k < i; k++) free((*matrix)->data[k]);
            free((*matrix)->data);
            free(*matrix);
            return 0;
        }
    }

    return 1;
}

int MATRIX_Init(int row, int column, Matrix** matrix)
{
    // Note: Usually Create handles allocation. Init here just zeroes out.
    // Ensure matrix is allocated before calling this.
    if (matrix == NULL || *matrix == NULL) return 0;

    for (int i = 0; i < (*matrix)->row; i++)
    {
        for (int j = 0; j < (*matrix)->col; j++)
            (*matrix)->data[i][j] = 0.0;
    }

    return 1;
}

int MATRIX_Free(Matrix** matrix)
{
    if (matrix == NULL || *matrix == NULL) return 0;

    for (int i = 0; i < (*matrix)->row; i++)
    {
        if ((*matrix)->data[i]) free((*matrix)->data[i]);
    }
    if ((*matrix)->data) free((*matrix)->data);
    free(*matrix);
    
    *matrix = NULL; // Good practice: set pointer to NULL after freeing
    return 1;
}

int MATRIX_SetElement(double** array, Matrix** matrix)
{
    if (array == NULL || matrix == NULL || *matrix == NULL) return 0;

    for (int i = 0; i < (*matrix)->row; i++)
    {
        for (int j = 0; j < (*matrix)->col; j++)
            (*matrix)->data[i][j] = array[i][j];
    }

    return 1;
}

int MATRIX_Add(Matrix* matrix_1, Matrix* matrix_2, Matrix** matrix_sum)
{
    if (matrix_1 == NULL || matrix_2 == NULL || matrix_sum == NULL) return 0;
    if (matrix_1->row != matrix_2->row || matrix_1->col != matrix_2->col) return 0;

    // Safety: If *matrix_sum is NULL, create it. 
    // If it exists but wrong size, free and recreate (or error out).
    if (*matrix_sum == NULL) {
        if (!MATRIX_Create(matrix_1->row, matrix_1->col, matrix_sum)) return 0;
    }

    // Initialize to 0 is not strictly necessary for Add if we overwrite, 
    // but safe practice.
    MATRIX_Init(matrix_1->row, matrix_1->col, matrix_sum);

    for (int i = 0; i < matrix_1->row; i++)
    {
        for (int j = 0; j < matrix_1->col; j++)
            (*matrix_sum)->data[i][j] = matrix_1->data[i][j] + matrix_2->data[i][j];
    }

    return 1;
}

/* Helper for Block Computation. 
   Simplifies cache blocking calculation.
*/
void MATRIX_Mul_BlockCompute(size_t cache_bytes, size_t elem_size, int M, int N, int K, int *blkM, int *blkN, int *blkK) 
{
    size_t elems = cache_bytes / elem_size / 3;
    // Protect against division by zero if M*N*K is small or 0
    if (M * N * K == 0) { *blkM=1; *blkN=1; *blkK=1; return; }

    double scale = cbrt((double)elems / (M * N * K));
    *blkM = (int)fmax(1, fmin(M, (int)(M * scale)));
    *blkN = (int)fmax(1, fmin(N, (int)(N * scale)));
    *blkK = (int)fmax(1, fmin(K, (int)(K * scale)));
}

// Macro hỗ trợ tìm min
#ifndef MIN
#define MIN(a,b) (((a)<(b))?(a):(b))
#endif

/*
 * Hàm tính kích thước khối (Block size) dựa trên kích thước Cache.
 * Mục tiêu: 3 khối con (A_sub, B_sub, C_sub) phải vừa vào Cache.
 */
void compute_block_dim(int cache_bytes, int elem_size, int M, int N, int K, int *blkM, int *blkN, int *blkK) 
{
    // Giả sử ta muốn dùng khoảng 1/3 đến 1/2 cache cho mỗi khối đệm để tránh xung đột
    // Công thức ước lượng: BlockSize * BlockSize * sizeof(double) <= CacheSize / 3
    
    int target_block_size = sqrt(cache_bytes / (3.0 * elem_size));

    // Đảm bảo kích thước khối không nhỏ hơn 16 (để tận dụng vector hóa CPU) 
    // và không lớn hơn kích thước thật của ma trận.
    if (target_block_size < 16) target_block_size = 16;

    *blkM = MIN(M, target_block_size);
    *blkN = MIN(N, target_block_size);
    *blkK = MIN(K, target_block_size);
}

int MATRIX_Mul(Matrix* matrix_left, Matrix* matrix_right, Matrix** matrix_mul)
{
    if (matrix_right == NULL || matrix_left == NULL || matrix_mul == NULL) return 0;
    
    // Kiểm tra kích thước: (M x K) * (K x N)
    if (matrix_left->col != matrix_right->row) return 0;

    int M = matrix_left->row;
    int N = matrix_right->col;
    int K = matrix_left->col;

    // Chuẩn bị ma trận kết quả
    if (*matrix_mul == NULL) {
        MATRIX_Create(M, N, matrix_mul);
    } else if ((*matrix_mul)->row != M || (*matrix_mul)->col != N) {
        return 0; 
    }
    
    // Reset kết quả về 0
    MATRIX_Init(M, N, matrix_mul);

    // --- BẮT ĐẦU THUẬT TOÁN CACHE BLOCKING ---
    
    int bM, bN, bK; // Kích thước khối (Block size)
    
    // Tính toán kích thước khối dựa trên L1 Cache (định nghĩa trong file .h là 32KB hoặc 64KB)
    // Nếu chưa define L1, hãy thêm #define L1 32768 vào đầu file
    compute_block_dim(L1, ELEMENT, M, N, K, &bM, &bN, &bK);

    // Vòng lặp ngoài: Duyệt qua từng Khối (Tile)
    for (int i0 = 0; i0 < M; i0 += bM)
    {
        for (int k0 = 0; k0 < K; k0 += bK)
        {
            for (int j0 = 0; j0 < N; j0 += bN)
            {
                // Tính giới hạn của khối hiện tại (xử lý phần rìa ma trận)
                int i_limit = MIN(i0 + bM, M);
                int k_limit = MIN(k0 + bK, K);
                int j_limit = MIN(j0 + bN, N);

                // Vòng lặp trong: Nhân ma trận bình thường TRONG PHẠM VI KHỐI
                for (int i = i0; i < i_limit; i++)
                {
                    for (int k = k0; k < k_limit; k++)
                    {
                        double a_val = matrix_left->data[i][k];
                        // Vòng lặp trong cùng chạy liên tục trên bộ nhớ (tối ưu hóa phần cứng)
                        for (int j = j0; j < j_limit; j++)
                        {
                            (*matrix_mul)->data[i][j] += a_val * matrix_right->data[k][j];
                        }
                    }
                }
            }
        }
    }

    return 1;
}

int MATRIX_PointwiseMul(Matrix* matrix_1, Matrix* matrix_2, Matrix** matrix_out)
{
    // 1. Kiểm tra con trỏ
    if (matrix_1 == NULL || matrix_2 == NULL || matrix_out == NULL) return 0;

    // 2. Kiểm tra kích thước: Phải Y HỆT nhau (Hàng == Hàng, Cột == Cột)
    if (matrix_1->row != matrix_2->row || matrix_1->col != matrix_2->col) return 0;

    // 3. Chuẩn bị ma trận kết quả
    if (*matrix_out == NULL) {
        // Nếu chưa cấp phát thì tạo mới
        if (!MATRIX_Create(matrix_1->row, matrix_1->col, matrix_out)) return 0;
    } else {
        // Nếu đã có thì kiểm tra kích thước xem có khớp không
        if ((*matrix_out)->row != matrix_1->row || (*matrix_out)->col != matrix_1->col) return 0;
    }

    // 4. Nhân từng phần tử (Element-wise)
    int rows = matrix_1->row;
    int cols = matrix_1->col;

    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            // C[i][j] = A[i][j] * B[i][j]
            (*matrix_out)->data[i][j] = matrix_1->data[i][j] * matrix_2->data[i][j];
        }
    }

    return 1;
}

Matrix* MATRIX_trans(Matrix** matrix)
{
    if (matrix == NULL || *matrix == NULL) return NULL;

    Matrix* matrix_trans = NULL; // Initialize pointer

    if (!MATRIX_Create((*matrix)->col, (*matrix)->row, &matrix_trans)) return NULL;
    
    // No need to Init to 0, we overwrite everything
    for (int i = 0; i < (*matrix)->col; i++)
        for (int j = 0; j < (*matrix)->row; j++)
            matrix_trans->data[i][j] = (*matrix)->data[j][i];

    return matrix_trans;
}

double MATRIX_Get(int x, int y, Matrix* matrix)
{
    if (!matrix || x < 0 || x >= matrix->row || y < 0 || y >= matrix->col) return 0;
    return matrix->data[x][y];
}

void MATRIX_Print(Matrix* matrix)
{
    if (!matrix) return;
    printf("Matrix (%dx%d):\n", matrix->row, matrix->col);
    for (int i = 0; i < matrix->row; i++)
    {
        for (int j = 0; j < matrix->col; j++)
        {
            printf("%8.3lf ", matrix->data[i][j]);
        }
        printf("\n");
    }
}

int MATRIX_SwapRow(Matrix** matrix, int row1, int row2)
{
    if (!matrix || !*matrix) return 0;
    if (row1 == row2) return 1;

    int n = (*matrix)->col;
    // Swap pointers instead of data loop for efficiency (if data is allocated by row)
    // However, since we allocated rows individually, we can just swap the pointers!
    double* tempPtr = (*matrix)->data[row1];
    (*matrix)->data[row1] = (*matrix)->data[row2];
    (*matrix)->data[row2] = tempPtr;

    return 1;
}

double MATRIX_Determinant(Matrix* matrix)
{
    if (matrix->row != matrix->col) return 0;

    Matrix* temp = NULL;
    int n = matrix->row;
    double det = 1.0;

    // Create copy to avoid modifying original matrix
    MATRIX_Create(matrix->row, matrix->col, &temp);
    // Copy data manually since MATRIX_SetElement expects double** array
    for(int i=0; i<n; i++)
        for(int j=0; j<n; j++)
            temp->data[i][j] = matrix->data[i][j];

    for (int i = 0; i < n; i++)
    {
        int pivot_row = i;

        // Find pivot
        for (int k = i + 1; k < n; k++)
            if (fabs(temp->data[k][i]) > fabs(temp->data[pivot_row][i])) pivot_row = k;

        // Singular matrix check
        if (fabs(temp->data[pivot_row][i]) < 1e-9) {
            MATRIX_Free(&temp); // Pass address of pointer
            return 0;
        }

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

    MATRIX_Free(&temp); // Fix: Pass address of pointer (&temp)
    return det;
}

double MATRIX_Trace(Matrix* matrix)
{
    if (matrix == NULL || matrix->col != matrix->row) return 0;

    double trace = 0;
    for (int i = 0; i < matrix->col; i++)
        trace += matrix->data[i][i];
    return trace;
}

// Changed number from int to double
int MATRIX_ScalarMul(double number, Matrix** matrix)
{
    if (matrix == NULL || *matrix == NULL) return 0;

    for (int i = 0; i < (*matrix)->row; i++)
        for (int j = 0; j < (*matrix)->col; j++)
            (*matrix)->data[i][j] *= number;

    return 1;
}

// int main()
// {
//     // Simple Test
//     Matrix *A = NULL, *B = NULL, *C = NULL;
    
//     MATRIX_Create(3, 3, &A);
//     MATRIX_Create(3, 3, &B);
    
//     // Fill A and B with some data...
//     for(int i=0; i<3; i++) {
//         for(int j=0; j<3; j++) {
//             A->data[i][j] = i + j;
//             B->data[i][j] = (i == j) ? 1 : 0; // Identity
//         }
//     }

//     MATRIX_Add(A, B, &C);
    
//     MATRIX_Print(A);
//     MATRIX_Print(B);
//     printf("Sum:\n");
//     MATRIX_Print(C);

//     double det = MATRIX_Determinant(A);
//     printf("Determinant of A: %lf\n", det);

//     MATRIX_Free(&A);
//     MATRIX_Free(&B);
//     MATRIX_Free(&C);
    
//     return 0;
// }