#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "D:\AI\src\matrix.c" // Đảm bảo đường dẫn file header đúng

#define DATASET 768
#define FEATURES 8
#define LAYER 4
#define LABELS 1
#define STRLEN 2048
#define EPOCH 5000      // Số vòng lặp huấn luyện
#define LR 0.005         // Tốc độ học (Learning Rate)

// --- Helper Functions ---
double Rand_Normal() {
    double u1 = ((double)rand() / RAND_MAX);
    double u2 = ((double)rand() / RAND_MAX);
    if (u1 < 1e-10) u1 = 1e-10;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * 3.1415926535 * u2);
}

double Init_He(int fan_in) {
    return Rand_Normal() * sqrt(2.0 / (double)fan_in);
}

double Init_Xavier(int fan_in, int fan_out) {
    double limit = sqrt(6.0 / (double)(fan_in + fan_out));
    return (((double)rand() / RAND_MAX) * 2.0 * limit) - limit;
}

double MLP_ReLU(double z) {
    return (z > 0) ? z : 0;
}

double Deriv_ReLU(double z) {
    return (z > 0) ? 1.0 : 0.0;
}

double MLP_Sigmoid(double z) {
    return 1.0 / (1.0 + exp(-z));
}

// Cộng vector Bias vào Ma trận (Broadcasting)
void MLP_Add_Bias(Matrix *z, double *b) {
    for(int i = 0; i < z->row; i++) {
        for(int j = 0; j < z->col; j++) {
            z->data[i][j] += b[j];
        }
    }
}

// Hàm chuyển đổi con trỏ sang Matrix Wrapper
int MATRIX_MatrixTypeConvert(double **mx, int row, int collumn, Matrix *matrix) {
    if( mx == NULL || *mx == NULL || matrix == NULL) return 0;
    matrix->col = collumn;
    matrix->row = row;
    matrix->data = mx;
    return 1;
}

// --- CORE FUNCTIONS ---

void CSV_Read(char* filename, double **x, double *y) {
    if(x == NULL || *x == NULL || y == NULL) return;
    char buffer[STRLEN], *token;
    double value[FEATURES];
    int row = 0;
    FILE *fp = fopen(filename, "r");
    if(fp == NULL) { printf("Khong mo duoc file %s\n", filename); return; }
    fgets(buffer, sizeof(buffer), fp); // Bỏ qua header
    while(fgets(buffer, sizeof(buffer), fp) && row < DATASET) {
        if(buffer[0] == '\n') continue;
        buffer[strlen(buffer) - 1] = '\0';
        token = strtok(buffer, ",");
        value[0] = atof(token);
        for(int i = 1; i < FEATURES; i++) {
            token = strtok(NULL, ",");
            value[i] = atof(token);
        }
        token = strtok(NULL, ",");
        y[row] = atof(token);
        for(int i = 0; i < FEATURES; i++) x[row][i] = value[i];
        row++;
    }
    fclose(fp);
}

void Data_Standardization(double **x, int rows, int cols) {
    for (int j = 0; j < cols; j++) {
        double mean = 0.0, sum = 0.0, sd = 0.0;
        for (int i = 0; i < rows; i++) sum += x[i][j];
        mean = sum / rows;
        for (int i = 0; i < rows; i++) sd += pow(x[i][j] - mean, 2);
        sd = sqrt(sd / rows);
        if (sd < 1e-9) sd = 1.0;
        for (int i = 0; i < rows; i++) x[i][j] = (x[i][j] - mean) / sd;
    }
    printf("Da chuan hoa du lieu.\n");
}

// FeedForward (Phiên bản Dynamic Loop)
void MLP_FeedForward(double ***z, double ***a, double *y_pre, double ***w, double **b, int *neuron)
{
    Matrix *mx_in = malloc(sizeof(Matrix));
    Matrix *mx_w = malloc(sizeof(Matrix));
    Matrix *mx_z = malloc(sizeof(Matrix));

    for (int i = 0; i < LAYER - 1; i++) 
    {
        double **input = (i == 0) ? z[0] : a[i-1];
        int r = DATASET;
        int c_in = neuron[i];
        int c_out = neuron[i+1];

        // Reset Z lớp tiếp theo về 0
        for(int rr=0; rr<r; rr++) 
            for(int cc=0; cc<c_out; cc++) z[i+1][rr][cc] = 0.0;

        MATRIX_MatrixTypeConvert(input, r, c_in, mx_in);
        MATRIX_MatrixTypeConvert(w[i], c_in, c_out, mx_w);
        MATRIX_MatrixTypeConvert(z[i+1], r, c_out, mx_z);

        MATRIX_Mul(mx_in, mx_w, &mx_z);
        MLP_Add_Bias(mx_z, b[i]);

        // Activation
        for(int rr=0; rr<r; rr++) {
            for(int cc=0; cc<c_out; cc++) {
                double val = z[i+1][rr][cc];
                if(i == LAYER - 2) { 
                    y_pre[rr] = MLP_Sigmoid(val); 
                } else { 
                    a[i][rr][cc] = MLP_ReLU(val);
                }
            }
        }
    }
    free(mx_in); free(mx_w); free(mx_z);
}

// Backpropagation
void MLP_Backprop(double ***z, double ***a, double ***w, double **b, double ***e, int *neuron, double lr)
{
    Matrix *mx_E_cur = malloc(sizeof(Matrix));
    Matrix *mx_E_prev = malloc(sizeof(Matrix));
    Matrix *mx_W = malloc(sizeof(Matrix));
    Matrix *mx_W_T = NULL;
    Matrix *mx_A_prev = malloc(sizeof(Matrix));
    Matrix *mx_A_prev_T = NULL;
    Matrix *mx_dW = NULL;

    // 1. Backward Pass
    for (int i = LAYER - 2; i >= 1; i--) 
    {
        MATRIX_MatrixTypeConvert(e[i+1], DATASET, neuron[i+1], mx_E_cur);
        MATRIX_MatrixTypeConvert(w[i], neuron[i], neuron[i+1], mx_W);
        mx_W_T = MATRIX_trans(&mx_W); 

        MATRIX_MatrixTypeConvert(e[i], DATASET, neuron[i], mx_E_prev);
        for(int r=0; r<DATASET; r++) 
            for(int c=0; c<neuron[i]; c++) e[i][r][c] = 0.0;

        MATRIX_Mul(mx_E_cur, mx_W_T, &mx_E_prev);

        for(int r=0; r<DATASET; r++) {
            for(int c=0; c<neuron[i]; c++) {
                e[i][r][c] *= Deriv_ReLU(z[i][r][c]);
            }
        }
        MATRIX_Free(&mx_W_T);
    }

    // 2. Update Weights
    for (int i = 0; i < LAYER - 1; i++)
    {
        double **input = (i==0) ? z[0] : a[i-1];
        
        MATRIX_MatrixTypeConvert(input, DATASET, neuron[i], mx_A_prev);
        mx_A_prev_T = MATRIX_trans(&mx_A_prev);
        MATRIX_MatrixTypeConvert(e[i+1], DATASET, neuron[i+1], mx_E_cur);

        MATRIX_Create(neuron[i], neuron[i+1], &mx_dW);
        for(int r=0; r<neuron[i]; r++)
             for(int c=0; c<neuron[i+1]; c++) mx_dW->data[r][c] = 0.0;
        
        MATRIX_Mul(mx_A_prev_T, mx_E_cur, &mx_dW);

        for(int r=0; r<neuron[i]; r++) {
            for(int c=0; c<neuron[i+1]; c++) {
                w[i][r][c] -= lr * mx_dW->data[r][c];
            }
        }
        for(int r=0; r<DATASET; r++) {
            for(int c=0; c<neuron[i+1]; c++) {
                b[i][c] -= lr * e[i+1][r][c];
            }
        }

        MATRIX_Free(&mx_A_prev_T);
        MATRIX_Free(&mx_dW);
    }
    
    free(mx_E_cur); free(mx_E_prev); free(mx_W); free(mx_A_prev);
}

int main(int agrc, char* agrv[])
{
    double ***z, *y, ***a, *y_pre, ***w, **b, ***e;
    int *neuron;

    srand(time(NULL));

    // --- CẤP PHÁT BỘ NHỚ ---
    neuron = malloc(LAYER * sizeof(int));
    neuron[0] = FEATURES;
    neuron[1] = 16; neuron[2] = 8; neuron[3] = LABELS; 

    y = malloc(DATASET * sizeof(double));
    y_pre = malloc(DATASET * sizeof(double));
    
    z = malloc(LAYER * sizeof(double**));
    for(int i=0; i<LAYER; i++) {
        z[i] = malloc(DATASET * sizeof(double*));
        for(int j=0; j<DATASET; j++) z[i][j] = malloc(neuron[i] * sizeof(double));
    }

    w = malloc((LAYER - 1) * sizeof(double**));
    for(int i=0; i<LAYER-1; i++) {
        w[i] = malloc(neuron[i] * sizeof(double*));
        for(int j=0; j<neuron[i]; j++) w[i][j] = malloc(neuron[i+1] * sizeof(double));
    }

    b = malloc((LAYER - 1) * sizeof(double*));
    for(int i=0; i<LAYER-1; i++) b[i] = malloc(neuron[i+1] * sizeof(double));

    a = malloc((LAYER - 2) * sizeof(double**));
    for(int i=0; i<LAYER-2; i++) {
        a[i] = malloc(DATASET * sizeof(double*));
        for(int j=0; j<DATASET; j++) a[i][j] = malloc(neuron[i+1] * sizeof(double));
    }

    e = malloc(LAYER * sizeof(double**));
    e[0] = NULL;
    for(int i=1; i<LAYER; i++) {
        e[i] = malloc(DATASET * sizeof(double*));
        for(int j=0; j<DATASET; j++) e[i][j] = malloc(neuron[i] * sizeof(double));
    }

    // --- KHỞI TẠO GIÁ TRỊ ---
    for(int i = 0; i < LAYER - 1; i++) {
        for(int j = 0; j < neuron[i]; j++) {
            for(int k = 0; k < neuron[i+1]; k++) {
                if (i < LAYER - 2) w[i][j][k] = Init_He(neuron[i]);
                else w[i][j][k] = Init_Xavier(neuron[i], neuron[i+1]);
            }
        }
    }
    for(int i = 0; i < LAYER - 1; i++)
        for(int j = 0; j < neuron[i+1]; j++) b[i][j] = 0.0;

    // --- LOAD DATA ---
    CSV_Read("D:\\AI\\data\\mlp_diabetes.csv", z[0], y);
    Data_Standardization(z[0], DATASET, FEATURES);

    // --- TRAINING LOOP ---
    printf("\n=== BAT DAU HUAN LUYEN ===\n");
    for(int epoch = 0; epoch < EPOCH; epoch++)
    {
        // 1. Forward
        MLP_FeedForward(z, a, y_pre, w, b, neuron);

        // 2. Tính Loss & Lỗi lớp cuối
        double total_loss = 0;
        int correct_count = 0; // Đếm số mẫu đoán đúng
        int last_layer = LAYER - 1;

        for(int i=0; i<DATASET; i++) {
            // Loss BCE
            total_loss += -(y[i]*log(y_pre[i] + 1e-9) + (1-y[i])*log(1-y_pre[i] + 1e-9));
            
            // Lỗi lớp cuối
            e[last_layer][i][0] = (y_pre[i] - y[i]) / DATASET; 

            // [NEW] Tính Accuracy
            int prediction = (y_pre[i] >= 0.5) ? 1 : 0;
            if (prediction == (int)y[i]) {
                correct_count++;
            }
        }

        // In thông tin mỗi 20 epoch
        if(epoch % 20 == 0) {
            double accuracy = (double)correct_count / DATASET * 100.0;
            printf("Epoch %4d | Loss: %.6f | Accuracy: %.2f%%\n", epoch, total_loss/DATASET, accuracy);
        }

        // 3. Backward & Update
        MLP_Backprop(z, a, w, b, e, neuron, LR);
    }

    printf("\n=== HUAN LUYEN HOAN TAT ===\n");

    // --- [NEW] IN TRỌNG SỐ (WEIGHTS) VÀ BIAS (B) CUỐI CÙNG ---
    printf("\n--- FINAL PARAMETERS ---\n");
    for(int i = 0; i < LAYER - 1; i++) 
    {
        printf("\n[LAYER %d -> %d]\n", i, i+1);
        
        printf(">> Bias (b):\n");
        for(int k = 0; k < neuron[i+1]; k++) {
            printf("%8.4f ", b[i][k]);
        }
        printf("\n");

        printf(">> Weights (W) [Input x Output]:\n");
        // In tối đa 5 hàng đầu tiên để tránh spam màn hình nếu mạng quá lớn
        int max_rows_print = (neuron[i] > 5) ? 5 : neuron[i]; 
        
        for(int j = 0; j < max_rows_print; j++) {
            for(int k = 0; k < neuron[i+1]; k++) {
                printf("%8.4f ", w[i][j][k]);
            }
            printf("\n");
        }
        if (neuron[i] > 5) printf("... (con %d hang nua)\n", neuron[i] - 5);
    }

    // Test nhanh 10 mẫu đầu
    printf("\n--- KIEM TRA 10 MAU DAU ---\n");
    for(int j = 0; j < 10; j++) 
        printf("Mau %d: Label=%.0f | Pred=%.4f [%s]\n", 
                j, y[j], y_pre[j], (fabs(y[j] - (y_pre[j]>=0.5)) < 0.1) ? "DUNG" : "SAI");

    return 0;
}