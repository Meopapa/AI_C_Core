#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdbool.h>

#define FEATURES 3        // số feature dùng (Gender, Age, EstimatedSalary)
#define MAX_SAMPLES 10000 // max lines read (an toàn)
#define DEFAULT_DATACOUNT 400

// Hyperparameters
#define LEARNING_RATE 0.05
#define EPOCHS 50
#define BATCH_SIZE 100
#define REG_LAMBDA 0.1    // regularization strength (lambda)
#define EPS 1e-12         // tránh log(0)
#define THRESHOLD 0.5

// ---------- Utility ----------
static inline double clip(double v, double lo, double hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

char *strip_quotes(char *s) {
    // xóa dấu " nếu có, sửa inplace
    if (s == NULL) return s;
    size_t len = strlen(s);
    if (len >= 2 && s[0] == '"' && s[len-1] == '"') {
        s[len-1] = '\0';
        return s+1;
    }
    return s;
}

// ---------- CSV Reading ----------
// Trả về số samples đọc được (<= max_samples).
// int CSV_Read(const char *filename, double **x, double *y, int max_samples) {
//     FILE *fp = fopen(filename, "r");
//     if (!fp) {
//         fprintf(stderr, "Không thể mở file: %s\n", filename);
//         return 0;
//     }

//     char line[2048];
//     int row = 0;

//     // Skip header line (nếu có)
//     if (fgets(line, sizeof(line), fp) == NULL) { fclose(fp); return 0; }
//     // Nếu header thực sự không phải header (vd file không có header), bạn có thể uncomment
//     // fseek(fp, 0, SEEK_SET);

//     while (fgets(line, sizeof(line), fp) && row < max_samples) {
//         if (line[0] == '\n' || line[0] == '\0') continue;

//         // tokenizing CSV đơn giản (giả sử không có dấu phẩy trong field ngoài quotes)
//         char *ptr = line;
//         char *token;
//         // UserID (bỏ qua)
//         token = strtok(ptr, ",");
//         if (!token) continue;

//         // Gender
//         token = strtok(NULL, ",");
//         if (!token) continue;
//         token = strip_quotes(token);
//         // map Female -> 1, else 0
//         if (strcmp(token, "Female") == 0 || strcmp(token, "female") == 0)
//             x[row][0] = 1.0;
//         else
//             x[row][0] = 0.0;

//         // Age
//         token = strtok(NULL, ",");
//         if (!token) continue;
//         x[row][1] = atof(token);

//         // EstimatedSalary
//         token = strtok(NULL, ",");
//         if (!token) continue;
//         x[row][2] = atof(token);

//         // Purchased (label) — có thể có newline
//         token = strtok(NULL, ",\n\r");
//         if (!token) continue;
//         x[row][0]; // just to avoid unused (no-op)
//         y[row] = atof(token);

//         row++;
//     }

//     fclose(fp);
//     return row;
// }
int CSV_Read(const char *filename, double **x, double *y)
{
    FILE *fp = fopen(filename, "r");
    if (!fp) {
        // printf("Cannot open file: %s\n", filename);
        return 1;
    }

    char line[1024];
    int row = 0;

    // Bỏ dòng header
    fgets(line, sizeof(line), fp);

    while (fgets(line, sizeof(line), fp) && row < DEFAULT_DATACOUNT)
    {
        char *token;

        // Age
        token = strtok(line, ",");
        x[row][0] = atof(token);

        // EstimatedSalary
        token = strtok(NULL, ",");
        x[row][1] = atof(token);

        // Purchased
        token = strtok(NULL, ",");
        x[row][2] = atof(token);

        // Gender (label)
        token = strtok(NULL, ",");
        if (strcmp(token, "Male") == 0)
            y[row] = 1.0;
        else
            y[row] = 0.0;

        row++;
    }

    fclose(fp);

    printf("Loaded %d rows.\n", row);
    return 1; 
}

// ---------- Normalization ----------
void compute_mean_std(double **x, int n, double mean[FEATURES], double stdv[FEATURES]) {
    for (int j = 0; j < FEATURES; j++) {
        mean[j] = 0.0;
        for (int i = 0; i < n; i++) mean[j] += x[i][j];
        mean[j] /= (double)n;

        double var = 0.0;
        for (int i = 0; i < n; i++) {
            double d = x[i][j] - mean[j];
            var += d * d;
        }
        var /= (double)n;
        stdv[j] = sqrt(var + 1e-12); // tránh chia cho 0
    }
}

void normalize_features(double **x, int n, double mean[FEATURES], double stdv[FEATURES]) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < FEATURES; j++)
            x[i][j] = (x[i][j] - mean[j]) / stdv[j];
}

// ---------- Shuffle ----------
void shuffle_dataset(double **x, double *y, int n) {
    for (int i = n - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        double *tmp = x[i]; x[i] = x[j]; x[j] = tmp;
        double ty = y[i]; y[i] = y[j]; y[j] = ty;
    }
}

// ---------- Model helpers ----------
double sigmoid(double z) {
    // tránh overflow cho z lớn
    if (z >= 0) {
        double ez = exp(-z);
        return 1.0 / (1.0 + ez);
    } else {
        double ez = exp(z);
        return ez / (1.0 + ez);
    }
}

double predict_raw(double *x_row, double *w, double bias) {
    double s = bias;
    for (int j = 0; j < FEATURES; j++) s += x_row[j] * w[j];
    return s;
}

int predict_label(double *x_row, double *w, double bias) {
    double p = sigmoid(predict_raw(x_row, w, bias));
    return p > THRESHOLD ? 1 : 0;
}

// ---------- Loss (average cross-entropy + L2) ----------
double compute_loss(double **x, double *y, int n, double *w, double bias, double reg_lambda) {
    double loss = 0.0;
    for (int i = 0; i < n; i++) {
        double z = predict_raw(x[i], w, bias);
        double p = sigmoid(z);
        p = clip(p, EPS, 1.0 - EPS);
        loss += -(y[i] * log(p) + (1.0 - y[i]) * log(1.0 - p));
    }
    loss /= (double)n;

    double l2 = 0.0;
    for (int j = 0; j < FEATURES; j++) l2 += w[j] * w[j];
    l2 = (reg_lambda / (2.0 * (double)n)) * l2;

    return loss + l2;
}

// ---------- Training ----------
void train_logistic(double **x, double *y, int n_samples, double *w, double *bias, 
                    double lr, int epochs, int batch_size, double reg_lambda) {
    int steps_per_epoch = (n_samples + batch_size - 1) / batch_size;

    for (int e = 0; e < epochs; e++) {
        shuffle_dataset(x, y, n_samples);

        for (int step = 0; step < steps_per_epoch; step++) {
            int start = step * batch_size;
            int end = start + batch_size;
            if (end > n_samples) end = n_samples;
            int bs = end - start;
            if (bs <= 0) continue;

            // accumulate gradients
            double w_grad[FEATURES];
            for (int j = 0; j < FEATURES; j++) w_grad[j] = 0.0;
            double bias_grad = 0.0;

            for (int i = start; i < end; i++) {
                double z = predict_raw(x[i], w, *bias);
                double p = sigmoid(z);
                double diff = (p - y[i]); // derivative of loss wrt z for sample i

                for (int j = 0; j < FEATURES; j++)
                    w_grad[j] += diff * x[i][j];
                bias_grad += diff;
            }

            // average over batch
            for (int j = 0; j < FEATURES; j++) w_grad[j] /= (double)bs;
            bias_grad /= (double)bs;

            // add L2 regularization term (lambda / N) * w   // N = n_samples
            for (int j = 0; j < FEATURES; j++) {
                w_grad[j] += (reg_lambda / (double)n_samples) * w[j];
            }

            // gradient step
            for (int j = 0; j < FEATURES; j++) w[j] -= lr * w_grad[j];
            *bias -= lr * bias_grad;
        }

        // in tiến trình mỗi vài epochs
        if ((e % 5) == 0 || e == epochs - 1) {
            double loss = compute_loss(x, y, n_samples, w, *bias, reg_lambda);
            // tính accuracy nhanh
            int correct = 0;
            for (int i = 0; i < n_samples; i++) {
                int pred = predict_label(x[i], w, *bias);
                if (pred == (int) y[i]) correct++;
            }
            double acc = 100.0 * (double)correct / (double)n_samples;
            printf("Epoch %3d/%d  loss=%.6f  acc=%.2f%%\n", e+1, epochs, loss, acc);
        }
    }
}

// ---------- Evaluation (confusion matrix) ----------
void evaluate(double **x, double *y, int n, double *w, double bias) {
    int tp = 0, tn = 0, fp = 0, fn = 0;
    for (int i = 0; i < n; i++) {
        int p = predict_label(x[i], w, bias);
        if (p == 1 && (int)y[i] == 1) tp++;
        if (p == 1 && (int)y[i] == 0) fp++;
        if (p == 0 && (int)y[i] == 0) tn++;
        if (p == 0 && (int)y[i] == 1) fn++;
    }
    int total = tp + tn + fp + fn;
    double acc = 100.0 * (double)(tp + tn) / (double) total;
    printf("\nConfusion matrix:\n");
    printf("TP=%d  FP=%d\nFN=%d  TN=%d\n", tp, fp, fn, tn);
    printf("Accuracy: %.2f%%\n", acc);
}

// ---------- Main ----------
int main(int argc, char *argv[]) {
    srand((unsigned int) time(NULL));

    const char *filename = "D:\\AI\\data\\Logistic_Social_Network_Ads.csv"; // chỉnh đường dẫn nếu cần
    // nếu muốn truyền filename từ command line, dùng argv[1]
    if (argc > 1) filename = argv[1];

    int max_samples = MAX_SAMPLES;
    // cấp phát mảng con trỏ
    double **x = malloc(sizeof(double*) * max_samples);
    for (int i = 0; i < max_samples; i++) x[i] = malloc(sizeof(double) * FEATURES);
    double *y = malloc(sizeof(double) * max_samples);

    int n = CSV_Read(filename, x, y);
    if (n <= 0) {
        fprintf(stderr, "Không có sample nào được đọc từ file.\n");
        // free
        for (int i = 0; i < max_samples; i++) free(x[i]);
        free(x);
        free(y);
        return 1;
    }
    printf("Đã đọc %d samples từ %s\n", n, filename);

    // Nếu file có nhiều hơn DEFAULT_DATACOUNT và bạn chỉ muốn dùng DEFAULT_DATACOUNT:
    // n = (n > DEFAULT_DATACOUNT) ? DEFAULT_DATACOUNT : n;

    // Chuẩn hóa dữ liệu
    double mean[FEATURES], stdv[FEATURES];
    compute_mean_std(x, n, mean, stdv);
    normalize_features(x, n, mean, stdv);

    // Khởi tạo weights, bias
    double *w = malloc(sizeof(double) * FEATURES);
    for (int j = 0; j < FEATURES; j++) w[j] = 0.0;
    double bias = 0.0;

    // Huấn luyện
    train_logistic(x, y, n, w, &bias, LEARNING_RATE, EPOCHS, BATCH_SIZE, REG_LAMBDA);

    // In weights và bias (sau huấn luyện)
    printf("\nWeights (trained):\n");
    for (int j = 0; j < FEATURES; j++) printf("w[%d]=%.6f  ", j, w[j]);
    printf("\nbias=%.6f\n", bias);

    // Đánh giá
    evaluate(x, y, n, w, bias);

    // free memory
    for (int i = 0; i < max_samples; i++) free(x[i]);
    free(x);
    free(y);
    free(w);

    return 0;
}
