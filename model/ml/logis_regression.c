#include <stdio.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#define THRESHOLD 0.5
#define FEATURES 3
#define LEARNINGRATE 0.002
#define EPOCH 200
#define BATCH_SIZE 16
#define DATACOUNT 400

// CSV
void CSV_Read(const char *filename, double **x, double *y);

// LOR
double LOR_Sigmoid(double z);
double LOR_Predict(double *x, double *w, double bias);
double LOR_LossFunction(double y, double y_pre);
void LOR_Gradient(double *x, double y, double y_pre, double *w, double *w_gd, double *bias_gd, double lambda);
void LOR_GradientUpdate(double *w, double *bias, double *w_gd, double bias_gd, double lambda);
double LOR_Train(double **x, double *y, double *w, double *bias);
int LOR_BinaryClass(double *x, double *w, double bias);

// L2
double REGULARIZATION_L2(double *w, double lambda);

// Shuffle
void SHUFFLE_FisherYates(double **x, double *y);

void CSV_Read(const char *filename, double **x, double *y)
{
    char buffer[2048];
    int collumn, row;
    FILE *fp;

    row = 0;
    fp = fopen(filename, "r");
    if(!fp)
    {
        printf("error");
        return;
    }

    while (fgets(buffer, sizeof(buffer), fp)) 
    {
        if(buffer[0] == '\n' || buffer[0] == '\0') continue;
        // printf("%d. chuoi dau la %s\n", row, buffer);
        buffer[strlen(buffer) - 1] = '\0';
        // printf("%d. print %s voi size la %d\n", row, buffer, sizeof(buffer));
        double vals[FEATURES];
        char *token;

        collumn = 0;

        token = strtok(buffer, ","); // Age
        x[row][0] = atof(token);

        token = strtok(NULL, ","); // Salary
        x[row][1] = atof(token);

        token = strtok(NULL, ","); // Purchased
        y[row] = atof(token);
    
        token = strtok(NULL, ","); // Gender
        if (strcmp(token, "Female") == 0)
            x[row][2] = 1.0;
        else
            x[row][2] = 0.0;

        // printf("set up y voi %f va y = %f\n", atof(token), y[row]);
        // for(int i = 0; i < FEATURES; i++)
        // {
        //     printf("%f\n", vals[i]);
        // }
        // for (int c = 0; c < FEATURES; c++)
        // {
        //     // printf("bat dau sao chep x[%d][%d] voi %f\n", row, c, vals[c]);
        //     // printf("so %d", FEATURES);
        //     x[row][c] = vals[c];
        //     // printf("sao chep x[%d][%d] = %f\n", row, c, x[row][c]);
        // }
        row++;
        // printf("end here\n");
    }
    // printf("close fp");
    fclose(fp);
    // printf("end function");
}

double LOR_Sigmoid(double z)
{
    return 1.0 / (1 + exp(-z));
}

double LOR_Predict(double *x, double *w, double bias)
{
    double predict;

    predict = 0.0;
    for(int i = 0; i < FEATURES; i++)
        predict += x[i] * w[i];
    predict += bias;

    return predict;
}

double LOR_LossFunction(double y, double y_pre)
{
    return -(y * log(y_pre) + (1-y) * log(1 - y_pre));
}

void LOR_Gradient(double *x, double y, double y_pre, double *w, double *w_gd, double *bias_gd, double lambda)
{
    if(x == NULL || w_gd == NULL || bias_gd == NULL) return;

    for(int i = 0; i < FEATURES; i++)
        w_gd[i] += (y_pre - y) * x[i] + 2 * lambda * w[i]; // L2
    *bias_gd = y_pre - y;
}

void LOR_GradientUpdate(double *w, double *bias, double *w_gd, double bias_gd, double lambda)
{
    if(w == NULL || bias == NULL || w_gd == NULL) return;

    for(int i = 0; i < FEATURES; i++)
        w[i] -= LEARNINGRATE * w_gd[i];
    *bias -= LEARNINGRATE * bias_gd;
}

double LOR_Train(double **x, double *y, double *w, double *bias)
{
    // printf("Is Training");

    if(x == NULL || y == NULL || w == NULL) return 0.0;
    double y_pre[DATACOUNT], bias_gd, w_gd[FEATURES], loss, loss_pre, lambda;
    int end, start;

    loss_pre = 0.0;
    lambda = 0.001;
    
    for(int i = 0; i < EPOCH; i++)
    {
        SHUFFLE_FisherYates(x, y);
    

        loss = 0.0;

        for (start = 0; start < DATACOUNT; start += BATCH_SIZE) 
        {
            end = start + BATCH_SIZE;
            if (end > DATACOUNT) end = DATACOUNT;

            bias_gd = 0.0;
            for (int i = 0; i < FEATURES; i++)
                w_gd[i] = 0.0;

            for (int i = start; i < end; i++) 
            {
                y_pre[i] = LOR_Sigmoid(LOR_Predict(x[i], w, *bias));
                LOR_Gradient(x[i], y[i], y_pre[i], w, w_gd, &bias_gd, lambda);
            }

            for(int i = 0; i < FEATURES; i++) w_gd[i] /= BATCH_SIZE;
            bias_gd /= BATCH_SIZE;

            LOR_GradientUpdate(w, bias, w_gd, bias_gd, lambda);
        }

        for(int i = 0; i < DATACOUNT; i++)
        {
            y_pre[i] = LOR_Sigmoid(LOR_Predict(x[i], w, *bias));
            loss += LOR_LossFunction(y[i], y_pre[i]);
        }

        if(loss > loss_pre) lambda += 0.005;
        loss_pre = loss;
    }

    return lambda;
}

int LOR_BinaryClass(double *x, double *w, double bias)
{
    return LOR_Sigmoid(LOR_Predict(x, w, bias)) > THRESHOLD ? 1 : 0;
}

double REGULARIZATION_L2(double *w, double lambda)
{
    double l2;

    l2 = 0.0;
    for(int i = 0; i < FEATURES; i++)
        l2 += w[i] * w[i];
    l2 *= lambda;

    return l2;
}

void SHUFFLE_FisherYates(double **x, double *y)
{
    int  j;
    double *temp_x, temp_y;

    for(int i = DATACOUNT - 1; i >= 0; i--)
    {
        j = rand() % (i+1);

        temp_x = x[i];
        x[i] = x[j];
        x[j] = temp_x;

        temp_y = y[i];
        y[i] = y[j];
        y[j] = temp_y;
    }
}

double LOR_Accuracy(double **x, double *y, double *w, double bias)
{
    int correct = 0;

    for (int i = 0; i < DATACOUNT; i++)
    {
        int pred = LOR_BinaryClass(x[i], w, bias);
        if (pred == (int)y[i]) correct++;
    }

    return (double)correct / DATACOUNT;
}


int main(int agrc, char* agrv[])
{
    double **x, *y, *w, bias, lambda;
    char *filename;
    bias = 0.0;

    x = malloc((DATACOUNT) * sizeof(double*));
    // printf("Hello Worlds\n");
    for(int i = 0; i < DATACOUNT; i++)
        x[i] = malloc(FEATURES * sizeof(double));
    y = malloc(DATACOUNT * sizeof(double));
    w = malloc(FEATURES * sizeof(double));

    for(int i = 0; i < DATACOUNT; i++)
    {
        y[i] = 0.0;
        for(int j = 0; j < FEATURES; j++)
            x[i][j] = 0.0;
    }
    
    for(int i = 0; i < FEATURES; i++)
        w[i] = 0.0;
    filename = "D:\\AI\\data\\Logistic_Social_Network_Ads.csv";

    CSV_Read(filename, x, y);

    // int n = 0;
    // for(int i = 0; i < 3; i++)
    // {
    //     n += w[i];
    // }
    // printf("%lf", n);
    //
    
        // Compute mean and std
    double mean[FEATURES] = {0}, std[FEATURES] = {0};

    for (int i = 0; i < DATACOUNT; i++)
        for (int j = 0; j < FEATURES; j++)
            mean[j] += x[i][j];
    for (int j = 0; j < FEATURES; j++)
        mean[j] /= DATACOUNT;

    for (int i = 0; i < DATACOUNT; i++)
        for (int j = 0; j < FEATURES; j++)
            std[j] += (x[i][j] - mean[j]) * (x[i][j] - mean[j]);
    for (int j = 0; j < FEATURES; j++)
        std[j] = sqrt(std[j] / DATACOUNT);

    // Apply normalization
    for (int i = 0; i < DATACOUNT; i++)
        for (int j = 0; j < FEATURES; j++)
            x[i][j] = (x[i][j] - mean[j]) / (std[j] + 1e-8);


    lambda = LOR_Train(x, y, w, &bias);

    for(int i = 0; i < FEATURES; i++)
        printf("w[%d]:%.3lf\n", i, w[i]);
    printf("\nbias: %.3lf", bias);
    printf("\nlambda: %.3lf", lambda);

    double acc = LOR_Accuracy(x, y, w, bias);
    printf("\nAccuracy: %.2lf%%\n", acc * 100);
}
