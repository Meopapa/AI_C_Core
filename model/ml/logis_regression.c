#include <stdio.h>
#include <stdbool.h>
#include <stdlib.h>
#include <math.h>
#include "../../lib/operation.h"

#define THREDSOLD 0.5
#define FEATURES 2
#define LEARNINGRATE 0.5
#define EPOCH 20
#define BATCH_SIZE 100
#define DATACOUNT 1000
#define LAMBDA 0.5

// CSV
void CSV_Read(const char *filename, double **x, double *y);

// LOR
inline double LOR_Sigmoid(double z);
double LOR_Predict(double *x, double *w, double bias);
inline double LOR_LossFunction(double y, double y_pre);
double LOR_Gradient(double *x, double y, double y_pre, double *w, double *w_gd, double *bias_gd);
inline double LOR_GradientUpdate(double *w, double *bias, double *w_gd, double bias_gd);
int LOR_Train(double **x, double *y, double *w, double *bias);
inline int LOR_BinaryClass(double *x, double *w, double bias);

// L2
double REGULARIZATION_L2(double *w);

// Shuffle
void SHUFFLE_FisherYates(double **x, double *y);

int main(int agrc, char* agrv[])
{}

void CSV_Read(const char *filename, double **x, double *y)
{
    char buffer[2048];
    int collumn, row;

    row = 0;
    FILE *fp = fopen(filename, "r");
    if (!fp) return;

    while (fgets(buffer, sizeof(buffer), fp)) 
    {
        if (buffer[0] == '\n' || buffer[0] == '\0') continue;

        double vals[FEATURES];
        char *token;

        collumn = 0;
        token = strtok(buffer, ",");
        while (token && collumn < FEATURES) 
        {
        vals[collumn++] = atof(token);
        token = strtok(NULL, ",");
        }

        for (int c = 0; c < FEATURES; c++)
            x[row][c] = vals[c];
        y[row] = vals[FEATURES];
        row++;
    }

    fclose(fp);
}

inline double LOR_Sigmoid(double z)
{
    return 1/(1+exp(z));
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

inline double LOR_LossFunction(double y, double y_pre)
{
    return -(y * log(y_pre) + (1-y) * log(1 - y_pre));
}

double LOR_Gradient(double *x, double y, double y_pre, double *w, double *w_gd, double *bias_gd)
{
    if(x == NULL || w_gd == NULL || bias_gd == NULL) return 0.0;

    for(int i = 0; i < FEATURES; i++)
        w_gd[i] += (y_pre - y) * x[i] + LAMBDA * w[i];
    *bias_gd = y_pre - y;
}

inline double LOR_GradientUpdate(double *w, double *bias, double *w_gd, double bias_gd)
{
    if(w == NULL || bias == NULL || w_gd == NULL) return 0.0;

    for(int i = 0; i < FEATURES; i++)
        w[i] -= LEARNINGRATE * w_gd[i];
    *bias -= LEARNINGRATE * bias_gd;
}

int LOR_Train(double **x, double *y, double *w, double *bias)
{
    if(x == NULL || y == NULL || w == NULL || bias == NULL) return 0.0;

    double y_pre[FEATURES], bias_gd, w_gd[FEATURES];
    int end, start;
    
    for(int i = 0; i < EPOCH; i++)
    {
        SHUFFLE_FisherYates(x, y);

        for (start = 0; start < DATACOUNT; start += BATCH_SIZE) 
        {
            end = start + BATCH_SIZE;
            if (end > DATACOUNT) end = DATACOUNT;

            bias_gd = 0.0;
            for (int i = 0; i < FEATURES; i++)
                w_gd[i] = 1.0;

            for (int i = start; i < end; i++) 
            {
                y_pre[i] = LOR_Sigmoid(LOR_Predict(x[i], w, *bias));
                LOR_Gradient(x[i], y[i], y_pre[i], w, w_gd, &bias_gd);
            }

            for(int i = 0; i < FEATURES; i++) w_gd[i] /= BATCH_SIZE;
            bias_gd /= BATCH_SIZE;

            LOR_GradientUpdate(w, &bias, w_gd, bias_gd);
        }
    }
    return 1;
}

inline int LOR_BinaryClass(double *x, double *w, double bias)
{
    return LOR_Sigmoid(LOR_Predict(x, w, bias)) > THREDSOLD ? 1 : 0;
}

double REGULARIZATION_L2(double *w)
{
    double l2;

    l2 = 0.0;
    for(int i = 0; i < FEATURES; i++)
        l2 += w[i] * w[i];
    l2 *= LAMBDA;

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