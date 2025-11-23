#include <stdio.h>
#include <stdlib.h>
#include "../../lib/matrix.h"
#include "../../lib/operation.h"

int LR_ReadData(const char* filename, Matrix** X, Matrix** Y);
int LR_Train(Matrix* X, Matrix* Y, Matrix** weights);


int main() 
{
    Matrix *x, *y, *weights, *y_pred;
}