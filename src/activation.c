#include <stdio.h>
#include <math.h>
#include "../lib/activation.h"

inline double sigmoid(double z)
{
    return 1/(1 + exp(-z));
}

inline double tanh(double z)
{
    return;
}