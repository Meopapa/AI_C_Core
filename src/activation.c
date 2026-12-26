#include "activation.h"

#include <math.h>
#include <stddef.h>

static int tensor_is_valid(const Tensor *tensor)
{
    return tensor && tensor->data && tensor->shape && tensor->ndim > 0 &&
           TENSOR_TensorSize(tensor) > 0;
}

int TENSOR_Sigmoid(Tensor *tensor)
{
    if (!tensor_is_valid(tensor)) return 0;
    size_t size = TENSOR_TensorSize(tensor);
    for (size_t i = 0; i < size; ++i)
        tensor->data[i] = 1.0 / (1.0 + exp(-tensor->data[i]));
    return 1;
}

int TENSOR_Softmax(Tensor *tensor, int dim, int method)
{
    if (!tensor_is_valid(tensor) || (method != 0 && method != 1)) return 0;
    if (dim < 0) dim += tensor->ndim;
    if (dim < 0 || dim >= tensor->ndim) return 0;

    size_t outer = 1;
    size_t inner = 1;
    for (int axis = 0; axis < dim; ++axis) outer *= (size_t)tensor->shape[axis];
    for (int axis = dim + 1; axis < tensor->ndim; ++axis)
        inner *= (size_t)tensor->shape[axis];
    size_t target = (size_t)tensor->shape[dim];

    for (size_t o = 0; o < outer; ++o) {
        for (size_t i = 0; i < inner; ++i) {
            size_t base = o * target * inner + i;
            double max_value = tensor->data[base];
            for (size_t j = 1; j < target; ++j) {
                double value = tensor->data[base + j * inner];
                if (value > max_value) max_value = value;
            }

            double sum = 0.0;
            for (size_t j = 0; j < target; ++j) {
                size_t index = base + j * inner;
                tensor->data[index] = exp(tensor->data[index] - max_value);
                sum += tensor->data[index];
            }
            for (size_t j = 0; j < target; ++j)
                tensor->data[base + j * inner] /= sum;
        }
    }
    return 1;
}

int TENSOR_ReLU(Tensor *tensor)
{
    if (!tensor_is_valid(tensor)) return 0;
    size_t size = TENSOR_TensorSize(tensor);
    for (size_t i = 0; i < size; ++i)
        if (tensor->data[i] < 0.0) tensor->data[i] = 0.0;
    return 1;
}

int TENSOR_GELU(Tensor *tensor)
{
    if (!tensor_is_valid(tensor)) return 0;
    const double sqrt_two_over_pi = 0.7978845608028654;
    size_t size = TENSOR_TensorSize(tensor);
    for (size_t i = 0; i < size; ++i) {
        double x = tensor->data[i];
        tensor->data[i] = 0.5 * x *
            (1.0 + tanh(sqrt_two_over_pi * (x + 0.044715 * x * x * x)));
    }
    return 1;
}

int TENSOR_Tanh(Tensor *tensor)
{
    if (!tensor_is_valid(tensor)) return 0;
    size_t size = TENSOR_TensorSize(tensor);
    for (size_t i = 0; i < size; ++i) tensor->data[i] = tanh(tensor->data[i]);
    return 1;
}

int TENSOR_Swish(Tensor *tensor)
{
    if (!tensor_is_valid(tensor)) return 0;
    size_t size = TENSOR_TensorSize(tensor);
    for (size_t i = 0; i < size; ++i) {
        double x = tensor->data[i];
        tensor->data[i] = x / (1.0 + exp(-x));
    }
    return 1;
}

int TENSOR_HardSigmoid(Tensor *tensor)
{
    if (!tensor_is_valid(tensor)) return 0;
    size_t size = TENSOR_TensorSize(tensor);
    for (size_t i = 0; i < size; ++i) {
        double value = (tensor->data[i] + 3.0) / 6.0;
        tensor->data[i] = value < 0.0 ? 0.0 : (value > 1.0 ? 1.0 : value);
    }
    return 1;
}

int TENSOR_HardSwish(Tensor *tensor)
{
    if (!tensor_is_valid(tensor)) return 0;
    size_t size = TENSOR_TensorSize(tensor);
    for (size_t i = 0; i < size; ++i) {
        double x = tensor->data[i];
        double gate = (x + 3.0) / 6.0;
        if (gate < 0.0) gate = 0.0;
        if (gate > 1.0) gate = 1.0;
        tensor->data[i] = x * gate;
    }
    return 1;
}

int TENSOR_LeakyReLU(Tensor *tensor, double alpha)
{
    if (!tensor_is_valid(tensor)) return 0;
    size_t size = TENSOR_TensorSize(tensor);
    for (size_t i = 0; i < size; ++i)
        if (tensor->data[i] < 0.0) tensor->data[i] *= alpha;
    return 1;
}

int TENSOR_BiasNorm(Tensor *tensor, const Tensor *bias, double log_scale)
{
    if (!tensor_is_valid(tensor) || !bias || !bias->data ||
        bias->ndim != 1 || bias->shape[0] != tensor->shape[tensor->ndim - 1])
        return 0;

    size_t channels = (size_t)bias->shape[0];
    size_t rows = TENSOR_TensorSize(tensor) / channels;
    double scale = exp(log_scale);
    for (size_t row = 0; row < rows; ++row) {
        size_t offset = row * channels;
        double sum_squared_diff = 0.0;
        for (size_t channel = 0; channel < channels; ++channel) {
            double diff = tensor->data[offset + channel] - bias->data[channel];
            sum_squared_diff += diff * diff;
        }
        double inverse_std = 1.0 / sqrt(sum_squared_diff / channels + 1e-10);
        for (size_t channel = 0; channel < channels; ++channel)
            tensor->data[offset + channel] *= inverse_std * scale;
    }
    return 1;
}

int TENSOR_Swoosh(Tensor *tensor, char type)
{
    if (!tensor_is_valid(tensor) || (type != 'l' && type != 'r')) return 0;
    double offset = type == 'l' ? 4.0 : 1.0;
    double linear = 0.08;
    double block = type == 'l' ? 0.035 : 0.313261687;
    size_t size = TENSOR_TensorSize(tensor);
    for (size_t i = 0; i < size; ++i) {
        double x = tensor->data[i];
        double z = x - offset;
        double softplus = z > 0.0 ? z + log1p(exp(-z)) : log1p(exp(z));
        tensor->data[i] = softplus - linear * x - block;
    }
    return 1;
}

int TENSOR_BatchNorm(Tensor *tensor,
                     const Tensor *weight,
                     const Tensor *bias,
                     const Tensor *running_mean,
                     const Tensor *running_var,
                     double eps)
{
    if (!tensor_is_valid(tensor) || tensor->ndim < 2 ||
        !isfinite(eps) || eps <= 0.0)
        return 0;

    if (!tensor_is_valid(running_mean) || running_mean->ndim != 1 || running_mean->shape[0] != tensor->shape[1] ||
        !tensor_is_valid(running_var)  || running_var->ndim != 1  || running_var->shape[0] != tensor->shape[1])
        return 0;

    if (weight && (!tensor_is_valid(weight) || weight->ndim != 1 || weight->shape[0] != tensor->shape[1]))
        return 0;
    if (bias && (!tensor_is_valid(bias) || bias->ndim != 1 || bias->shape[0] != tensor->shape[1]))
        return 0;

    for (int c = 0; c < tensor->shape[1]; ++c) {
        if (!isfinite(running_var->data[c]) || running_var->data[c] + eps <= 0.0)
            return 0;
    }

    // Resize về [batch, channels, spatial]
    size_t batch = (size_t)tensor->shape[0];
    size_t channels = (size_t)tensor->shape[1];
    size_t spatial = 1;
    for (int axis = 2; axis < tensor->ndim; ++axis)
        spatial *= (size_t)tensor->shape[axis];


    // y = ((x - running_mean) / sqrt(running_var + eps)) * weight + bias
    // scale = weight / sqrt(running_var + eps)
    // shift = bias - running_mean * scale
    for (size_t c = 0; c < channels; ++c) {
        double scale = (weight ? weight->data[c] : 1.0) / sqrt(running_var->data[c] + eps);
        double shift = (bias ? bias->data[c] : 0.0) - running_mean->data[c] * scale;

        for (size_t n = 0; n < batch; ++n) {
            size_t offset = (n * channels + c) * spatial;
            for (size_t s = 0; s < spatial; ++s) {
                tensor->data[offset + s] = tensor->data[offset + s] * scale + shift;
            }
        }
    }
    return 1;
}
