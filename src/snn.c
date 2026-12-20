#include "snn.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static size_t tensor_size(const Tensor *tensor)
{
    if (!tensor || !tensor->data) return 0;
    size_t size = TENSOR_TensorSize(tensor);
    return size <= SIZE_MAX / sizeof(double) ? size : 0;
}

static int has_shape(const Tensor *tensor, int ndim, const int *shape)
{
    return tensor_size(tensor) && tensor->ndim == ndim &&
           memcmp(tensor->shape, shape, (size_t)ndim * sizeof(int)) == 0;
}

static int compute_output_dim(int input_dim, int kernel_size,
                              int stride, int padding)
{
    if (input_dim <= 0 || kernel_size <= 0 || stride <= 0 || padding < 0)
        return 0;

    long long padded = (long long)input_dim + 2LL * (long long)padding;
    if (padded < (long long)kernel_size || padded > INT_MAX) return 0;

    long long output_dim = (padded - (long long)kernel_size) / stride + 1;
    return output_dim > 0 && output_dim <= INT_MAX ? (int)output_dim : 0;
}

static int merge_batch_dims(const Tensor *input, const Tensor *output,
                            int has_time_axis, int *batch_out)
{
    if (!has_time_axis) {
        if (output->shape[0] != input->shape[0]) return 0;
        *batch_out = input->shape[0];
        return 1;
    }

    if (output->shape[0] != input->shape[0] ||
        output->shape[1] != input->shape[1])
        return 0;

    if (input->shape[0] > INT_MAX / input->shape[1]) return 0;
    *batch_out = input->shape[0] * input->shape[1];
    return 1;
}


// LIF

int SNN_Reset(Tensor *voltage, double reset)    
{
    size_t size = tensor_size(voltage);
    if (!size || !isfinite(reset)) return 0;

    for (size_t i = 0; i < size; ++i) voltage->data[i] = reset;
    return 1;
}

int SNN_MultiStepLIF(const Tensor *input, Tensor *spikes, Tensor *voltage,
                     double tau, double threshold, double reset)
{
    size_t input_size = tensor_size(input);
    if (!input_size || !has_shape(spikes, input->ndim, input->shape))
        return 0;

    int steps = input->shape[0];
    if (steps <= 0 || !isfinite(tau) || tau <= 1.0 ||
        !isfinite(threshold) || !isfinite(reset) || threshold <= reset)
        return 0;

    if (voltage) {
        int scalar_shape[] = {1};
        int ndim = input->ndim == 1 ? 1 : input->ndim - 1;
        const int *shape = input->ndim == 1 ? scalar_shape : input->shape + 1;
        if (!has_shape(voltage, ndim, shape) ||
            voltage->data == input->data || voltage->data == spikes->data)
            return 0;
    }

    size_t neurons = input_size / (size_t)steps;
    for (size_t i = 0; i < neurons; ++i) {
        double u = voltage ? voltage->data[i] : reset;

        for (int t = 0; t < steps; ++t) {
            size_t index = (size_t)t * neurons + i;

            double h = u + (input->data[index] - (u - reset)) / tau;

            int fired = h >= threshold;
            spikes->data[index] = fired ? 1.0 : 0.0;
            u = fired ? reset : h;
        }

        if (voltage) voltage->data[i] = u;
    }
    return 1;
}


// Convolution

int SNN_Conv2d(const Tensor *input, Tensor *output, const Tensor *kernel,
               const Tensor *bias, int stride_h, int stride_w,
               int pad_h, int pad_w, int groups)
{
    if (!tensor_size(input) || !tensor_size(output) || !tensor_size(kernel))
        return 0;
    if (output->data == input->data || output->data == kernel->data)
        return 0;
    if (bias && (!tensor_size(bias) || output->data == bias->data))
        return 0;

    if ((input->ndim != 4 && input->ndim != 5) ||
        output->ndim != input->ndim || kernel->ndim != 4 || groups <= 0)
        return 0;

    int has_time_axis = input->ndim == 5;
    int batch = 0;
    if (!merge_batch_dims(input, output, has_time_axis, &batch)) return 0;

    int c_axis = has_time_axis ? 2 : 1;
    int h_axis = c_axis + 1;
    int w_axis = c_axis + 2;

    int in_channels = input->shape[c_axis];
    int out_channels = output->shape[c_axis];
    if (in_channels % groups != 0 || out_channels % groups != 0 ||
        kernel->shape[0] != out_channels ||
        kernel->shape[1] != in_channels / groups)
        return 0;
    if (bias && (bias->ndim != 1 || bias->shape[0] != out_channels))
        return 0;

    int expected_h = compute_output_dim(input->shape[h_axis], kernel->shape[2],
                                        stride_h, pad_h);
    int expected_w = compute_output_dim(input->shape[w_axis], kernel->shape[3],
                                        stride_w, pad_w);
    if (!expected_h || !expected_w ||
        output->shape[h_axis] != expected_h ||
        output->shape[w_axis] != expected_w)
        return 0;

    int in_shape[4] = {batch, in_channels, input->shape[h_axis], input->shape[w_axis]};
    int out_shape[4] = {batch, out_channels, expected_h, expected_w};
    Tensor in_view = {input->data, in_shape, 4};
    Tensor out_view = {output->data, out_shape, 4};

    return TENSOR_conv2d(&in_view, &out_view, kernel, bias,
                         stride_h, stride_w, pad_h, pad_w, groups);
}

int SNN_Conv1d(const Tensor *input, Tensor *output, const Tensor *kernel,
               const Tensor *bias, int stride, int padding, int groups)
{
    if (!tensor_size(input) || !tensor_size(output) || !tensor_size(kernel))
        return 0;
    if (output->data == input->data || output->data == kernel->data)
        return 0;
    if (bias && (!tensor_size(bias) || output->data == bias->data))
        return 0;

    if ((input->ndim != 3 && input->ndim != 4) ||
        output->ndim != input->ndim || kernel->ndim != 3 || groups <= 0)
        return 0;

    int has_time_axis = input->ndim == 4;
    int batch = 0;
    if (!merge_batch_dims(input, output, has_time_axis, &batch)) return 0;

    int c_axis = has_time_axis ? 2 : 1;
    int l_axis = c_axis + 1;

    int in_channels = input->shape[c_axis];
    int out_channels = output->shape[c_axis];
    if (in_channels % groups != 0 || out_channels % groups != 0 ||
        kernel->shape[0] != out_channels ||
        kernel->shape[1] != in_channels / groups)
        return 0;
    if (bias && (bias->ndim != 1 || bias->shape[0] != out_channels))
        return 0;

    int expected_l = compute_output_dim(input->shape[l_axis], kernel->shape[2],
                                        stride, padding);
    if (!expected_l || output->shape[l_axis] != expected_l) return 0;

    int in_shape[4] = {batch, in_channels, 1, input->shape[l_axis]};
    int out_shape[4] = {batch, out_channels, 1, expected_l};
    int kernel_shape[4] = {out_channels, kernel->shape[1], 1, kernel->shape[2]};
    Tensor in_view = {input->data, in_shape, 4};
    Tensor out_view = {output->data, out_shape, 4};
    Tensor kernel_view = {kernel->data, kernel_shape, 4};

    return TENSOR_conv2d(&in_view, &out_view, &kernel_view, bias,
                         1, stride, 0, padding, groups);
}

// Maxpool
int snn_Maxpool2d(Tensor* input, Tensor* output, int kernel_h, int kernel_w, 
                  int stride_h, int stride_w, int pad_h, int pad_w, int dilation_h, int dilation_w){
    if (!input || !output || input->ndim < 2 || output->ndim < 2 
        || kernel_h <= 0 || kernel_w <= 0 
        || stride_h <= 0 || stride_w <= 0 
        || pad_h < 0 || pad_w < 0 
        || dilation_h <= 0 || dilation_w <= 0){
        return 0;
    }
    int h_index = input->ndim - 2;
    int w_index = input->ndim - 1;
    int in_h = input->shape[h_index];
    int in_w = input->shape[w_index];
    
    int new_size_kn_h = dilation_h * (kernel_h - 1) + 1;
    int new_size_kn_w = dilation_w * (kernel_w - 1) + 1;

    if( in_h <= 0 || in_w <= 0||
        new_size_kn_h > in_h + 2*pad_h || 
        new_size_kn_w > in_w + 2*pad_w) 
        return 0;
    int out_h = (in_h + 2 * pad_h - new_size_kn_h) / stride_h + 1;
    int out_w = (in_w + 2 * pad_w - new_size_kn_w) / stride_w + 1;
    if(output->shape[h_index] != out_h || output->shape[w_index] != out_w) return 0;

    size_t planes = 1;
    for(int i = 0; i < h_index; i++){
        if(input->shape[i] <= 0 || input->shape[i] != output->shape[i]) return 0;
        planes *= (size_t) input->shape[i];
    }
    size_t in_plane_size = (size_t)in_h * (size_t)in_w;
    size_t out_plane_size = (size_t)out_h * (size_t)out_w;

    for(int p = 0; p < planes; p++){
        size_t in_offset = p * in_plane_size;
        size_t out_offset = p * out_plane_size;
        
        for(int oh = 0; oh < out_h; oh++){
            for(int ow = 0; ow < out_w; ow++){
                int has_val = 0;
                double max_val = 0.0;
                int top = oh * stride_h - pad_h;
                int left = ow * stride_w - pad_w;
                for(int kh = 0; kh < kernel_h; kh++){
                    int ih = top + kh * dilation_h;
                    if (ih < 0 || ih >= in_h) continue;
                    for (int kw = 0; kw < kernel_w; ++kw) {
                        int iw = left + kw * dilation_w;
                        if (iw < 0 || iw >= in_w) continue;
                        double v = input->data[in_offset + (size_t)ih * (size_t)in_w + (size_t)iw];
                        if (!has_val || v > max_val) {
                            max_val = v;
                            has_val = 1;
                        }
                    }
                }
                output->data[out_offset + (size_t)oh * (size_t)out_w + (size_t)ow] = max_val;
            }
        }
    }
    return 1;
}