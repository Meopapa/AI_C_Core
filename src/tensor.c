#include "tensor.h"

#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Tính tổng số phần tử của một tensor
static size_t shape_size(int ndim, const int *shape)     
{
    if (ndim <= 0 || shape == NULL) return 0;

    size_t size = 1;

    for (int i = 0; i < ndim; ++i) {
        if (shape[i] <= 0 || size > SIZE_MAX / (size_t)shape[i]) return 0;
        size *= (size_t)shape[i];
    }

    return size;
}


// Chuyển tọa độ trong tensor nhiều nhiều thành chỉ số trong tensor 1 chiều 
// tọa độ (n, c, h, w) trong tensor 4D [N, C, H, W] ---> index = ((n * C + c) * H + h) * W + w   (quy tắc Horner)
static size_t index_from_coordinates(int ndim, const int *shape,     
                                     const int *coordinates)
{
    size_t index = 0;

    for (int i = 0; i < ndim; ++i) {
        if (coordinates[i] < 0 || coordinates[i] >= shape[i]) return SIZE_MAX;
        index = index * (size_t)shape[i] + (size_t)coordinates[i];
    }

    return index;
}


// So sánh kích thước của 2 tensor *left và *right
static int shapes_equal(const Tensor *left, const Tensor *right)
{
    if (!left || !right || left->ndim != right->ndim) return 0;

    for (int i = 0; i < left->ndim; ++i) {
        if (left->shape[i] != right->shape[i]) return 0;
    }

    return 1;
}

size_t TENSOR_TensorSize(const Tensor *tensor)
{
    if (!tensor) return 0;
    return shape_size(tensor->ndim, tensor->shape);
}

// Hàm public để đổi tọa độ nhiều chiều sang chỉ số 1 chiều
size_t TENSOR_Index(const Tensor *tensor, const int *indices)
{
    if (!tensor || !indices) return SIZE_MAX;
    return index_from_coordinates(tensor->ndim, tensor->shape, indices);
}

int TENSOR_Create(Tensor **tensor, int ndim, const int *shape)
{
    if (!tensor || ndim <= 0 || !shape) return 0;
    size_t size = shape_size(ndim, shape);
    if (!size) return 0;

    Tensor *created = malloc(sizeof(*created));
    if (!created) return 0;

    created->shape = malloc((size_t)ndim * sizeof(*created->shape));
    created->data = malloc(size * sizeof(*created->data));
    if (!created->shape || !created->data) {
        free(created->shape);
        free(created->data);
        free(created);
        return 0;
    }

    memcpy(created->shape, shape, (size_t)ndim * sizeof(*shape));
    created->ndim = ndim;
    *tensor = created;
    return 1;
}

int TENSOR_Init(Tensor **tensor)
{
    if (!tensor || !*tensor || !(*tensor)->data) return 0;
    size_t size = TENSOR_TensorSize(*tensor);
    if (!size) return 0;
    memset((*tensor)->data, 0, size * sizeof(*(*tensor)->data));
    return 1;
}

int TENSOR_Free(Tensor **tensor)
{
    if (!tensor || !*tensor) return 0;
    free((*tensor)->data);
    free((*tensor)->shape);
    free(*tensor);
    *tensor = NULL;
    return 1;
}

double TENSOR_ScalarMul(const Tensor *tensor_1, const Tensor *tensor_2)
{
    if (!shapes_equal(tensor_1, tensor_2)) return 0.0;

    double sum = 0.0;
    size_t size = TENSOR_TensorSize(tensor_1);
    for (size_t i = 0; i < size; ++i) {
        sum += tensor_1->data[i] * tensor_2->data[i];
    }
    return sum;
}

int TENSOR_MatMul(Tensor *A, Tensor *B, Tensor *C)
{
    if (!A || !B || !C || A->ndim < 2 || A->ndim != B->ndim ||
        A->ndim != C->ndim) return 0;

    int last = A->ndim - 1;
    int matrix_row_axis = last - 1;
    if (A->shape[last] != B->shape[matrix_row_axis] ||
        C->shape[matrix_row_axis] != A->shape[matrix_row_axis] ||
        C->shape[last] != B->shape[last]) return 0;
    for (int i = 0; i < matrix_row_axis; ++i) {
        if (A->shape[i] != B->shape[i] || A->shape[i] != C->shape[i]) return 0;
    }

    size_t batches = 1;
    for (int i = 0; i < matrix_row_axis; ++i) {
        batches *= (size_t)A->shape[i];
    }
    size_t rows = (size_t)A->shape[matrix_row_axis];
    size_t inner = (size_t)A->shape[last];
    size_t columns = (size_t)B->shape[last];
    TENSOR_Init(&C);

    for (size_t batch = 0; batch < batches; ++batch) {
        size_t a_offset = batch * rows * inner;
        size_t b_offset = batch * inner * columns;
        size_t c_offset = batch * rows * columns;
        for (size_t row = 0; row < rows; ++row) {
            for (size_t k = 0; k < inner; ++k) {
                double value = A->data[a_offset + row * inner + k];
                for (size_t column = 0; column < columns; ++column) {
                    C->data[c_offset + row * columns + column] +=
                        value * B->data[b_offset + k * columns + column];
                }
            }
        }
    }
    return 1;
}

int TENSOR_Add(Tensor *dest, const Tensor *src)
{
    if (!shapes_equal(dest, src)) return 0;
    size_t size = TENSOR_TensorSize(dest);
    for (size_t i = 0; i < size; ++i) dest->data[i] += src->data[i];
    return 1;
}

Tensor *TENSOR_Sub(const Tensor *tensor_1, const Tensor *tensor_2)
{
    if (!shapes_equal(tensor_1, tensor_2)) return NULL;

    Tensor *result = NULL;
    if (!TENSOR_Create(&result, tensor_1->ndim, tensor_1->shape)) return NULL;
    size_t size = TENSOR_TensorSize(tensor_1);
    for (size_t i = 0; i < size; ++i) {
        result->data[i] = tensor_1->data[i] - tensor_2->data[i];
    }
    return result;
}

int TENSOR_Transpose(Tensor *tensor, const int *permutation, int ndim)
{
    if (!tensor || !permutation || ndim != tensor->ndim) return 0;

    int *new_shape = malloc((size_t)ndim * sizeof(*new_shape));
    int *coordinates = calloc((size_t)ndim, sizeof(*coordinates));
    int *old_coordinates = malloc((size_t)ndim * sizeof(*old_coordinates));
    unsigned char *seen = calloc((size_t)ndim, sizeof(*seen));
    size_t size = TENSOR_TensorSize(tensor);
    double *new_data = malloc(size * sizeof(*new_data));
    if (!new_shape || !coordinates || !old_coordinates || !seen || !new_data) {
        free(new_shape);
        free(coordinates);
        free(old_coordinates);
        free(seen);
        free(new_data);
        return 0;
    }

    for (int i = 0; i < ndim; ++i) {
        if (permutation[i] < 0 || permutation[i] >= ndim || seen[permutation[i]]) {
            free(new_shape);
            free(coordinates);
            free(old_coordinates);
            free(seen);
            free(new_data);
            return 0;
        }
        seen[permutation[i]] = 1;
        new_shape[i] = tensor->shape[permutation[i]];
    }

    for (size_t new_index = 0; new_index < size; ++new_index) {
        size_t remaining = new_index;
        for (int axis = ndim - 1; axis >= 0; --axis) {
            coordinates[axis] = (int)(remaining % (size_t)new_shape[axis]);
            remaining /= (size_t)new_shape[axis];
        }
        for (int axis = 0; axis < ndim; ++axis) {
            old_coordinates[permutation[axis]] = coordinates[axis];
        }
        size_t old_index = index_from_coordinates(ndim, tensor->shape, old_coordinates);
        new_data[new_index] = tensor->data[old_index];
    }

    free(tensor->shape);
    free(tensor->data);
    tensor->shape = new_shape;
    tensor->data = new_data;
    free(coordinates);
    free(old_coordinates);
    free(seen);
    return 1;
}

int TENSOR_Reshape(Tensor *tensor, int ndim, const int *new_shape)
{
    if (!tensor || !new_shape ||
        shape_size(ndim, new_shape) != TENSOR_TensorSize(tensor)) return 0;

    int *shape_copy = malloc((size_t)ndim * sizeof(*shape_copy));
    if (!shape_copy) return 0;
    memcpy(shape_copy, new_shape, (size_t)ndim * sizeof(*shape_copy));
    free(tensor->shape);
    tensor->shape = shape_copy;
    tensor->ndim = ndim;
    return 1;
}

int TENSOR_Mul(double num, Tensor *tensor)
{
    if (!tensor) return 0;
    size_t size = TENSOR_TensorSize(tensor);
    if (!size) return 0;
    for (size_t i = 0; i < size; ++i) tensor->data[i] *= num;
    return 1;
}

int TENSOR_Unsqueeze(Tensor *tensor, int dim)
{
    if (!tensor || dim < 0 || dim > tensor->ndim) return 0;
    int new_ndim = tensor->ndim + 1;
    int *new_shape = malloc((size_t)new_ndim * sizeof(*new_shape));
    if (!new_shape) return 0;

    for (int i = 0, old_axis = 0; i < new_ndim; ++i) {
        new_shape[i] = i == dim ? 1 : tensor->shape[old_axis++];
    }
    free(tensor->shape);
    tensor->shape = new_shape;
    tensor->ndim = new_ndim;
    return 1;
}

int TENSOR_Padding(Tensor *tensor, int pad_row, int pad_column, int pad_depth)
{
    if (!tensor || tensor->ndim < 3 || pad_row < 0 ||
        pad_column < 0 || pad_depth < 0) return 0;

    int *new_shape = malloc((size_t)tensor->ndim * sizeof(*new_shape));
    if (!new_shape) return 0;
    memcpy(new_shape, tensor->shape, (size_t)tensor->ndim * sizeof(*new_shape));
    int first_axis = tensor->ndim - 3;
    new_shape[first_axis] += 2 * pad_depth;
    new_shape[first_axis + 1] += 2 * pad_row;
    new_shape[first_axis + 2] += 2 * pad_column;
    size_t new_size = shape_size(tensor->ndim, new_shape);
    size_t old_size = TENSOR_TensorSize(tensor);
    double *new_data = calloc(new_size, sizeof(*new_data));
    int *coordinates = calloc((size_t)tensor->ndim, sizeof(*coordinates));
    int *old_coordinates = malloc((size_t)tensor->ndim * sizeof(*old_coordinates));
    if (!new_size || !new_data || !coordinates || !old_coordinates) {
        free(new_shape);
        free(new_data);
        free(coordinates);
        free(old_coordinates);
        return 0;
    }

    for (size_t old_index = 0; old_index < old_size; ++old_index) {
        size_t remaining = old_index;
        for (int axis = tensor->ndim - 1; axis >= 0; --axis) {
            old_coordinates[axis] = (int)(remaining % (size_t)tensor->shape[axis]);
            remaining /= (size_t)tensor->shape[axis];
        }
        memcpy(coordinates, old_coordinates, (size_t)tensor->ndim * sizeof(*coordinates));
        coordinates[first_axis] += pad_depth;
        coordinates[first_axis + 1] += pad_row;
        coordinates[first_axis + 2] += pad_column;
        size_t new_index = index_from_coordinates(tensor->ndim, new_shape, coordinates);
        new_data[new_index] = tensor->data[old_index];
    }

    free(tensor->shape);
    free(tensor->data);
    tensor->shape = new_shape;
    tensor->data = new_data;
    free(coordinates);
    free(old_coordinates);
    return 1;
}

// Phép tính 2D Convolution
// Input size: [N, C_in,  H_in,  W_in] 
// Kernel size: [C_out, C_in / groups, K_h, K_w]
// Output size: [N, C_out, H_out, W_out]   
// H_out = (H_in + 2 * pad_h - K_h) / stride_h + 1 (tương tự với W_out)
int TENSOR_conv2d(const Tensor *input, Tensor *output, const Tensor *kernel,
                  const Tensor *bias, int stride_h, int stride_w,
                  int pad_h, int pad_w, int groups)
{
    if (!input || !output || !kernel || input->ndim != 4 ||
        output->ndim != 4 || kernel->ndim != 4 ||
        stride_h <= 0 || stride_w <= 0 || pad_h < 0 || pad_w < 0 ||
        groups <= 0 || input->shape[1] % groups != 0 ||
        output->shape[1] % groups != 0) return 0;


    if (kernel->shape[0] != output->shape[1] ||
        kernel->shape[1] != input->shape[1] / groups ||
        output->shape[0] != input->shape[0] ||
        output->shape[2] != (input->shape[2] + 2 * pad_h - kernel->shape[2]) / stride_h + 1 ||
        output->shape[3] != (input->shape[3] + 2 * pad_w - kernel->shape[3]) / stride_w + 1)
        return 0;

    // bias chỉ được cộng 1 lần sâu mỗi lẫn kernel nhân tích vô hướng với cửa sổ trượt
    if (bias && (bias->ndim != 1 || bias->shape[0] != output->shape[1])) return 0;

    int in_channels_per_group = input->shape[1] / groups;
    int out_channels_per_group = output->shape[1] / groups;


    int input_coords[4], kernel_coords[4], output_coords[4];

    // 5 vòng lặp ngoài ---> chọn 1 output_pixel(n, out_channel, h, w)
    for (int n = 0; n < output->shape[0]; ++n) {                        
        for (int group = 0; group < groups; ++group) {                  
            for (int out_local = 0; out_local < out_channels_per_group; ++out_local) {
                int out_channel = group * out_channels_per_group + out_local;
                for (int h = 0; h < output->shape[2]; ++h) {            
                    for (int w = 0; w < output->shape[3]; ++w) {       
                        double sum = bias ? bias->data[out_channel] : 0.0;

                        // 3 vòng lặp trong ---> kernel làm việc với từng ô patch trong từng group
                        for (int in_local = 0; in_local < in_channels_per_group; ++in_local) {
                            int in_channel = group * in_channels_per_group + in_local;

                            // Tính chỉ số hàng và cột trong từng group
                            for (int kh = 0; kh < kernel->shape[2]; ++kh) {
                                int ih = h * stride_h - pad_h + kh;
                                if (ih < 0 || ih >= input->shape[2]) continue;
                                for (int kw = 0; kw < kernel->shape[3]; ++kw) {
                                    int iw = w * stride_w - pad_w + kw;
                                    if (iw < 0 || iw >= input->shape[3]) continue;

                                    // Tọa độ 4D của input_pixel(n, in_channel, ih, iw)
                                    input_coords[0] = n;
                                    input_coords[1] = in_channel;
                                    input_coords[2] = ih;
                                    input_coords[3] = iw;

                                    // Tọa độ 4D của mỗi kernel_weight: (out_channel, in_local, kh, kw)
                                    kernel_coords[0] = out_channel;
                                    kernel_coords[1] = in_local;
                                    kernel_coords[2] = kh;
                                    kernel_coords[3] = kw;

                                    // Cộng dồn tích vô hướng của kernel với từng patch
                                    sum += input->data[TENSOR_Index(input, input_coords)] *
                                           kernel->data[TENSOR_Index(kernel, kernel_coords)];
                                }
                            }
                        }

                        // Tọa độ 4D của output_pixel(n, out_channel, h, w) và gán value
                        output_coords[0] = n;
                        output_coords[1] = out_channel;
                        output_coords[2] = h;
                        output_coords[3] = w;
                        output->data[TENSOR_Index(output, output_coords)] = sum;
                    }
                }
            }
        }
    }
    return 1; 
}


int TENSOR_Linear(const Tensor *input, Tensor *output, const Tensor *weight,
                  const Tensor *bias)
{
    if (!input || !output || !weight || input->ndim < 1 ||
        output->ndim != input->ndim || weight->ndim != 2) return 0;

    int input_axis = input->ndim - 1;
    int output_axis = output->ndim - 1;
    if (weight->shape[1] != input->shape[input_axis] ||
        weight->shape[0] != output->shape[output_axis]) return 0;
    for (int axis = 0; axis < input_axis; ++axis) {
        if (input->shape[axis] != output->shape[axis]) return 0;
    }
    if (bias && (bias->ndim != 1 || bias->shape[0] != output->shape[output_axis]))
        return 0;

    size_t rows = 1;
    for (int axis = 0; axis < input_axis; ++axis) rows *= (size_t)input->shape[axis];
    size_t in_features = (size_t)input->shape[input_axis];
    size_t out_features = (size_t)output->shape[output_axis];
    for (size_t row = 0; row < rows; ++row) {
        for (size_t out = 0; out < out_features; ++out) {
            double sum = bias ? bias->data[out] : 0.0;
            for (size_t in = 0; in < in_features; ++in) {
                sum += input->data[row * in_features + in] *
                       weight->data[out * in_features + in];
            }
            output->data[row * out_features + out] = sum;
        }
    }
    return 1;
}

int TENSOR_Gather(const Tensor *input, Tensor *output, const int *indices,
                  int index_count, int dim)
{
    if (!input || !output || !indices || index_count <= 0 ||
        dim < 0 || dim >= input->ndim || output->ndim != input->ndim) return 0;
    for (int axis = 0; axis < input->ndim; ++axis) {
        int expected = axis == dim ? index_count : input->shape[axis];
        if (output->shape[axis] != expected) return 0;
    }
    for (int i = 0; i < index_count; ++i) {
        if (indices[i] < 0 || indices[i] >= input->shape[dim]) return 0;
    }

    size_t output_size = TENSOR_TensorSize(output);
    int *coordinates = malloc((size_t)input->ndim * sizeof(*coordinates));
    int *source_coordinates = malloc((size_t)input->ndim * sizeof(*source_coordinates));
    if (!coordinates || !source_coordinates) {
        free(coordinates);
        free(source_coordinates);
        return 0;
    }
    for (size_t index = 0; index < output_size; ++index) {
        size_t remaining = index;
        for (int axis = output->ndim - 1; axis >= 0; --axis) {
            coordinates[axis] = (int)(remaining % (size_t)output->shape[axis]);
            remaining /= (size_t)output->shape[axis];
        }
        memcpy(source_coordinates, coordinates, (size_t)input->ndim * sizeof(*coordinates));
        source_coordinates[dim] = indices[coordinates[dim]];
        output->data[index] = input->data[TENSOR_Index(input, source_coordinates)];
    }
    free(coordinates);
    free(source_coordinates);
    return 1;
}
