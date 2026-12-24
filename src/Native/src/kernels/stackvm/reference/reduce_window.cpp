/* Copyright 2019-2021 Canaan Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <nncase/kernels/kernel_context.h>
#include <nncase/kernels/kernel_utils.h>
#include <nncase/kernels/stackvm/tensor_ops.h>
#include <nncase/runtime/allocator.h>
#include <nncase/runtime/host_buffer.h>
#include <nncase/runtime/util.h>

using namespace nncase;
using namespace nncase::runtime;
using namespace nncase::runtime::stackvm;
using namespace nncase::kernels;

namespace {
struct identity_window {
    float operator()(float src, NNCASE_UNUSED int32_t window) const noexcept {
        return src;
    }
};

template <class TBinaryOp, class TWindowOp>
result<void> reduce_window2d_impl(
    const float *input, float init_value, float *output,
    gsl::span<const size_t> in_shape, gsl::span<const size_t> in_strides,
    gsl::span<const size_t> out_strides, const padding &padding_h,
    const padding &padding_w, int32_t filter_h, int32_t filter_w,
    int32_t stride_h, int32_t stride_w, int32_t dilation_h, int32_t dilation_w,
    value_range<float> fused_activation, TBinaryOp &&binary_op,
    TWindowOp &&window_op, bool count_include_pad, size_t out_h, size_t out_w,
    NNCASE_UNUSED kernel_context &context) noexcept {

    // Strides applied directly: building a dims_t per element (offset of
    // fixed_dims) dominated the run time (43 ms for a 56x56 global sum).
    const size_t is0 = in_strides[0], is1 = in_strides[1], is2 = in_strides[2],
                 is3 = in_strides[3];
    const size_t os0 = out_strides[0], os1 = out_strides[1],
                 os2 = out_strides[2], os3 = out_strides[3];
    for (size_t batch = 0; batch < in_shape[0]; batch++) {
        for (size_t oc = 0; oc < in_shape[1]; oc++) {
            const float *in_plane = input + batch * is0 + oc * is1;
            for (size_t oy = 0; oy < out_h; oy++) {
                for (size_t ox = 0; ox < out_w; ox++) {
                    const int32_t in_y_origin =
                        ((int32_t)oy * stride_h) - padding_h.before;
                    const int32_t in_x_origin =
                        ((int32_t)ox * stride_w) - padding_w.before;
                    const size_t filter_y_start = (size_t)std::max(
                        0, (-in_y_origin + dilation_h - 1) / dilation_h);
                    const size_t filter_y_end = (size_t)std::min(
                        filter_h,
                        ((int32_t)in_shape[2] - in_y_origin + dilation_h - 1) /
                            dilation_h);
                    const size_t filter_x_start = (size_t)std::max(
                        0, (-in_x_origin + dilation_w - 1) / dilation_w);
                    const size_t filter_x_end = (size_t)std::min(
                        filter_w,
                        ((int32_t)in_shape[3] - in_x_origin + dilation_w - 1) /
                            dilation_w);
                    float value = init_value;
                    int32_t kernel_count = 0;

                    for (size_t ky = filter_y_start; ky < filter_y_end; ky++) {
                        for (size_t kx = filter_x_start; kx < filter_x_end;
                             kx++) {
                            const size_t in_y = in_y_origin + dilation_h * ky;
                            const size_t in_x = in_x_origin + dilation_w * kx;

                            const float in_v =
                                in_plane[in_y * is2 + in_x * is3];

                            value = binary_op(value, in_v);
                            kernel_count++;
                        }
                    }

                    if (count_include_pad) {
                        kernel_count = filter_h * filter_w;
                    }

                    output[batch * os0 + oc * os1 + oy * os2 + ox * os3] =
                        kernels::detail::apply_activation(
                            window_op(value, kernel_count), fused_activation);
                }
            }
        }
    }

    return ok();
}
} // namespace

#define REDUCE_WINDOW2D_IMPL(op, reducer, post_process)                        \
    case op:                                                                   \
        return reduce_window2d_impl(                                           \
            input, init_value, output, in_shape, in_strides, out_strides,      \
            padding_h, padding_w, filter_h, filter_w, stride_h, stride_w,      \
            dilation_h, dilation_w, fused_activation, reducer, post_process,   \
            count_include_pad, out_h, out_w, context)

#define REDUCE_WINDOW2D_IMPL_NO_POST(op, reducer)                              \
    case op:                                                                   \
        return reduce_window2d_impl(                                           \
            input, init_value, output, in_shape, in_strides, out_strides,      \
            padding_h, padding_w, filter_h, filter_w, stride_h, stride_w,      \
            dilation_h, dilation_w, fused_activation, reducer,                 \
            identity_window(), count_include_pad, out_h, out_w, context)

result<void> reduce_window2d_impl(
    reduce_op_t op, const float *input, float init_value, float *output,
    gsl::span<const size_t> in_shape, gsl::span<const size_t> in_strides,
    gsl::span<const size_t> out_strides, const padding &padding_h,
    const padding &padding_w, int32_t filter_h, int32_t filter_w,
    int32_t stride_h, int32_t stride_w, int32_t dilation_h, int32_t dilation_w,
    value_range<float> fused_activation, bool count_include_pad, size_t out_h,
    size_t out_w, kernel_context &context) noexcept {
#if __riscv_vector
    // Global sum: interleave independent planes, retaining each plane's
    // serial FP32 addition order. Leave padding and strided views unchanged.
    if (op == reduce_op_t::sum && out_h == 1 && out_w == 1 &&
        filter_h > 0 && filter_w > 0 && in_shape[2] == size_t(filter_h) &&
        in_shape[3] == size_t(filter_w) && dilation_h == 1 && dilation_w == 1 &&
        !padding_h.before && !padding_w.before &&
        in_strides[3] == 1 && in_strides[2] == in_shape[3]) {
        const size_t plane = in_shape[2] * in_shape[3];
        for (size_t n = 0; n < in_shape[0]; ++n) {
            size_t c = 0;
            const auto step = in_strides[1];
            for (; c + 4 <= in_shape[1]; c += 4) {
                auto p = input + n * in_strides[0] + c * step;
                float a = init_value, b = init_value, d = init_value, e = init_value;
                for (size_t j = 0; j < plane; ++j) {
                    a += p[j];
                    b += p[j + step];
                    d += p[j + 2 * step];
                    e += p[j + 3 * step];
                }
                auto q = output + n * out_strides[0] + c * out_strides[1];
                q[0] = kernels::detail::apply_activation(a, fused_activation);
                q[out_strides[1]] = kernels::detail::apply_activation(b, fused_activation);
                q[2 * out_strides[1]] = kernels::detail::apply_activation(d, fused_activation);
                q[3 * out_strides[1]] = kernels::detail::apply_activation(e, fused_activation);
            }
            for (; c < in_shape[1]; ++c) {
                auto p = input + n * in_strides[0] + c * step;
                float a = init_value;
                for (size_t j = 0; j < plane; ++j)
                    a += p[j];
                output[n * out_strides[0] + c * out_strides[1]] =
                    kernels::detail::apply_activation(a, fused_activation);
            }
        }
        return ok();
    }
#endif
    switch (op) {
        REDUCE_WINDOW2D_IMPL(
            reduce_op_t::mean, std::plus<float>(),
            [](float v, int32_t block_size) { return v / (float)block_size; });
        REDUCE_WINDOW2D_IMPL_NO_POST(
            reduce_op_t::min, [](float a, float b) { return std::min(a, b); });
        REDUCE_WINDOW2D_IMPL_NO_POST(
            reduce_op_t::max, [](float a, float b) { return std::max(a, b); });
        REDUCE_WINDOW2D_IMPL_NO_POST(reduce_op_t::sum, std::plus<float>());
    default:
        return err(std::errc::not_supported);
    }
}

size_t get_pooled_output_size(size_t size, int32_t filter, int32_t stride,
                              int32_t dilation, const padding &padding,
                              bool ceil_mode) {
    if (!ceil_mode) {
        return kernels::detail::get_windowed_output_size(size, filter, stride,
                                                         dilation, padding);
    }

    // ONNX/PyTorch ceil_mode: round up, but the last window has to start
    // inside the input or the leading padding.
    const auto effective_filter_size = (filter - 1) * dilation + 1;
    const auto span = (int32_t)size + padding.before + padding.after -
                      effective_filter_size;
    auto out_size = (span + stride - 1) / stride + 1;
    if ((out_size - 1) * stride >= (int32_t)size + padding.before) {
        out_size--;
    }
    return (size_t)out_size;
}

dims_t infer_shape(gsl::span<const size_t> in_shape,
                   gsl::span<const size_t> filter,
                   gsl::span<const size_t> stride,
                   gsl::span<const size_t> dilation,
                   const paddings_t &paddings, bool ceil_mode) {
    dims_t new_shape(in_shape);
    new_shape[2] = get_pooled_output_size(in_shape[2], filter[0], stride[0],
                                          dilation[0], paddings[0], ceil_mode);
    new_shape[3] = get_pooled_output_size(in_shape[3], filter[1], stride[1],
                                          dilation[1], paddings[1], ceil_mode);
    return new_shape;
}

result<value_t> nncase::kernels::stackvm::reduce_window2d(
    reduce_op_t reduce_op, value_t input, value_t init_value, value_t filter,
    value_t stride, value_t padding, value_t dilation,
    value_t ceil_mode, value_t count_include_pad, value_t output,
    kernel_context &context) {
    try_f32_input(input_mem, input);
    try_to_scalar(init_v, init_value, float);
    try_dims(filter_value, filter);
    try_dims(strides_value, stride);
    try_dims(dilations_value, dilation);
    try_paddings(pads, padding);
    try_to_scalar(ceil_mode_value, ceil_mode, bool);
    try_to_scalar(count_include_pad_value, count_include_pad, bool);
    auto out_shape = infer_shape(input_tensor->shape(), filter_value,
                                 strides_value, dilations_value, pads,
                                 ceil_mode_value);
    try_f32_output(out_mem, output, out_shape);
    try_(reduce_window2d_impl(
        reduce_op, input_mem, init_v, out_mem, input_tensor->shape(),
        input_tensor->strides(), output_tensor->strides(), pads[0], pads[1],
        filter_value[0], filter_value[1], strides_value[0], strides_value[1],
        dilations_value[0], dilations_value[1], value_range<float>::full(),
        count_include_pad_value, out_shape[2], out_shape[3], context));
    return ok(output);
}
