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
#include "../../reference/ref_ops.h"
#include "../opt_ops.h"
#include <nncase/kernels/kernel_utils.h>
#include <nncase/runtime/runtime_op_utility.h>
#include <nncase/runtime/util.h>
#if __riscv_vector
#include <riscv_vector.h>
#endif

using namespace nncase;
using namespace nncase::runtime;
using namespace nncase::kernels;
using namespace nncase::kernels::stackvm;
using namespace nncase::kernels::stackvm::optimized;

#if __riscv_vector
// Preserve input order in the mean. Scaling before reduction also
// avoids overflowing the sum when all inputs are large and have the same sign.
static float get_mean_acc(const float *data, int n) {
    const float inv = 1.f / float(n);
    auto sum = vfmv_s_f_f32m1(vundefined_f32m1(), 0.f, 1);
    for (int i = 0; i < n;) {
        const size_t vl = vsetvl_e32m4(n - i);
        auto x = vfmul_vf_f32m4(vle32_v_f32m4(data + i, vl), inv, vl);
        sum = vfredosum_vs_f32m4_f32m1(sum, x, sum, vl);
        i += vl;
    }
    return vfmv_f_s_f32m1_f32(sum);
}

static float get_var_acc(const float *data, int n, float mean) {
    const size_t vl_max = vsetvlmax_e32m4();
    const size_t full = (size_t)n - (size_t)n % vl_max;
    auto acc = vfmv_v_f_f32m4(0.0f, vl_max);
    for (size_t i = 0; i < full; i += vl_max) {
        auto v = vfsub_vf_f32m4(vle32_v_f32m4(data + i, vl_max), mean, vl_max);
        acc = vfmacc_vv_f32m4(acc, v, v, vl_max);
    }
    auto sum = vfmv_s_f_f32m1(vundefined_f32m1(), 0.0f, 1);
    sum = vfredusum_vs_f32m4_f32m1(sum, acc, sum, vl_max);
    if (full < (size_t)n) {
        const size_t vl = vsetvl_e32m4(n - full);
        auto v = vfsub_vf_f32m4(vle32_v_f32m4(data + full, vl), mean, vl);
        sum = vfredusum_vs_f32m4_f32m1(sum, vfmul_vv_f32m4(v, v, vl), sum, vl);
    }
    return vfmv_f_s_f32m1_f32(sum) / (float)n;
}

result<void> layernorm_impl(const float *input, float *output,
                            const float *scale, const float *bias,
                            gsl::span<const size_t> in_shape, int32_t axis,
                            float epsilon) {
    if (axis < 0) {
        axis = (int)in_shape.size() + axis;
    }
    auto outer_size = 1;
    auto inner_size = 1;
    for (auto i = 0; i < axis; i++)
        outer_size *= in_shape[i];
    for (auto i = axis; i < static_cast<int>(in_shape.size()); i++)
        inner_size *= in_shape[i];

    for (int32_t batch = 0; batch < outer_size; batch++) {
        const float *src = input + batch * inner_size;
        float *dest = output + batch * inner_size;

        float mean = get_mean_acc(src, inner_size);

        float var_data = get_var_acc(src, inner_size, mean);

        const float inv = 1.f / sqrtf(var_data + epsilon);
        for (int i = 0; i < inner_size;) {
            const size_t vl = vsetvl_e32m4(inner_size - i);
            auto x = vfsub_vf_f32m4(vle32_v_f32m4(src + i, vl), mean, vl);
            x = vfmul_vf_f32m4(x, inv, vl);
            x = vfmacc_vv_f32m4(vle32_v_f32m4(bias + i, vl), x,
                                vle32_v_f32m4(scale + i, vl), vl);
            vse32_v_f32m4(dest + i, x, vl);
            i += vl;
        }
    }
    return ok();
}
#endif

result<void> nncase::kernels::stackvm::optimized::layer_norm(
    [[maybe_unused]] typecode_t typecode, const gsl::byte *input,
    gsl::byte *output, const gsl::byte *scale, const gsl::byte *bias,
    gsl::span<const size_t> in_shape, int32_t axis, float epsilon) {
#if __riscv_vector
    if (typecode != dt_float32)
        return reference::layer_norm(typecode, input, output, scale, bias,
                                     in_shape, axis, epsilon);
    return layernorm_impl(IN_CAST(float, input), OUT_CAST(float, output),
                          IN_CAST(float, scale), IN_CAST(float, bias), in_shape,
                          axis, epsilon);
#else
    return reference::layer_norm(typecode, input, output, scale, bias, in_shape,
                                 axis, epsilon);
#endif
}
