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
#include "opt_ops.h"
#include <algorithm>
#include <cstring>
#include <nncase/kernels/kernel_utils.h>
#include <nncase/runtime/runtime_op_utility.h>

using namespace nncase;
using namespace nncase::runtime;
using namespace nncase::kernels;
using namespace nncase::kernels::stackvm;

namespace {
// Contiguous broadcast as block copies: dimensions where input and output
// agree are merged, so the innermost step is either a memcpy of a contiguous
// input run or a fill of one repeated value. Same bytes as the reference
// element loop (a [256,1,1] -> [256,32,32] broadcast took 51 ms on the board
// with the reference).
void broadcast_dims(const gsl::byte *input, gsl::byte *output,
                    const size_t *in_dims, const size_t *out_dims, size_t rank,
                    size_t elem) noexcept {
    size_t out_inner = elem, in_inner = elem;
    for (size_t i = 1; i < rank; i++) {
        out_inner *= out_dims[i];
        in_inner *= in_dims[i];
    }
    if (rank == 1) {
        if (in_dims[0] == out_dims[0]) {
            std::memcpy(output, input, out_dims[0] * elem);
        } else {
            for (size_t i = 0; i < out_dims[0]; i++)
                std::memcpy(output + i * elem, input, elem);
        }
        return;
    }
    if (in_dims[0] == out_dims[0]) {
        for (size_t i = 0; i < out_dims[0]; i++)
            broadcast_dims(input + i * in_inner, output + i * out_inner,
                           in_dims + 1, out_dims + 1, rank - 1, elem);
    } else {
        broadcast_dims(input, output, in_dims + 1, out_dims + 1, rank - 1,
                       elem);
        for (size_t i = 1; i < out_dims[0]; i++)
            std::memcpy(output + i * out_inner, output, out_inner);
    }
}
} // namespace

result<void> kernels::stackvm::optimized::broadcast(
    typecode_t typecode, const gsl::byte *input, gsl::byte *output,
    gsl::span<const size_t> input_shape, gsl::span<const size_t> out_shape,
    NNCASE_UNUSED kernel_context &context) noexcept {
    const auto elem = typecode_bytes(typecode);
    const auto rank = out_shape.size();
    if (input_shape.size() > rank)
        return err(std::errc::invalid_argument);

    // Align ranks, then merge adjacent dimensions that are both broadcast or
    // both kept.
    std::vector<size_t> in_dims, out_dims;
    for (size_t i = 0; i < rank; i++) {
        const auto off = rank - input_shape.size();
        size_t in = i < off ? 1 : input_shape[i - off];
        size_t out = out_shape[i];
        if (in != out && in != 1)
            return err(std::errc::invalid_argument);
        if (out == 1)
            continue;
        bool same = in == out;
        if (!out_dims.empty() && (in_dims.back() == out_dims.back()) == same) {
            in_dims.back() *= in;
            out_dims.back() *= out;
        } else {
            in_dims.push_back(in);
            out_dims.push_back(out);
        }
    }
    if (out_dims.empty()) {
        std::memcpy(output, input, elem);
        return ok();
    }
    broadcast_dims(input, output, in_dims.data(), out_dims.data(),
                   out_dims.size(), elem);
    return ok();
}
