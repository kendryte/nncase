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
#include <algorithm>
#include <nncase/runtime/allocator.h>
#include <nncase/runtime/buffer.h>
#include <nncase/runtime/dbg.h>
#include <nncase/runtime/host_buffer.h>

using namespace nncase;
using namespace nncase::runtime;

buffer_node::buffer_node(size_t size_bytes, buffer_allocator &allocator)
    : size_bytes_(size_bytes), allocator_(allocator) {}

result<host_buffer_slice> buffer_slice::as_host() const noexcept {
    checked_try_var(host_buffer, buffer_.as<host_buffer_t>());
    return ok(host_buffer_slice(host_buffer, start_, length_));
}

namespace {
// Keep byte-offset validation off the common zero-offset copy path.
#if defined(__GNUC__)
__attribute__((noinline, cold))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
result<void> copy_offset_slices(const buffer_slice &source,
                                const buffer_slice &dest,
                                const datatype_t &datatype,
                                gsl::span<const size_t> shape,
                                gsl::span<const size_t> src_strides,
                                gsl::span<const size_t> dest_strides) noexcept {
    if (std::any_of(shape.begin(), shape.end(),
                    [](size_t dim) { return dim == 0; }))
        return ok();
    const auto element_bytes = datatype->size_bytes();
    if (element_bytes == 0 || source.start() % element_bytes != 0 ||
        dest.start() % element_bytes != 0)
        return err(std::errc::invalid_argument);
    return source.buffer()->copy_to(dest.buffer(), source.start() / element_bytes,
                                     dest.start() / element_bytes, datatype,
                                     shape, src_strides, dest_strides);
}
} // namespace

result<void>
buffer_slice::copy_to(const buffer_slice &dest, datatype_t datatype,
                      gsl::span<const size_t> shape,
                      gsl::span<const size_t> src_strides,
                      gsl::span<const size_t> dest_strides) const noexcept {
    // Slice starts are bytes; preserve buffer_node::copy_to's existing
    // element-offset interface, including for other buffer implementations.
    if (start() != 0 || dest.start() != 0)
        return copy_offset_slices(*this, dest, datatype, shape, src_strides,
                                   dest_strides);
    return buffer()->copy_to(dest.buffer(), 0, 0, datatype, shape,
                             src_strides, dest_strides);
}
