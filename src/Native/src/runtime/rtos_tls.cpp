/* Copyright (c) Canaan Inc. Licensed under the Apache-2.0 license. */
#include <cstdint>

// RT-Smart executables are statically linked. Some supported SDK libc builds
// resolve RISC-V GD TLS using a different DTV bias from the current compiler.
// Derive the bias from two addresses of the same anchor, rather than assuming
// a libc-private pthread layout or hard-coding a toolchain-specific offset.
extern "C" {
thread_local char nncase_rtos_tls_anchor
    __attribute__((tls_model("local-exec"), visibility("hidden")));
void *__real___tls_get_addr(void *index);

void *__wrap___tls_get_addr(void *index) {
    void *anchor_index;
    __asm__("la.tls.gd %0, nncase_rtos_tls_anchor" : "=r"(anchor_index));
    const auto resolved_anchor = reinterpret_cast<uintptr_t>(
        __real___tls_get_addr(anchor_index));
    const auto local_anchor =
        reinterpret_cast<uintptr_t>(&nncase_rtos_tls_anchor);
    const auto resolved =
        reinterpret_cast<uintptr_t>(__real___tls_get_addr(index));
    return reinterpret_cast<void *>(resolved + local_anchor - resolved_anchor);
}
}
