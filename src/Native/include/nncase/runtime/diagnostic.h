/* Copyright (c) Canaan Inc. Licensed under the Apache-2.0 license. */
#pragma once
#include <stddef.h>
#include <stdint.h>

#if defined(_MSC_VER) && defined(NNCASE_DLL)
#define NNCASE_DIAG_API __declspec(dllexport)
#elif defined(_MSC_VER) && defined(NNCASE_SHARED_LIBS)
#define NNCASE_DIAG_API __declspec(dllimport)
#elif !defined(_MSC_VER)
#define NNCASE_DIAG_API __attribute__((visibility("default")))
#else
#define NNCASE_DIAG_API
#endif

#ifdef __cplusplus
#define NNCASE_DIAG_NOEXCEPT noexcept
extern "C" {
#else
#define NNCASE_DIAG_NOEXCEPT
#endif

/* Additive API. Does not change result<T>, interpreter layout or KModel ABI. */
typedef struct nncase_runtime_diagnostic {
    uint32_t struct_size;
    uint32_t schema;
    uint64_t operation_id;
    uintptr_t owner;
    int32_t native_value;
    uint32_t flags;
    uint64_t requested_bytes;
    uint64_t module_id;
    uint64_t function_id;
    uint64_t instruction_offset;
    int64_t parameter_index;
    uint64_t request_id;
    int32_t platform_value;
    int32_t timeout_ms;
    char native_category[32];
    char code[32];
    char category[24];
    char stage[32];
    char operation[64];
    char message[256];
    char memory_region[16];
    char expected[96];
    char actual[96];
    char device[16];
} nncase_runtime_diagnostic;

enum nncase_diagnostic_flags {
    NNCASE_DIAGNOSTIC_TRUNCATED = 1,
    NNCASE_DIAGNOSTIC_HAS_ALLOCATION = 2,
    NNCASE_DIAGNOSTIC_HAS_LOCATION = 4,
    NNCASE_DIAGNOSTIC_HAS_CONSTRAINT = 8,
    NNCASE_DIAGNOSTIC_HAS_PLATFORM_ERROR = 16,
    NNCASE_DIAGNOSTIC_HAS_WAIT = 32,
    NNCASE_DIAGNOSTIC_HAS_REQUEST = 64,
    NNCASE_DIAGNOSTIC_HAS_DEVICE = 128
};

/* Returns required bytes (including terminator for text), zero if no record.
 * A short/null destination is a size query and is never partially written.
 * Getters are non-consuming. Retrieve before the next top-level operation.
 */
NNCASE_DIAG_API size_t nncase_runtime_get_last_diagnostic(
    nncase_runtime_diagnostic *out, size_t size) NNCASE_DIAG_NOEXCEPT;
NNCASE_DIAG_API size_t nncase_runtime_format_diagnostic(
    const nncase_runtime_diagnostic *record, char *out,
    size_t size) NNCASE_DIAG_NOEXCEPT;
NNCASE_DIAG_API void nncase_runtime_clear_diagnostic(void) NNCASE_DIAG_NOEXCEPT;

#ifdef __cplusplus
}
#include <system_error>
#include <new>
#include <stdexcept>
#include <utility>

namespace nncase::runtime {
// Only call on a failure being propagated, never on a speculative fallback.
NNCASE_DIAG_API void record_diagnostic(
    std::error_condition error, const char *code = nullptr,
    const char *message = nullptr, const char *memory_region = nullptr,
    uint64_t requested_bytes = 0) noexcept;
NNCASE_DIAG_API void record_execution_failure(
    std::error_condition error, uint64_t module_id, uint64_t function_id,
    uint64_t instruction_offset) noexcept;
NNCASE_DIAG_API void record_constraint_failure(
    std::error_condition error, const char *code, const char *message,
    int64_t index, const char *expected, const char *actual) noexcept;
NNCASE_DIAG_API void record_shape_failure(
    std::error_condition error, int64_t index,
    const size_t *expected, size_t expected_rank,
    const size_t *actual, size_t actual_rank) noexcept;
NNCASE_DIAG_API void record_datatype_failure(
    std::error_condition error, int64_t index, int expected, int actual) noexcept;
NNCASE_DIAG_API void record_allocation_failure(
    std::error_condition error, const char *region, uint64_t bytes,
    const int *platform_value = nullptr) noexcept;
NNCASE_DIAG_API void record_wait_failure(
    std::error_condition error, const char *device, int timeout_ms) noexcept;
NNCASE_DIAG_API void record_platform_failure(
    std::error_condition error, const char *code, const char *message,
    int platform_value, const char *device = nullptr) noexcept;
NNCASE_DIAG_API void set_diagnostic_request(uint64_t id) noexcept;
NNCASE_DIAG_API uint64_t diagnostic_cause_checkpoint() noexcept;
NNCASE_DIAG_API void discard_recovered_diagnostic(uint64_t checkpoint) noexcept;
[[noreturn]] NNCASE_DIAG_API void throw_runtime_error(
    std::error_condition error,
    const nncase_runtime_diagnostic *record = nullptr);
[[noreturn]] NNCASE_DIAG_API void fatal_result_error(
    const char *caller_message, std::error_condition error) noexcept;

// For immediate, scoped public API results only. Generic result<T> conversion
// must not attribute a saved result to an unrelated thread-local last error.
template <class Result>
decltype(auto) diagnostic_unwrap_or_throw(Result &&value) {
    if (value.is_err()) {
        nncase_runtime_diagnostic record{};
        auto error = value.unwrap_err();
        if (nncase_runtime_get_last_diagnostic(&record, sizeof(record)))
            throw_runtime_error(error, &record);
        throw_runtime_error(error);
    }
    return std::forward<Result>(value).unwrap();
}

// Scope data is scalar or borrowed static text; error records own bounded text.
// The caller must finish with fail() for a failed operation. Nested scopes
// retain the first propagated cause; a successful root discards recovered errors.
class NNCASE_DIAG_API diagnostic_scope {
  public:
    diagnostic_scope(const char *stage, const char *operation,
                     uintptr_t owner = 0) noexcept;
    ~diagnostic_scope() noexcept;
    diagnostic_scope(const diagnostic_scope &) = delete;
    diagnostic_scope &operator=(const diagnostic_scope &) = delete;
    void fail(std::error_condition error) noexcept;

  private:
    const char *previous_stage_;
    const char *previous_operation_;
    uintptr_t previous_owner_;
    uint64_t previous_request_;
    bool failed_ = false;
    bool active_ = true;
};

template <class Action>
auto diagnose(const char *stage, const char *operation, uintptr_t owner,
              Action &&action) noexcept -> decltype(action()) {
    diagnostic_scope scope(stage, operation, owner);
    using result_type = decltype(action());
    try {
        auto value = action();
        if (value.is_err()) scope.fail(value.unwrap_err());
        return value;
    } catch (const std::bad_alloc &) {
        auto error = std::make_error_condition(std::errc::not_enough_memory);
        scope.fail(error);
        return result_type(error);
    } catch (const std::length_error &) {
        auto error = std::make_error_condition(std::errc::value_too_large);
        scope.fail(error);
        return result_type(error);
    } catch (const std::system_error &exception) {
        auto error = exception.code().default_error_condition();
        scope.fail(error);
        return result_type(error);
    } catch (...) {
        auto error = std::make_error_condition(std::errc::state_not_recoverable);
        scope.fail(error);
        return result_type(error);
    }
}
} // namespace nncase::runtime
#endif
#undef NNCASE_DIAG_NOEXCEPT
#undef NNCASE_DIAG_API
