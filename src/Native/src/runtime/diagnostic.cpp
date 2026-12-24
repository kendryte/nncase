/* Copyright (c) Canaan Inc. Licensed under the Apache-2.0 license. */
#include <nncase/runtime/diagnostic.h>
#include <nncase/runtime/error.h>
#include <cstring>
#include <cstdio>

namespace {
using record_t = nncase_runtime_diagnostic;
struct diagnostic_state {
    record_t current{};
    record_t last{};
    uint64_t sequence = 0;
    uint64_t cause_sequence = 0;
    uint64_t request_id = 0;
    uintptr_t owner = 0;
    const char *stage = "unknown";
    const char *operation = "unknown";
    unsigned depth = 0;
    bool current_valid = false;
    bool last_valid = false;
};
static_assert(sizeof(diagnostic_state) + alignof(diagnostic_state) <= 2048,
              "Runtime diagnostics must stay within the per-thread budget");
// RT-Smart links this runtime statically. Its SDK's dynamic TLS resolver is
// incompatible with the RISC-V TLS GD offset emitted by the current toolchain.
// Use static TLS addressing there; retain the normal model for shared runtimes.
#if defined(NNCASE_RTOS_RUNTIME) && defined(__riscv)
thread_local diagnostic_state state __attribute__((tls_model("local-exec")));
#else
thread_local diagnostic_state state;
#endif

template <size_t N>
void copy_text(char (&out)[N], const char *text, record_t &record) noexcept {
    if (!text) text = "";
    size_t count = 0;
    while (count + 1 < N && text[count]) ++count;
    if (text[count]) {
        record.flags |= NNCASE_DIAGNOSTIC_TRUNCATED;
        // Do not split a UTF-8 code point in source labels.
        while (count && (static_cast<unsigned char>(text[count]) & 0xc0) == 0x80)
            --count;
    }
    std::memcpy(out, text, count);
    out[count] = 0;
}

const char *classify(std::error_condition error) noexcept {
    using nncase::runtime::nncase_errc;
    using nncase::runtime::nncase_category;
    if (&error.category() == &nncase_category()) {
        switch (static_cast<nncase_errc>(error.value())) {
        case nncase_errc::invalid_model_indentifier:
        case nncase_errc::invalid_model_checksum:
        case nncase_errc::invalid_model_version: return "INVALID_MODEL";
        case nncase_errc::datatype_mismatch: return "DATATYPE_MISMATCH";
        case nncase_errc::shape_mismatch: return "SHAPE_MISMATCH";
        case nncase_errc::runtime_not_found:
        case nncase_errc::runtime_register_not_found:
        case nncase_errc::stackvm_unknow_custom_call: return "UNSUPPORTED_FEATURE";
        default: return "INTERNAL_ERROR";
        }
    }
    if (error == std::errc::not_enough_memory) return "OUT_OF_MEMORY";
    if (error == std::errc::value_too_large) return "SIZE_OVERFLOW";
    if (error == std::errc::result_out_of_range) return "OUT_OF_BOUNDS";
    if (error == std::errc::invalid_argument) return "INVALID_ARGUMENT";
    if (error == std::errc::not_supported ||
        error == std::errc::function_not_supported) return "UNSUPPORTED_FEATURE";
    if (error == std::errc::timed_out) return "TIMEOUT";
    if (error == std::errc::device_or_resource_busy) return "BUSY";
    if (error == std::errc::operation_canceled) return "CANCELLED";
    if (error == std::errc::io_error || error == std::errc::no_such_file_or_directory ||
        error == std::errc::permission_denied) return "IO_ERROR";
    return "INTERNAL_ERROR";
}

bool is(const char *left, const char *right) noexcept {
    return std::strcmp(left, right) == 0;
}
const char *category(const char *code) noexcept {
    if (is(code, "OUT_OF_MEMORY") || is(code, "SIZE_OVERFLOW") ||
        is(code, "ALLOCATION_FAILED") || is(code, "TARGET_RESOURCE_LIMIT")) return "resource";
    if (is(code, "INVALID_MODEL") || is(code, "INVALID_ARGUMENT") ||
        is(code, "OUT_OF_BOUNDS") || is(code, "SHAPE_MISMATCH") ||
        is(code, "DATATYPE_MISMATCH")) return "invalid_input";
    if (is(code, "UNSUPPORTED_FEATURE")) return "unsupported";
    if (is(code, "TIMEOUT")) return "timeout";
    if (is(code, "BUSY")) return "busy";
    if (is(code, "CANCELLED")) return "cancelled";
    if (is(code, "IO_ERROR")) return "io";
    if (is(code, "DEVICE_ERROR")) return "device";
    return "internal";
}
const char *message(const char *code) noexcept {
    if (is(code, "OUT_OF_MEMORY")) return "A runtime memory allocation failed.";
    if (is(code, "SIZE_OVERFLOW")) return "A size calculation exceeded its supported range.";
    if (is(code, "OUT_OF_BOUNDS")) return "An index or range is outside the supported bounds.";
    if (is(code, "INVALID_ARGUMENT")) return "A runtime argument does not satisfy the operation's constraints.";
    if (is(code, "INVALID_MODEL")) return "The model identifier, checksum or version is invalid.";
    if (is(code, "SHAPE_MISMATCH")) return "A tensor shape does not match the required shape.";
    if (is(code, "DATATYPE_MISMATCH")) return "A tensor data type does not match the required data type.";
    if (is(code, "UNSUPPORTED_FEATURE")) return "A required runtime feature, module or custom call is unavailable.";
    if (is(code, "TIMEOUT")) return "The runtime operation exceeded its timeout.";
    if (is(code, "BUSY")) return "The runtime or device has no available execution capacity.";
    if (is(code, "CANCELLED")) return "The runtime operation was cancelled.";
    if (is(code, "IO_ERROR")) return "A runtime input/output operation failed.";
    return "A runtime operation failed; preserve its native error code for investigation.";
}

// Two-pass bounded writer. No streams, strings, locale-dependent messages or heap.
struct writer {
    char *out;
    size_t count = 0;
    size_t capacity = SIZE_MAX;
    void put(char c) noexcept { if (out && count < capacity) out[count] = c; ++count; }
    void text(const char *text, size_t limit = 1024) noexcept {
        for (size_t i = 0; i < limit && text[i]; ++i) put(text[i]);
    }
    void number(uint64_t value) noexcept {
        char digits[20]; size_t length = 0;
        do { digits[length++] = static_cast<char>('0' + value % 10); value /= 10; } while (value);
        while (length) put(digits[--length]);
    }
    void quoted(const char *text, size_t limit) noexcept {
        static constexpr char hex[] = "0123456789abcdef";
        put('"');
        for (size_t i = 0; i < limit && text[i]; ++i) {
            auto c = static_cast<unsigned char>(text[i]);
            if (c == '"' || c == '\\') { put('\\'); put(static_cast<char>(c)); }
            else if (c < 32) { this->text("\\u00"); put(hex[c >> 4]); put(hex[c & 15]); }
            else put(static_cast<char>(c));
        }
        put('"');
    }
};
void render(writer &w, const record_t &r) noexcept {
    w.text("nncase "); w.text(r.code, sizeof(r.code)); w.text(": "); w.text(r.message, sizeof(r.message));
    w.text("\nNNCASE_RUNTIME_DIAGNOSTIC {\"schema\":1,\"component\":\"runtime\",\"code\":"); w.quoted(r.code, sizeof(r.code));
    w.text(",\"category\":"); w.quoted(r.category, sizeof(r.category));
    w.text(",\"message\":"); w.quoted(r.message, sizeof(r.message));
    w.text(",\"stage\":"); w.quoted(r.stage, sizeof(r.stage));
    w.text(",\"operation\":"); w.quoted(r.operation, sizeof(r.operation));
    w.text(",\"operation_id\":"); w.number(r.operation_id);
    w.text(",\"native_error\":{\"category\":"); w.quoted(r.native_category, sizeof(r.native_category));
    w.text(",\"value\":");
    if (r.native_value < 0) { w.put('-'); w.number(static_cast<uint64_t>(-static_cast<int64_t>(r.native_value))); }
    else w.number(static_cast<uint64_t>(r.native_value));
    w.put('}');
    if (r.flags & NNCASE_DIAGNOSTIC_HAS_REQUEST) {
        w.text(",\"request_id\":"); w.number(r.request_id);
    }
    if (r.flags & NNCASE_DIAGNOSTIC_HAS_PLATFORM_ERROR) {
        w.text(",\"platform_value\":");
        if (r.platform_value < 0) { w.put('-'); w.number(-static_cast<int64_t>(r.platform_value)); }
        else w.number(r.platform_value);
    }
    if (r.flags & NNCASE_DIAGNOSTIC_HAS_DEVICE) {
        w.text(",\"device\":"); w.quoted(r.device, sizeof(r.device));
    }
    if (r.flags & NNCASE_DIAGNOSTIC_HAS_WAIT) {
        w.text(",\"timeout_ms\":");
        if (r.timeout_ms < 0) { w.put('-'); w.number(-static_cast<int64_t>(r.timeout_ms)); }
        else w.number(r.timeout_ms);
    }
    if (r.flags & NNCASE_DIAGNOSTIC_HAS_ALLOCATION) {
        w.text(",\"memory_region\":"); w.quoted(r.memory_region, sizeof(r.memory_region));
        w.text(",\"requested_bytes\":"); w.number(r.requested_bytes);
    }
    if (r.flags & NNCASE_DIAGNOSTIC_HAS_LOCATION) {
        w.text(",\"module_id\":"); w.number(r.module_id);
        w.text(",\"function_id\":"); w.number(r.function_id);
        w.text(",\"instruction_offset\":"); w.number(r.instruction_offset);
    }
    if (r.flags & NNCASE_DIAGNOSTIC_HAS_CONSTRAINT) {
        if (r.parameter_index >= 0) {
            w.text(",\"parameter_index\":"); w.number(static_cast<uint64_t>(r.parameter_index));
        }
        w.text(",\"expected\":"); w.quoted(r.expected, sizeof(r.expected));
        w.text(",\"actual\":"); w.quoted(r.actual, sizeof(r.actual));
    }
    w.text(",\"diagnostic_truncated\":"); w.text(r.flags & NNCASE_DIAGNOSTIC_TRUNCATED ? "true" : "false");
    w.put('}');
}

void shape_text(char (&out)[96], const size_t *shape, size_t rank,
                bool &truncated) noexcept {
    writer w{out}; w.capacity = sizeof(out) - 1;
    w.put('[');
    for (size_t i = 0; i < rank && i < 8; ++i) {
        if (i) w.put(',');
        w.number(shape[i]);
    }
    if (rank > 8) { w.text(",..."); truncated = true; }
    w.put(']');
    if (w.count > w.capacity) truncated = true;
    out[w.count < w.capacity ? w.count : w.capacity] = 0;
}
const char *datatype_name(int value) noexcept {
    switch (value) {
#define DEFINE_TYPECODE(id, name, code) case code: return #id;
#include <nncase/runtime/typecodes.def>
#undef DEFINE_TYPECODE
    default: return "unknown datatype";
    }
}
} // namespace

extern "C" size_t nncase_runtime_get_last_diagnostic(record_t *out, size_t size) noexcept {
    if (!state.last_valid) return 0;
    if (out && size >= sizeof(record_t)) *out = state.last;
    return sizeof(record_t);
}
extern "C" size_t nncase_runtime_format_diagnostic(const record_t *record, char *out, size_t size) noexcept {
    if (!record || record->struct_size != sizeof(record_t) || record->schema != 1) return 0;
    writer query{nullptr}; render(query, *record);
    const auto required = query.count + 1;
    if (out && size >= required) { writer output{out}; render(output, *record); output.put(0); }
    return required;
}
extern "C" void nncase_runtime_clear_diagnostic() noexcept {
    state.last_valid = false;
}

namespace nncase::runtime {
void record_diagnostic(std::error_condition error, const char *code,
                       const char *detail, const char *memory_region,
                       uint64_t requested_bytes) noexcept {
    if (state.depth && state.current_valid) return;
    auto &record = state.depth ? state.current : state.last;
    record = {};
    record.struct_size = sizeof(record);
    record.schema = 1;
    record.operation_id = state.sequence;
    record.owner = state.owner;
    record.native_value = error.value();
    if (!++state.cause_sequence) ++state.cause_sequence;
    if (state.request_id) { record.request_id = state.request_id; record.flags |= NNCASE_DIAGNOSTIC_HAS_REQUEST; }
    if (!code) code = classify(error);
    copy_text(record.code, code, record);
    copy_text(record.category, category(code), record);
    const char *description = detail;
    if (!description) description = &error.category() == &nncase_category()
        ? nncase_error_message(static_cast<nncase_errc>(error.value())) : message(code);
    copy_text(record.message, description, record);
    copy_text(record.stage, state.stage, record);
    copy_text(record.operation, state.operation, record);
    copy_text(record.native_category, error.category().name(), record);
    if (memory_region) {
        record.flags |= NNCASE_DIAGNOSTIC_HAS_ALLOCATION;
        record.requested_bytes = requested_bytes;
        copy_text(record.memory_region, memory_region, record);
    }
    if (state.depth) state.current_valid = true;
    else state.last_valid = true;
}

void record_execution_failure(std::error_condition error, uint64_t module_id,
                              uint64_t function_id, uint64_t instruction_offset) noexcept {
    record_diagnostic(error);
    auto &record = state.depth ? state.current : state.last;
    // A nested function's location is more specific than an outer call site.
    if (!(record.flags & NNCASE_DIAGNOSTIC_HAS_LOCATION)) {
        record.module_id = module_id;
        record.function_id = function_id;
        record.instruction_offset = instruction_offset;
        record.flags |= NNCASE_DIAGNOSTIC_HAS_LOCATION;
    }
}

void record_constraint_failure(std::error_condition error, const char *code,
                               const char *detail, int64_t index,
                               const char *expected, const char *actual) noexcept {
    if (state.depth && state.current_valid) return;
    record_diagnostic(error, code, detail);
    auto &record = state.depth ? state.current : state.last;
    record.parameter_index = index;
    copy_text(record.expected, expected, record);
    copy_text(record.actual, actual, record);
    record.flags |= NNCASE_DIAGNOSTIC_HAS_CONSTRAINT;
}

void record_shape_failure(std::error_condition error, int64_t index,
                           const size_t *expected, size_t expected_rank,
                           const size_t *actual, size_t actual_rank) noexcept {
    if (state.depth && state.current_valid) return;
    char expected_text[96], actual_text[96]; bool truncated = false;
    shape_text(expected_text, expected, expected_rank, truncated);
    shape_text(actual_text, actual, actual_rank, truncated);
    record_constraint_failure(error, "SHAPE_MISMATCH",
                              "A tensor shape does not match the required shape.",
                              index, expected_text, actual_text);
    if (truncated) (state.depth ? state.current : state.last).flags |= NNCASE_DIAGNOSTIC_TRUNCATED;
}

void record_datatype_failure(std::error_condition error, int64_t index,
                              int expected, int actual) noexcept {
    record_constraint_failure(error, "DATATYPE_MISMATCH",
                              "A tensor data type does not match the required data type.",
                              index, datatype_name(expected), datatype_name(actual));
}

void record_allocation_failure(std::error_condition error, const char *region,
                               uint64_t bytes, const int *platform_value) noexcept {
    if (state.depth && state.current_valid) return;
    diagnostic_scope allocation_scope("allocate", "buffer.allocate");
    record_diagnostic(error, platform_value ? "ALLOCATION_FAILED" : nullptr,
        platform_value ? "A memory allocation failed; inspect the platform return value for its cause." : nullptr,
        region, bytes);
    if (platform_value) {
        auto &record = state.depth ? state.current : state.last;
        record.platform_value = *platform_value;
        record.flags |= NNCASE_DIAGNOSTIC_HAS_PLATFORM_ERROR;
    }
    allocation_scope.fail(error);
}

void record_wait_failure(std::error_condition error, const char *device,
                         int timeout_ms) noexcept {
    if (state.depth && state.current_valid) return;
    auto code = error == std::errc::timed_out ? "TIMEOUT" : "DEVICE_ERROR";
    record_diagnostic(error, code, error == std::errc::timed_out
        ? "Timed out waiting for device completion." : "A device completion wait failed.");
    auto &record = state.depth ? state.current : state.last;
    copy_text(record.device, device, record);
    record.timeout_ms = timeout_ms;
    record.flags |= NNCASE_DIAGNOSTIC_HAS_WAIT | NNCASE_DIAGNOSTIC_HAS_DEVICE;
}
void record_platform_failure(std::error_condition error, const char *code,
                             const char *detail, int platform_value,
                             const char *device) noexcept {
    if (state.depth && state.current_valid) return;
    record_diagnostic(error, code, detail);
    auto &record = state.depth ? state.current : state.last;
    record.platform_value = platform_value;
    record.flags |= NNCASE_DIAGNOSTIC_HAS_PLATFORM_ERROR;
    if (device) {
        copy_text(record.device, device, record);
        record.flags |= NNCASE_DIAGNOSTIC_HAS_DEVICE;
    }
}
void set_diagnostic_request(uint64_t id) noexcept { state.request_id = id; }
uint64_t diagnostic_cause_checkpoint() noexcept { return state.cause_sequence; }
void discard_recovered_diagnostic(uint64_t checkpoint) noexcept {
    if (state.cause_sequence != checkpoint) {
        if (state.depth) state.current_valid = false;
        else state.last_valid = false;
    }
}

namespace {
record_t owned_error_record(std::error_condition error) noexcept {
    record_t record{};
    record.struct_size = sizeof(record);
    record.schema = 1;
    record.native_value = error.value();
    const char *code = classify(error);
    copy_text(record.code, code, record);
    copy_text(record.category, category(code), record);
    copy_text(record.message, &error.category() == &nncase_category()
        ? nncase_error_message(static_cast<nncase_errc>(error.value())) : message(code), record);
    copy_text(record.native_category, error.category().name(), record);
    copy_text(record.stage, "unknown", record);
    copy_text(record.operation, "result", record);
    return record;
}
void format_error_record(record_t &record, char *text, size_t capacity) noexcept {
    if (nncase_runtime_format_diagnostic(&record, text, capacity) > capacity) {
        // Retain the cause with an explicit minimal report, not partial JSON.
        record.flags = NNCASE_DIAGNOSTIC_TRUNCATED;
        copy_text(record.message, message(record.code), record);
        record.stage[0] = record.operation[0] = 0;
        (void)nncase_runtime_format_diagnostic(&record, text, capacity);
    }
}
}

void throw_runtime_error(std::error_condition error, const record_t *source) {
    auto record = owned_error_record(error);
    if (source && source->struct_size == sizeof(record) && source->schema == 1
        && source->native_value == error.value()
        && std::strncmp(source->native_category, error.category().name(), sizeof(source->native_category)) == 0)
        record = *source;
    char text[1536]{};
    format_error_record(record, text, sizeof(text));
    throw std::runtime_error(text);
}

void fatal_result_error(const char *caller_message, std::error_condition error) noexcept {
    auto record = owned_error_record(error);
    char text[1536]{};
    format_error_record(record, text, sizeof(text));
    std::fprintf(stderr, "terminate: %.256s\n%s\n", caller_message ? caller_message : "runtime failure", text);
    std::terminate();
}

diagnostic_scope::diagnostic_scope(const char *stage, const char *operation,
                                   uintptr_t owner) noexcept
    : previous_request_(state.request_id) {
    // Delegating overloads often enter the exact same diagnostic boundary.
    // Reuse its context without writing/restoring it again. Request IDs still
    // have scope lifetime even when the stage/operation are identical.
    if (state.depth && state.stage == stage && state.operation == operation &&
        (!owner || owner == state.owner)) {
        active_ = false;
        return;
    }
    previous_stage_ = state.stage;
    previous_operation_ = state.operation;
    previous_owner_ = state.owner;
    if (!state.depth++) {
        state.current_valid = state.last_valid = false;
        state.request_id = 0;
        if (!++state.sequence) ++state.sequence;
    }
    state.stage = stage ? stage : "unknown";
    state.operation = operation ? operation : "unknown";
    state.owner = owner ? owner : previous_owner_;
}
diagnostic_scope::~diagnostic_scope() noexcept {
    if (!active_) {
        state.request_id = previous_request_;
        return;
    }
    if (!--state.depth) {
        if (failed_ && state.current_valid) { state.last = state.current; state.last_valid = true; }
        else state.last_valid = false;
        state.current_valid = false;
    }
    state.stage = previous_stage_;
    state.operation = previous_operation_;
    state.owner = previous_owner_;
    state.request_id = previous_request_;
}
void diagnostic_scope::fail(std::error_condition error) noexcept {
    failed_ = true;
    record_diagnostic(error);
}
} // namespace nncase::runtime
