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
#include <cassert>
#include <iostream>
#include <nncase/runtime/char_array_buffer.h>
#include <nncase/runtime/dbg.h>
#include <nncase/runtime/error.h>
#include <nncase/runtime/interpreter.h>
#include <nncase/runtime/diagnostic.h>
#include <cstdio>
#include <nncase/runtime/runtime_loader.h>
#include <nncase/runtime/runtime_op_utility.h>
#include <nncase/runtime/span_reader.h>
#include <nncase/runtime/stream_reader.h>

using namespace nncase;
using namespace nncase::runtime;

namespace {
// Rich diagnostics replace CHECK_WITH_ERR output at these rejection sites,
// while the existing expected-negative-test accounting remains unchanged.
void count_expected_check_failure() noexcept {
    if (dbg::is_expected_error_scope())
        dbg::record_suppressed_expected_error();
}
} // namespace

#ifndef NNCASE_RUNTIME_EXECUTOR_DIAGNOSTICS
#define NNCASE_RUNTIME_EXECUTOR_DIAGNOSTICS 0
#endif

interpreter::interpreter() noexcept : entry_function_(nullptr) {
    options().set("profiling", (uint8_t)0);
}

result<uint64_t> interpreter::request_executor::acquire() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    ++submitted_total_;
    // stopping is a normal owner lifecycle transition, not an assertion
    // failure. Keep this expected path quiet while preserving the error.
    if (lifecycle_ != lifecycle_state::accepting) {
        ++cancelled_total_;
        return err(std::errc::operation_canceled);
    }
    if (in_flight_ >= capacity) {
        ++busy_total_;
#if NNCASE_RUNTIME_EXECUTOR_DIAGNOSTICS
        ++busy_;
#endif
        return err(std::errc::device_or_resource_busy);
    }
    const auto ticket = next_ticket_++;
    ++in_flight_;
    ++accepted_total_;
    max_in_flight_ = std::max(max_in_flight_, in_flight_);
#if NNCASE_RUNTIME_EXECUTOR_DIAGNOSTICS
    ++accepted_;
#endif
    return ok(ticket);
}

result<void> interpreter::request_executor::wait(
    uint64_t ticket, std::chrono::steady_clock::time_point deadline) noexcept {
#if NNCASE_RUNTIME_EXECUTOR_DIAGNOSTICS
    const auto wait_begin = std::chrono::steady_clock::now();
#endif
    std::unique_lock<std::mutex> lock(mutex_);
    if (!condition_.wait_until(lock, deadline, [&] {
            return ticket <= serving_ticket_ ||
                   lifecycle_ == lifecycle_state::stopping;
        }))
    {
        cancelled_tickets_.insert(ticket);
        while (cancelled_tickets_.erase(serving_ticket_))
            ++serving_ticket_;
        --in_flight_;
        ++timed_out_total_;
#if NNCASE_RUNTIME_EXECUTOR_DIAGNOSTICS
        ++timed_out_;
        queue_wait_us_ += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - wait_begin).count());
#endif
        lock.unlock();
        condition_.notify_all();
        return err(std::errc::timed_out);
    }
    if (ticket < serving_ticket_ ||
        (lifecycle_ == lifecycle_state::stopping &&
         ticket != serving_ticket_)) {
        --in_flight_;
        ++cancelled_total_;
#if NNCASE_RUNTIME_EXECUTOR_DIAGNOSTICS
        ++cancelled_;
        queue_wait_us_ += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - wait_begin).count());
#endif
        lock.unlock();
        condition_.notify_all();
        return err(std::errc::operation_canceled);
    }
#if NNCASE_RUNTIME_EXECUTOR_DIAGNOSTICS
    queue_wait_us_ += static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - wait_begin).count());
#endif
    return ok();
}

result<void> interpreter::request_context::begin_kpu() noexcept {
    if (cancel_requested) {
        state = request_state::cancelled;
        return err(std::errc::operation_canceled);
    }
    if (std::chrono::steady_clock::now() >= deadline) {
        state = request_state::timed_out;
        return err(std::errc::timed_out);
    }
    state = request_state::kpu_queued;
    return ok();
}

void interpreter::request_context::cancel() noexcept {
    cancel_requested = true;
    state = request_state::cancelled;
}

result<void> interpreter::pipeline_coordinator::check_request() noexcept {
    if (request_.cancel_requested) {
        request_.state = request_state::cancelled;
        return err(std::errc::operation_canceled);
    }
    if (std::chrono::steady_clock::now() >= request_.deadline) {
        request_.state = request_state::timed_out;
        return err(std::errc::timed_out);
    }
    return ok();
}

result<void> interpreter::pipeline_coordinator::begin_preprocessing(
    bool external) noexcept {
    try_(check_request());
    request_.state = external ? request_state::preprocessing_skipped
                              : request_state::preprocessing;
    return ok();
}

result<void> interpreter::pipeline_coordinator::complete_preprocessing(
    result<void> stage_result) noexcept {
    if (stage_result.is_err()) {
        request_.state = request_state::failed;
        return err(stage_result.unwrap_err());
    }
    return check_request();
}

result<void> interpreter::pipeline_coordinator::begin_kpu() noexcept {
    try_(check_request());
    return request_.begin_kpu();
}

void interpreter::pipeline_coordinator::complete() noexcept {
    request_.state = request_state::completed;
}

void interpreter::pipeline_coordinator::fail() noexcept {
    request_.state = request_state::failed;
}

void interpreter::pipeline_coordinator::cancel() noexcept { request_.cancel(); }

void interpreter::request_executor::release(terminal_state terminal,
                                            uint64_t active_us) noexcept {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ++serving_ticket_;
        while (cancelled_tickets_.erase(serving_ticket_))
            ++serving_ticket_;
        --in_flight_;
        switch (terminal) {
        case terminal_state::completed:
            ++completed_total_;
            break;
        case terminal_state::cancelled:
            ++cancelled_total_;
            break;
        case terminal_state::timed_out:
            ++timed_out_total_;
            break;
        case terminal_state::failed:
            ++failed_total_;
            break;
        }
#if NNCASE_RUNTIME_EXECUTOR_DIAGNOSTICS
        active_us_ += active_us;
#else
        (void)active_us;
#endif
    }
    condition_.notify_all();
}

void interpreter::request_executor::stop_and_drain() noexcept {
    std::unique_lock<std::mutex> lock(mutex_);
    lifecycle_ = lifecycle_state::stopping;
    for (auto ticket = serving_ticket_ + (in_flight_ ? 1 : 0);
         ticket < next_ticket_; ++ticket)
        cancelled_tickets_.insert(ticket);
    condition_.notify_all();
    condition_.wait(lock, [&] { return in_flight_ == 0; });
}

result<void> interpreter::request_executor::stop_and_drain_until(
    std::chrono::steady_clock::time_point deadline) noexcept {
    std::unique_lock<std::mutex> lock(mutex_);
    lifecycle_ = lifecycle_state::stopping;
    for (auto ticket = serving_ticket_ + (in_flight_ ? 1 : 0);
         ticket < next_ticket_; ++ticket)
        cancelled_tickets_.insert(ticket);
    condition_.notify_all();
    if (!condition_.wait_until(lock, deadline, [&] { return in_flight_ == 0; }))
        return err(std::errc::timed_out);
    return ok();
}

interpreter::request_executor::diagnostics_snapshot
interpreter::request_executor::diagnostics() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return {accepted_, busy_, timed_out_, cancelled_, queue_wait_us_, active_us_};
}

interpreter::runtime_statistics_snapshot
interpreter::request_executor::runtime_statistics() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return {submitted_total_, accepted_total_, completed_total_, busy_total_,
            timed_out_total_, cancelled_total_, failed_total_, in_flight_,
            max_in_flight_};
}

void interpreter::request_executor::resume() noexcept {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        cancelled_tickets_.clear();
        serving_ticket_ = next_ticket_;
        lifecycle_ = lifecycle_state::accepting;
    }
    condition_.notify_all();
}

// Private link-only fixture used by the RT-Smart regression executable. It is
// intentionally absent from the public API and keeps the production deadline
// unchanged.
int nncase::runtime::_nncase_interpreter_executor_deadline_self_test() noexcept {
    interpreter::request_executor executor;

    auto first = executor.acquire();
    if (first.is_err())
        return 1;
    auto timed_out = executor.acquire();
    if (timed_out.is_err())
        return 2;
    auto after_timeout = executor.acquire();
    if (after_timeout.is_err())
        return 3;

    auto timeout_result = executor.wait(
        timed_out.unwrap(), std::chrono::steady_clock::now() +
                                std::chrono::milliseconds(1));
    if (timeout_result.is_ok() ||
        timeout_result.unwrap_err() != std::errc::timed_out)
        return 4;

    if (executor.wait(first.unwrap(), std::chrono::steady_clock::now() +
                                          std::chrono::milliseconds(10)).is_err())
        return 5;
    executor.release();

    if (executor.wait(after_timeout.unwrap(),
                      std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(10)).is_err())
        return 6;
    executor.release();

    auto recovered = executor.acquire();
    if (recovered.is_err())
        return 7;
    if (executor.wait(recovered.unwrap(),
                      std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(10)).is_err())
        return 8;
    executor.release();
    return 0;
}

int nncase::runtime::_nncase_pipeline_request_self_test() noexcept {
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(20);
    interpreter::request_context ai2d_then_kpu{
        1, deadline, interpreter::request_state::preprocessing};
    interpreter::pipeline_coordinator ai2d_pipeline(ai2d_then_kpu);
    if (ai2d_pipeline.begin_preprocessing(false).is_err() ||
        ai2d_pipeline.complete_preprocessing(ok()).is_err() ||
        ai2d_pipeline.begin_kpu().is_err() ||
        ai2d_then_kpu.state != interpreter::request_state::kpu_queued)
        return 1;
    ai2d_pipeline.complete();

    interpreter::request_context external_preprocessing{
        2, deadline, interpreter::request_state::preprocessing_skipped};
    interpreter::pipeline_coordinator external_pipeline(external_preprocessing);
    if (external_pipeline.begin_preprocessing(true).is_err() ||
        external_pipeline.begin_kpu().is_err())
        return 2;

    interpreter::request_context cancelled{
        3, deadline, interpreter::request_state::preprocessing};
    interpreter::pipeline_coordinator cancelled_pipeline(cancelled);
    cancelled_pipeline.cancel();
    auto cancelled_result = cancelled_pipeline.begin_kpu();
    if (cancelled_result.is_ok() ||
        cancelled_result.unwrap_err() != std::errc::operation_canceled)
        return 3;

    interpreter::request_context expired{
        4, std::chrono::steady_clock::now() - std::chrono::milliseconds(1),
        interpreter::request_state::preprocessing_skipped};
    interpreter::pipeline_coordinator expired_pipeline(expired);
    auto expired_result = expired_pipeline.begin_kpu();
    if (expired_result.is_ok() ||
        expired_result.unwrap_err() != std::errc::timed_out)
        return 4;

    interpreter::request_context failed{
        5, deadline, interpreter::request_state::preprocessing};
    interpreter::pipeline_coordinator failed_pipeline(failed);
    if (failed_pipeline.begin_preprocessing(false).is_err())
        return 5;
    auto failed_result = failed_pipeline.complete_preprocessing(
        err(std::errc::io_error));
    if (failed_result.is_ok() ||
        failed.state != interpreter::request_state::failed)
        return 6;

    interpreter::request_context between_stages{
        6, deadline, interpreter::request_state::preprocessing};
    interpreter::pipeline_coordinator between_pipeline(between_stages);
    if (between_pipeline.begin_preprocessing(false).is_err() ||
        between_pipeline.complete_preprocessing(ok()).is_err())
        return 7;
    between_pipeline.cancel();
    if (between_pipeline.begin_kpu().is_ok())
        return 8;
    return 0;
}

int nncase::runtime::_nncase_interpreter_shutdown_self_test() noexcept {
    interpreter::request_executor executor;
    auto active = executor.acquire();
    auto queued = executor.acquire();
    if (active.is_err() || queued.is_err())
        return 1;
    if (executor.wait(active.unwrap(), std::chrono::steady_clock::now() +
                                           std::chrono::milliseconds(10)).is_err())
        return 2;
    auto drain = executor.stop_and_drain_until(
        std::chrono::steady_clock::now() + std::chrono::milliseconds(1));
    if (drain.is_ok() || drain.unwrap_err() != std::errc::timed_out)
        return 3;
    if (executor.acquire().is_ok())
        return 4;
    auto queued_result = executor.wait(
        queued.unwrap(), std::chrono::steady_clock::now() +
                             std::chrono::milliseconds(10));
    if (queued_result.is_ok() ||
        queued_result.unwrap_err() != std::errc::operation_canceled)
        return 5;
    executor.release();
    if (executor.stop_and_drain_until(std::chrono::steady_clock::now() +
                                     std::chrono::milliseconds(10)).is_err())
        return 6;
    executor.resume();
    auto restarted = executor.acquire();
    if (restarted.is_err())
        return 7;
    if (executor.wait(restarted.unwrap(), std::chrono::steady_clock::now() +
                                              std::chrono::milliseconds(10)).is_err())
        return 8;
    executor.release();
    return 0;
}

int nncase::runtime::_nncase_interpreter_diagnostics_self_test() noexcept {
    interpreter::request_executor executor;
    const auto before = executor.diagnostics();
    auto active = executor.acquire();
    if (active.is_err())
        return 1;
    if (executor.wait(active.unwrap(), std::chrono::steady_clock::now() +
                                             std::chrono::milliseconds(10)).is_err())
        return 2;
    auto timed = executor.acquire();
    if (timed.is_err()) return 3;
    if (executor.wait(timed.unwrap(), std::chrono::steady_clock::now() +
                                      std::chrono::milliseconds(1)).is_ok())
        return 4;
    auto queued1 = executor.acquire();
    auto queued2 = executor.acquire();
    auto queued3 = executor.acquire();
    if (queued1.is_err() || queued2.is_err() || queued3.is_err()) return 5;
    auto busy = executor.acquire();
    if (busy.is_ok() || busy.unwrap_err() != std::errc::device_or_resource_busy)
        return 6;
    auto drain = executor.stop_and_drain_until(
        std::chrono::steady_clock::now() + std::chrono::milliseconds(1));
    if (drain.is_ok() || drain.unwrap_err() != std::errc::timed_out)
        return 7;
    if (executor.wait(queued1.unwrap(), std::chrono::steady_clock::now() +
                                        std::chrono::milliseconds(10)).is_ok())
        return 8;
    if (executor.wait(queued2.unwrap(), std::chrono::steady_clock::now() +
                                        std::chrono::milliseconds(10)).is_ok())
        return 9;
    if (executor.wait(queued3.unwrap(), std::chrono::steady_clock::now() +
                                        std::chrono::milliseconds(10)).is_ok())
        return 10;
    executor.release(interpreter::request_executor::terminal_state::completed,
                     10);
    const auto after = executor.diagnostics();
#if NNCASE_RUNTIME_EXECUTOR_DIAGNOSTICS
    if (after.accepted != before.accepted + 5 ||
        after.busy != before.busy + 1 ||
        after.timed_out != before.timed_out + 1 ||
        after.cancelled != before.cancelled + 3 ||
        after.active_us < before.active_us + 10)
        return 11;
#else
    (void)before;
    if (after.accepted || after.busy || after.timed_out || after.cancelled ||
        after.queue_wait_us || after.active_us)
        return 12;
#endif
    return 0;
}

int nncase::runtime::_nncase_interpreter_diagnostics_enabled() noexcept {
    return NNCASE_RUNTIME_EXECUTOR_DIAGNOSTICS ? 1 : 0;
}

int nncase::runtime::_nncase_interpreter_observability_self_test() noexcept {
    interpreter::request_executor executor;
    auto active = executor.acquire();
    auto timed = executor.acquire();
    auto queued1 = executor.acquire();
    auto queued2 = executor.acquire();
    if (active.is_err() || timed.is_err() || queued1.is_err() ||
        queued2.is_err())
        return 1;
    auto busy = executor.acquire();
    if (busy.is_ok() || busy.unwrap_err() !=
                            std::errc::device_or_resource_busy)
        return 2;
    if (executor.wait(active.unwrap(), std::chrono::steady_clock::now() +
                                           std::chrono::milliseconds(10))
            .is_err())
        return 3;
    auto timeout = executor.wait(
        timed.unwrap(),
        std::chrono::steady_clock::now() + std::chrono::milliseconds(1));
    if (timeout.is_ok() || timeout.unwrap_err() != std::errc::timed_out)
        return 4;
    executor.release(
        interpreter::request_executor::terminal_state::completed);
    if (executor.wait(queued1.unwrap(), std::chrono::steady_clock::now() +
                                            std::chrono::milliseconds(10))
            .is_err())
        return 5;
    auto drain = executor.stop_and_drain_until(
        std::chrono::steady_clock::now() + std::chrono::milliseconds(1));
    if (drain.is_ok() || drain.unwrap_err() != std::errc::timed_out)
        return 6;
    executor.release(interpreter::request_executor::terminal_state::failed);
    auto cancelled = executor.wait(
        queued2.unwrap(),
        std::chrono::steady_clock::now() + std::chrono::milliseconds(10));
    if (cancelled.is_ok() ||
        cancelled.unwrap_err() != std::errc::operation_canceled)
        return 7;
    const auto stats = executor.runtime_statistics();
    if (stats.submitted != 5 || stats.accepted != 4 ||
        stats.completed != 1 || stats.failed != 1 || stats.busy != 1 ||
        stats.timed_out != 1 || stats.cancelled != 1 || stats.in_flight != 0 ||
        stats.max_in_flight != interpreter::request_executor::capacity)
        return 8;
    return 0;
}

void nncase::runtime::_nncase_expected_error_begin() noexcept {
    dbg::begin_expected_error_scope();
}

void nncase::runtime::_nncase_expected_error_end() noexcept {
    dbg::end_expected_error_scope();
}

uint64_t nncase::runtime::_nncase_expected_error_count() noexcept {
    return dbg::suppressed_expected_error_count();
}

result<void> interpreter::load_model(gsl::span<const gsl::byte> buffer,
                                     bool copy_buffer) noexcept {
    return diagnose("load_model", "interpreter.load_model", reinterpret_cast<uintptr_t>(this), [&]() -> result<void> {
        std::lock_guard<std::mutex> update_lock(model_update_mutex_.value);
        executor_.stop_and_drain();
        struct resume_scope {
            request_executor &executor;
            ~resume_scope() { executor.resume(); }
        } resume{executor_};
        std::lock_guard<std::mutex> invocation_lock(invocation_mutex_.value);
        return load_model_core(buffer, copy_buffer);
    });
}

result<void> interpreter::load_model_core(gsl::span<const gsl::byte> buffer,
                                          bool copy_buffer) noexcept {
    if (copy_buffer) {
        char_array_buffer array_buffer(buffer.as_span<const char>());
        std::istream stream(&array_buffer);
        return load_model_core(stream);
    }

    if (buffer.size_bytes() < sizeof(model_header)) {
        char expected[48], actual[48];
        std::snprintf(expected, sizeof(expected), "at least %zu bytes", sizeof(model_header));
        std::snprintf(actual, sizeof(actual), "%zu bytes", buffer.size_bytes());
        count_expected_check_failure();
        record_constraint_failure(std::errc::invalid_argument, "INVALID_MODEL",
            "The model buffer is shorter than the required header.", -1, expected, actual);
        return err(std::errc::invalid_argument);
    }
    span_reader reader(buffer);
    auto &header = *reader.get_ref<model_header>();
    try_(initialize_model(header));
    if (header.modules > reader.avail() / sizeof(module_header)) {
        record_diagnostic(std::errc::invalid_argument, "INVALID_MODEL",
            "The declared module count exceeds the available model data.");
        count_expected_check_failure();
        return err(std::errc::invalid_argument);
    }
    std::vector<std::unique_ptr<runtime_module>> new_modules;
    try {
        new_modules.resize(header.modules);
    } catch (...) {
        return err(std::errc::not_enough_memory);
    }
    runtime_function *new_entry_function = nullptr;

    for (size_t i = 0; i < header.modules; i++) {
        CHECK_WITH_ERR(reader.avail() >= sizeof(module_header),
                       std::errc::invalid_argument);
        auto mod_type = reader.peek_with_offset<decltype(module_header::kind)>(
            offsetof(module_header, kind));
        auto mod_size = reader.peek_with_offset<decltype(module_header::size)>(
            offsetof(module_header, size));
        CHECK_WITH_ERR(mod_size >= sizeof(module_header) &&
                           mod_size <= reader.avail(),
                       std::errc::invalid_argument);
        auto payload = reader.read_span(mod_size);
        try_var(rt_module, runtime_module::create(mod_type));

        try_(rt_module->initialize(payload, *this));
        if (header.entry_module != MODEL_HAS_NO_ENTRY) {
            if (i == header.entry_module) {
                try_set(new_entry_function,
                        rt_module->find_function_by_id(header.entry_function));
            }
        }

        new_modules[i] = std::move(rt_module);
    }

    modules_ = std::move(new_modules);
    entry_function_ = new_entry_function;
    input_tensors_.clear();
    output_tensors_.clear();

    return ok();
}

result<void> interpreter::load_model(std::istream &stream) noexcept {
    return diagnose("load_model", "interpreter.load_model", reinterpret_cast<uintptr_t>(this), [&]() -> result<void> {
        std::lock_guard<std::mutex> update_lock(model_update_mutex_.value);
        executor_.stop_and_drain();
        struct resume_scope {
            request_executor &executor;
            ~resume_scope() { executor.resume(); }
        } resume{executor_};
        std::lock_guard<std::mutex> invocation_lock(invocation_mutex_.value);
        return load_model_core(stream);
    });
}

result<void> interpreter::load_model_core(std::istream &stream) noexcept {
    const auto model_begin = stream.tellg();
    CHECK_WITH_ERR(model_begin >= 0, std::errc::invalid_argument);
    stream.seekg(0, std::ios::end);
    const auto model_end = stream.tellg();
    CHECK_WITH_ERR(model_end >= model_begin &&
                       model_end - model_begin >=
                           static_cast<std::streamoff>(sizeof(model_header)),
                   std::errc::invalid_argument);
    stream.seekg(model_begin);
    stream_reader reader(stream);
    auto header = reader.read<model_header>();
    CHECK_WITH_ERR(static_cast<bool>(stream), std::errc::invalid_argument);
    try_(initialize_model(header));
    const auto modules_begin = reader.tell();
    CHECK_WITH_ERR(modules_begin >= model_begin && modules_begin <= model_end, std::errc::invalid_argument);
    if (header.modules > static_cast<uint64_t>(model_end - modules_begin) / sizeof(module_header)) {
        record_diagnostic(std::errc::invalid_argument, "INVALID_MODEL",
            "The declared module count exceeds the available model stream data.");
        count_expected_check_failure();
        return err(std::errc::invalid_argument);
    }
    std::vector<std::unique_ptr<runtime_module>> new_modules;
    try {
        new_modules.resize(header.modules);
    } catch (...) {
        return err(std::errc::not_enough_memory);
    }
    runtime_function *new_entry_function = nullptr;

    std::streampos module_pos = modules_begin;
    for (size_t i = 0; i < header.modules; i++) {
        reader.seek(module_pos);

        auto mod_header = reader.read<module_header>();
        CHECK_WITH_ERR(static_cast<bool>(stream) &&
                           mod_header.size >= sizeof(module_header),
                       std::errc::invalid_argument);
        const auto remaining = model_end - module_pos;
        CHECK_WITH_ERR(remaining >= 0 &&
                           mod_header.size <=
                               static_cast<uint64_t>(remaining),
                       std::errc::invalid_argument);
        try_var(rt_module, runtime_module::create(mod_header.kind));

        reader.seek(module_pos);
        try_(rt_module->initialize(reader, *this));
        if (header.entry_module != MODEL_HAS_NO_ENTRY) {
            if (i == header.entry_module) {
                try_set(new_entry_function,
                        rt_module->find_function_by_id(header.entry_function));
            }
        }

        new_modules[i] = std::move(rt_module);
        module_pos += static_cast<std::streamoff>(mod_header.size);
    }


    modules_ = std::move(new_modules);
    entry_function_ = new_entry_function;
    input_tensors_.clear();
    output_tensors_.clear();

    return ok();
}

result<void>
interpreter::initialize_model(const model_header &header) noexcept {
    // 1. Validate model
    if (header.identifier != MODEL_IDENTIFIER)
        return err(nncase_errc::invalid_model_indentifier);
    if (header.version != MODEL_VERSION)
        return err(nncase_errc::invalid_model_version);
    if (header.entry_module != MODEL_HAS_NO_ENTRY &&
        header.entry_module >= header.modules)
        return err(std::errc::invalid_argument);

    return ok();
}

size_t interpreter::inputs_size() const noexcept {
    return entry_function_->parameters_size();
}

size_t interpreter::outputs_size() const noexcept {
    auto &ret_type = entry_function_->return_type();
    auto tuple_t = ret_type.as<tuple_type>();
    return tuple_t.is_ok() ? tuple_t.unwrap()->fields().size() : 1;
}

tensor_type interpreter::input_tensor_type(size_t index) const noexcept {
    return entry_function_->parameter_type(index)
        .expect("Invalid input index")
        .as<tensor_type>()
        .expect("Not a tensor type");
}
tensor_type interpreter::output_tensor_type(size_t index) const noexcept {
    auto &ret_type = entry_function_->return_type();
    auto tuple_t = ret_type.as<tuple_type>();
    return (tuple_t.is_ok() ? tuple_t.unwrap()->fields()[index] : ret_type)
        .as<tensor_type>()
        .expect("Not a tensor type");
}

tensor_desc interpreter::input_desc(size_t index) const noexcept {
    auto type = input_tensor_type(index)->dtype();
    auto dtype = type.as<prim_type_t>().expect("Not a prim type");
    auto size_bytes = get_bytes(dtype, input_shape(index));
    size_t start = 0;
    for (size_t i = 0; i < index; i++) {
        auto type = input_tensor_type(i)->dtype();
        auto dtype = type.as<prim_type_t>().expect("Not a prim type");
        start += get_bytes(dtype, input_shape(i));
    }
    return {dtype->typecode(), start, size_bytes};
}

tensor_desc interpreter::output_desc(size_t index) const noexcept {
    auto type = output_tensor_type(index)->dtype();
    auto dtype = type.as<prim_type_t>().expect("Not a prim type");
    auto size_bytes = get_bytes(dtype, output_shape(index));
    size_t start = 0;
    for (size_t i = 0; i < index; i++) {
        auto type = output_tensor_type(i)->dtype();
        auto dtype = type.as<prim_type_t>().expect("Not a prim type");
        start += get_bytes(dtype, output_shape(i));
    }
    return {dtype->typecode(), start, size_bytes};
}

dims_t interpreter::input_shape(size_t index) const noexcept {
    auto type = input_tensor_type(index);
    return type->shape().as_fixed().expect("Not fixed shape");
}

dims_t interpreter::output_shape(size_t index) const noexcept {
    auto type = output_tensor_type(index);
    return type->shape().as_fixed().expect("Not fixed shape");
}

result<runtime_tensor> interpreter::input_tensor(size_t index) noexcept {
    return diagnose("bind_tensor", "interpreter.input_tensor", reinterpret_cast<uintptr_t>(this), [&]() -> result<runtime_tensor> {
        std::lock_guard<std::mutex> lock(invocation_mutex_.value);
        if (!entry_function_) {
            record_diagnostic(std::errc::operation_not_permitted, "INVALID_MODEL", "No model entry function is loaded.");
            return err(std::errc::operation_not_permitted);
        }
        if (index >= inputs_size()) {
            char expected[48], actual[48];
            std::snprintf(expected, sizeof(expected), "index less than %zu", inputs_size());
            std::snprintf(actual, sizeof(actual), "%zu", index);
            count_expected_check_failure();
            record_constraint_failure(std::errc::result_out_of_range, "OUT_OF_BOUNDS", "The input tensor index is outside the model's range.", -1, expected, actual);
            return err(std::errc::result_out_of_range);
        }
        if (input_tensors_.empty()) {
            input_tensors_.resize(inputs_size());
        }
        return ok(input_tensors_[index]);
    });
}

result<void> interpreter::input_tensor(size_t index,
                                       runtime_tensor tensor) noexcept {
    return diagnose("bind_tensor", "interpreter.input_tensor", reinterpret_cast<uintptr_t>(this), [&]() -> result<void> {
        std::lock_guard<std::mutex> lock(invocation_mutex_.value);
        if (!entry_function_) {
            record_diagnostic(std::errc::operation_not_permitted, "INVALID_MODEL", "No model entry function is loaded.");
            return err(std::errc::operation_not_permitted);
        }
        if (index >= inputs_size()) {
            char expected[48], actual[48];
            std::snprintf(expected, sizeof(expected), "index less than %zu", inputs_size());
            std::snprintf(actual, sizeof(actual), "%zu", index);
            count_expected_check_failure();
            record_constraint_failure(std::errc::result_out_of_range, "OUT_OF_BOUNDS", "The input tensor index is outside the model's range.", -1, expected, actual);
            return err(std::errc::result_out_of_range);
        }
        CHECK_WITH_ERR(!tensor.empty(), std::errc::invalid_argument);
        auto desc = input_desc(index);
        if (tensor.datatype() != desc.datatype) {
            count_expected_check_failure();
            record_datatype_failure(std::errc::invalid_argument, index, desc.datatype, tensor.datatype());
            return err(std::errc::invalid_argument);
        }
        auto expected_shape = input_shape(index);
        if (tensor.shape() != gsl::span(expected_shape)) {
            count_expected_check_failure();
            record_shape_failure(std::errc::invalid_argument, index, expected_shape.data(), expected_shape.size(), tensor.shape().data(), tensor.shape().size());
            return err(std::errc::invalid_argument);
        }
        CHECK_WITH_ERR(tensor.strides().size() == tensor.shape().size() &&
                           tensor.impl()->buffer().size_bytes() >= desc.size,
                       std::errc::invalid_argument);
        if (input_tensors_.empty()) {
            input_tensors_.resize(inputs_size());
        }
        input_tensors_[index] = tensor;
        return ok();
    });
}

result<runtime_tensor> interpreter::output_tensor(size_t index) noexcept {
    return diagnose("bind_tensor", "interpreter.output_tensor", reinterpret_cast<uintptr_t>(this), [&]() -> result<runtime_tensor> {
        std::lock_guard<std::mutex> lock(invocation_mutex_.value);
        if (!entry_function_) {
            record_diagnostic(std::errc::operation_not_permitted, "INVALID_MODEL", "No model entry function is loaded.");
            return err(std::errc::operation_not_permitted);
        }
        if (index >= outputs_size()) {
            char expected[48], actual[48];
            std::snprintf(expected, sizeof(expected), "index less than %zu", outputs_size());
            std::snprintf(actual, sizeof(actual), "%zu", index);
            count_expected_check_failure();
            record_constraint_failure(std::errc::result_out_of_range, "OUT_OF_BOUNDS", "The output tensor index is outside the model's range.", -1, expected, actual);
            return err(std::errc::result_out_of_range);
        }
        if (output_tensors_.empty()) {
            output_tensors_.resize(outputs_size());
        }
        return ok(output_tensors_[index]);
    });
}

result<void> interpreter::output_tensor(size_t index,
                                        runtime_tensor tensor) noexcept {
    return diagnose("bind_tensor", "interpreter.output_tensor", reinterpret_cast<uintptr_t>(this), [&]() -> result<void> {
        std::lock_guard<std::mutex> lock(invocation_mutex_.value);
        if (!entry_function_) {
            record_diagnostic(std::errc::operation_not_permitted, "INVALID_MODEL", "No model entry function is loaded.");
            return err(std::errc::operation_not_permitted);
        }
        if (index >= outputs_size()) {
            char expected[48], actual[48];
            std::snprintf(expected, sizeof(expected), "index less than %zu", outputs_size());
            std::snprintf(actual, sizeof(actual), "%zu", index);
            count_expected_check_failure();
            record_constraint_failure(std::errc::result_out_of_range, "OUT_OF_BOUNDS", "The output tensor index is outside the model's range.", -1, expected, actual);
            return err(std::errc::result_out_of_range);
        }
        CHECK_WITH_ERR(!tensor.empty(), std::errc::invalid_argument);
        auto desc = output_desc(index);
        if (tensor.datatype() != desc.datatype) {
            count_expected_check_failure();
            record_datatype_failure(std::errc::invalid_argument, index, desc.datatype, tensor.datatype());
            return err(std::errc::invalid_argument);
        }
        auto expected_shape = output_shape(index);
        if (tensor.shape() != gsl::span(expected_shape)) {
            count_expected_check_failure();
            record_shape_failure(std::errc::invalid_argument, index, expected_shape.data(), expected_shape.size(), tensor.shape().data(), tensor.shape().size());
            return err(std::errc::invalid_argument);
        }
        CHECK_WITH_ERR(tensor.strides().size() == tensor.shape().size() &&
                           tensor.impl()->buffer().size_bytes() >= desc.size,
                       std::errc::invalid_argument);
        if (output_tensors_.empty()) {
            output_tensors_.resize(outputs_size());
        }
        output_tensors_[index] = tensor;
        return ok();
    });
}

void interpreter::set_profiling(uint8_t enabled) noexcept {
    options().set("profiling", enabled);
}

result<void> interpreter::run() noexcept {
    return diagnose("run", "interpreter.run", reinterpret_cast<uintptr_t>(this), [&]() -> result<void> {
        auto admission = executor_.acquire();
        if (admission.is_err()) {
            diagnostic_scope admitting("queue_admission", "request_executor.acquire");
            record_diagnostic(admission.unwrap_err(), nullptr,
                admission.unwrap_err() == std::errc::device_or_resource_busy
                    ? "The runtime execution queue is full."
                    : "The runtime is stopping and cannot accept this request.");
            admitting.fail(admission.unwrap_err());
            return err(admission.unwrap_err());
        }
        auto ticket = admission.unwrap();
        request_context request{
            next_request_id_.fetch_add(1, std::memory_order_relaxed) + 1,
            std::chrono::steady_clock::now() + request_deadline,
            request_state::preprocessing_skipped};
        set_diagnostic_request(request.id);
        pipeline_coordinator pipeline(request);
        try_(pipeline.begin_preprocessing(true));
        try_(pipeline.begin_kpu());
        auto wait_result = executor_.wait(ticket, request.deadline);
        if (wait_result.is_err()) {
            diagnostic_scope waiting("queue_wait", "request_executor.wait");
            record_diagnostic(wait_result.unwrap_err(), nullptr,
                wait_result.unwrap_err() == std::errc::timed_out
                    ? "Timed out waiting for runtime execution queue admission."
                    : "The runtime request was cancelled while waiting in the execution queue.");
            waiting.fail(wait_result.unwrap_err());
            request.state = wait_result.unwrap_err() == std::errc::timed_out
                                ? request_state::timed_out
                                : request_state::cancelled;
            return err(wait_result.unwrap_err());
        }
        request_scope scope{this, std::chrono::steady_clock::now()};
        std::unique_lock<std::mutex> invocation_lock(invocation_mutex_.value,
                                                     std::try_to_lock);
        CHECK_WITH_ERR(invocation_lock.owns_lock(),
                       std::errc::device_or_resource_busy);
        // The request context remains private while the synchronous run() API is
        // admitted through the bounded executor.
        request.state = request_state::kpu_running;
        if (!entry_function_) {
            count_expected_check_failure();
            record_diagnostic(std::errc::operation_not_permitted, "INVALID_MODEL", "No model entry function is loaded.");
            return err(std::errc::operation_not_permitted);
        }
        std::vector<value_t> params(inputs_size(), nullptr);
        for (size_t i = 0; i < params.size(); i++) {
            if (i >= input_tensors_.size()) {
                count_expected_check_failure();
                record_constraint_failure(std::errc::invalid_argument, "INVALID_ARGUMENT", "A model input tensor is not bound.", i, "bound tensor", "unbound tensor");
                return err(std::errc::invalid_argument);
            }
            auto &in = input_tensors_[i];
            CHECK_WITH_ERR(!in.empty(), std::errc::invalid_argument);
            auto desc = input_desc(i);
            if (in.datatype() != desc.datatype) {
                count_expected_check_failure();
                record_datatype_failure(std::errc::invalid_argument, i, desc.datatype, in.datatype());
                return err(std::errc::invalid_argument);
            }
            auto expected_shape = input_shape(i);
            if (in.shape() != gsl::span(expected_shape)) {
                count_expected_check_failure();
                record_shape_failure(std::errc::invalid_argument, i, expected_shape.data(), expected_shape.size(), in.shape().data(), in.shape().size());
                return err(std::errc::invalid_argument);
            }
            CHECK_WITH_ERR(in.strides().size() == in.shape().size() &&
                               in.impl()->buffer().size_bytes() >= desc.size,
                           std::errc::invalid_argument);
            params[i] = in.impl();
        }

        auto is_tensor_output = entry_function_->return_type().is_a<tensor_type>();
        if (output_tensors_.empty()) {
            try_var(ret_value, entry_function_->invoke(params));
            if (is_tensor_output) {
                try_var(t, ret_value.as<tensor>());
                if (output_tensors_.empty())
                    output_tensors_.resize(outputs_size());
                output_tensors_[0] = runtime_tensor(t);
            } else {
                try_var(tp, ret_value.as<tuple>());
                if (output_tensors_.empty())
                    output_tensors_.resize(outputs_size());
                for (size_t i = 0; i < tp->fields().size(); i++) {
                    try_var(t, tp->fields()[i].as<tensor>());
                    output_tensors_[i] = runtime_tensor(t);
                }
            }
        } else {
            std::vector<value_t> ret_fields(outputs_size(), nullptr);
            for (size_t i = 0; i < ret_fields.size(); i++) {
                CHECK_WITH_ERR(i < output_tensors_.size(),
                               std::errc::invalid_argument);
                auto &out = output_tensors_[i];
                CHECK_WITH_ERR(!out.empty(), std::errc::invalid_argument);
                auto desc = output_desc(i);
                if (out.datatype() != desc.datatype) {
                    count_expected_check_failure();
                    record_datatype_failure(std::errc::invalid_argument, i, desc.datatype, out.datatype());
                    return err(std::errc::invalid_argument);
                }
                auto expected_shape = output_shape(i);
                if (out.shape() != gsl::span(expected_shape)) {
                    count_expected_check_failure();
                    record_shape_failure(std::errc::invalid_argument, i, expected_shape.data(), expected_shape.size(), out.shape().data(), out.shape().size());
                    return err(std::errc::invalid_argument);
                }
                CHECK_WITH_ERR(out.strides().size() == out.shape().size() &&
                                   out.impl()->buffer().size_bytes() >= desc.size,
                               std::errc::invalid_argument);
                ret_fields[i] = out.impl();
            }

            try_(entry_function_->invoke(
                params, is_tensor_output
                            ? ret_fields[0]
                            : tuple(std::in_place, std::move(ret_fields))));
        }

        pipeline.complete();
        scope.terminal = request_executor::terminal_state::completed;
        return ok();
    });
}

interpreter::runtime_statistics_snapshot
interpreter::runtime_statistics() const noexcept {
    return executor_.runtime_statistics();
}

result<runtime_module *> interpreter::find_module_by_id(size_t index) noexcept {
    CHECK_WITH_ERR(index < modules_.size(), std::errc::result_out_of_range);
    return ok(modules_[index].get());
}

result<size_t> interpreter::find_id_by_module(runtime_module *module) noexcept {
    auto it = std::find_if(modules_.begin(), modules_.end(),
                           [&module](const std::unique_ptr<runtime_module> &p) {
                               return p.get() == module;
                           });
    if (it == modules_.end()) {
        return err(std::errc::result_out_of_range);
    }
    return ok((it - modules_.begin()));
}

options_dict &interpreter::options() noexcept { return options_; }

result<runtime_function *> interpreter::entry_function() noexcept {
    if (entry_function_)
        return ok(entry_function_);
    return err(std::errc::no_such_file_or_directory);
}
