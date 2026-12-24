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
#pragma once
#include "allocator.h"
#include "dump_manager.h"
#include "model.h"
#include "result.h"
#include "runtime_module.h"
#include "runtime_tensor.h"
#include <gsl/gsl-lite.hpp>
#include <atomic>
#include <cstdint>
#include <chrono>
#include <istream>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <set>
#include <nncase/shape.h>
#include <nncase/tensor.h>
#include <nncase/type.h>
#include <string>
#include <unordered_map>
#include <variant>

BEGIN_NS_NNCASE_RUNTIME

// Private regression hook; not part of the supported runtime API.
int _nncase_interpreter_executor_deadline_self_test() noexcept;
int _nncase_pipeline_request_self_test() noexcept;
int _nncase_interpreter_shutdown_self_test() noexcept;
int _nncase_interpreter_diagnostics_self_test() noexcept;
int _nncase_interpreter_observability_self_test() noexcept;
int _nncase_interpreter_diagnostics_enabled() noexcept;
void _nncase_expected_error_begin() noexcept;
void _nncase_expected_error_end() noexcept;
uint64_t _nncase_expected_error_count() noexcept;

class NNCASE_API options_dict {
  public:
    template <class T> result<T> get_scalar_opt(std::string_view name) {
        try_var(value, get<scalar>(name));
        return ok(value.template as<T>());
    }

    template <class T> result<T> get(std::string_view name) {
        auto it = values_.find(name);
        if (it != values_.end())
            return ok(std::get<T>(it->second));
        else
            return err(std::errc::result_out_of_range);
    }

    template <class T> void set(std::string_view name, T value) {
        values_[name] = value;
    }

  private:
    std::unordered_map<std::string_view, std::variant<scalar, std::string>>
        values_;
};

struct tensor_desc {
    typecode_t datatype;
    size_t start;
    size_t size;
};

class NNCASE_API interpreter {
  public:
    struct runtime_statistics_snapshot {
        uint64_t submitted;
        uint64_t accepted;
        uint64_t completed;
        uint64_t busy;
        uint64_t timed_out;
        uint64_t cancelled;
        uint64_t failed;
        uint64_t in_flight;
        uint64_t max_in_flight;
    };

    interpreter() noexcept;
    interpreter(interpreter &) = delete;
    // The request executor, its mutex and condition variable and the request
    // id counter cannot be moved while requests may be waiting on them.
    interpreter(interpreter &&) = delete;

    [[nodiscard]] result<void> load_model(gsl::span<const gsl::byte> buffer,
                                          bool copy_buffer = false) noexcept;

    [[nodiscard]] result<void> load_model(std::istream &stream) noexcept;

    options_dict &options() noexcept;
    result<runtime_module *> find_module_by_id(size_t index) noexcept;
    result<size_t> find_id_by_module(runtime_module *module) noexcept;

    /* V1 APIs */

    size_t inputs_size() const noexcept;
    size_t outputs_size() const noexcept;
    tensor_desc input_desc(size_t index) const noexcept;
    tensor_desc output_desc(size_t index) const noexcept;
    dims_t input_shape(size_t index) const noexcept;
    dims_t output_shape(size_t index) const noexcept;
    result<runtime_tensor> input_tensor(size_t index) noexcept;
    result<void> input_tensor(size_t index, runtime_tensor tensor) noexcept;
    result<runtime_tensor> output_tensor(size_t index) noexcept;
    result<void> output_tensor(size_t index, runtime_tensor tensor) noexcept;

    result<void> run() noexcept;
    runtime_statistics_snapshot runtime_statistics() const noexcept;

    /* V2 APIs */

    result<runtime_function *>
    find_function_by_name(std::string_view name) noexcept;
    result<runtime_function *> entry_function() noexcept;
    std::shared_ptr<nncase::runtime::dump_manager> dump_manager() noexcept {
        if (!dump_manager_) {
            dump_manager_ = std::make_shared<nncase::runtime::dump_manager>();
        }
        return dump_manager_;
    }
    void set_profiling(uint8_t enabled) noexcept;

  private:
    friend int _nncase_interpreter_executor_deadline_self_test() noexcept;
    friend int _nncase_pipeline_request_self_test() noexcept;
    friend int _nncase_interpreter_shutdown_self_test() noexcept;
    friend int _nncase_interpreter_diagnostics_self_test() noexcept;
    friend int _nncase_interpreter_observability_self_test() noexcept;

    enum class request_state : uint8_t {
        preprocessing,
        preprocessing_skipped,
        kpu_queued,
        kpu_running,
        completed,
        cancelled,
        timed_out,
        failed
    };

    struct request_context {
        uint64_t id;
        std::chrono::steady_clock::time_point deadline;
        request_state state;
        bool cancel_requested = false;

        result<void> begin_kpu() noexcept;
        void cancel() noexcept;
    };

    class pipeline_coordinator {
      public:
        explicit pipeline_coordinator(request_context &request) noexcept
            : request_(request) {}

        result<void> begin_preprocessing(bool external) noexcept;
        result<void> complete_preprocessing(result<void> stage_result) noexcept;
        result<void> begin_kpu() noexcept;
        void complete() noexcept;
        void fail() noexcept;
        void cancel() noexcept;

      private:
        result<void> check_request() noexcept;
        request_context &request_;
    };

    struct movable_mutex {
        movable_mutex() noexcept = default;
        movable_mutex(movable_mutex &&) noexcept {}
        movable_mutex &operator=(movable_mutex &&) noexcept { return *this; }
        std::mutex value;
    };

    class request_executor {
      public:
        static constexpr size_t capacity = 4;
        enum class terminal_state : uint8_t {
            completed,
            cancelled,
            timed_out,
            failed
        };
        result<uint64_t> acquire() noexcept;
        result<void> wait(uint64_t ticket,
                          std::chrono::steady_clock::time_point deadline) noexcept;
        void release(terminal_state terminal = terminal_state::completed,
                     uint64_t active_us = 0) noexcept;
        void stop_and_drain() noexcept;
        result<void> stop_and_drain_until(
            std::chrono::steady_clock::time_point deadline) noexcept;
        void resume() noexcept;

        struct diagnostics_snapshot {
            uint64_t accepted;
            uint64_t busy;
            uint64_t timed_out;
            uint64_t cancelled;
            uint64_t queue_wait_us;
            uint64_t active_us;
        };
        diagnostics_snapshot diagnostics() const noexcept;
        runtime_statistics_snapshot runtime_statistics() const noexcept;

      private:
        enum class lifecycle_state : uint8_t { accepting, stopping };
        mutable std::mutex mutex_;
        std::condition_variable condition_;
        uint64_t next_ticket_ = 0;
        uint64_t serving_ticket_ = 0;
        size_t in_flight_ = 0;
        std::set<uint64_t> cancelled_tickets_;
        lifecycle_state lifecycle_ = lifecycle_state::accepting;
        uint64_t accepted_ = 0;
        uint64_t busy_ = 0;
        uint64_t timed_out_ = 0;
        uint64_t cancelled_ = 0;
        uint64_t queue_wait_us_ = 0;
        uint64_t active_us_ = 0;
        uint64_t submitted_total_ = 0;
        uint64_t accepted_total_ = 0;
        uint64_t completed_total_ = 0;
        uint64_t busy_total_ = 0;
        uint64_t timed_out_total_ = 0;
        uint64_t cancelled_total_ = 0;
        uint64_t failed_total_ = 0;
        size_t max_in_flight_ = 0;
    };

    struct request_scope {
        interpreter *owner;
        std::chrono::steady_clock::time_point active_begin;
        request_executor::terminal_state terminal =
            request_executor::terminal_state::failed;
        ~request_scope() {
            if (owner) {
                const auto active_us = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - active_begin).count());
                owner->executor_.release(terminal, active_us);
            }
        }
    };

    static constexpr std::chrono::milliseconds request_deadline{30000};

    result<void> load_model_core(gsl::span<const gsl::byte> buffer,
                                 bool copy_buffer) noexcept;
    result<void> load_model_core(std::istream &stream) noexcept;

    tensor_type input_tensor_type(size_t index) const noexcept;
    tensor_type output_tensor_type(size_t index) const noexcept;

    result<void> initialize_model(const model_header &header) noexcept;

  private:
    std::shared_ptr<nncase::runtime::dump_manager> dump_manager_;
    std::vector<std::unique_ptr<runtime_module>> modules_;
    runtime_function *entry_function_;
    options_dict options_;
    std::vector<runtime_tensor> input_tensors_;
    std::vector<runtime_tensor> output_tensors_;
    movable_mutex invocation_mutex_;
    movable_mutex model_update_mutex_;
    std::atomic<uint64_t> next_request_id_{0};
    request_executor executor_;
};

END_NS_NNCASE_RUNTIME
