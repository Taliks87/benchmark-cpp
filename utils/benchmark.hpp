#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

#if !defined(__clang__) && !defined(__GNUC__) && !defined(_MSC_VER)
#include <atomic>
#endif

namespace bench {

#if defined(__clang__) || defined(__GNUC__)
#define BENCH_ALWAYS_INLINE inline __attribute__((always_inline))
#define BENCH_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define BENCH_ALWAYS_INLINE __forceinline
#define BENCH_NOINLINE __declspec(noinline)
#else
#define BENCH_ALWAYS_INLINE inline
#define BENCH_NOINLINE
#endif

// Marks an lvalue as both read and written. The compiler must materialize the
// object, cannot constant-fold it, and cannot prove that later code ignores it.
template <typename T>
BENCH_ALWAYS_INLINE void do_not_optimize(T& value) noexcept {
#if defined(__clang__) || defined(__GNUC__)
	if constexpr (std::is_scalar_v<T>) {
		asm volatile("" : "+r,m"(value) : : "memory");
	} else {
		asm volatile("" : "+m"(value) : : "memory");
	}
#elif defined(_MSC_VER)
	volatile const void* sink = &value;
	(void)sink;
	_ReadWriteBarrier();
#else
	volatile const void* sink = &value;
	(void)sink;
#endif
}

// Marks a value as used, so the expression that produced it cannot be deleted.
template <typename T>
BENCH_ALWAYS_INLINE void do_not_optimize(const T& value) noexcept {
#if defined(__clang__) || defined(__GNUC__)
	if constexpr (std::is_scalar_v<T>) {
		asm volatile("" : : "r,m"(value) : "memory");
	} else {
		asm volatile("" : : "m"(value) : "memory");
	}
#elif defined(_MSC_VER)
	volatile const void* sink = &value;
	(void)sink;
	_ReadWriteBarrier();
#else
	volatile const void* sink = &value;
	(void)sink;
#endif
}

template <typename T>
BENCH_ALWAYS_INLINE void do_not_optimize(T&& value) noexcept
	requires(!std::is_lvalue_reference_v<T&&>)
{
	T stored = std::forward<T>(value);
	do_not_optimize(stored);
}

// Makes a variable a runtime unknown. Use on every input of the measured code;
// otherwise the compiler can fold the whole call into a constant.
template <typename T>
BENCH_ALWAYS_INLINE T& opaque(T& value) noexcept {
	do_not_optimize(value);
	return value;
}

// Compiler barrier: earlier writes stay before later reads/writes.
BENCH_ALWAYS_INLINE void clobber_memory() noexcept {
#if defined(__clang__) || defined(__GNUC__)
	asm volatile("" : : : "memory");
#elif defined(_MSC_VER)
	_ReadWriteBarrier();
#else
	std::atomic_signal_fence(std::memory_order_acq_rel);
#endif
}

// Makes heap or external memory observable. Use this for buffers whose
// contents live outside the object passed to do_not_optimize().
BENCH_ALWAYS_INLINE void escape(const void* pointer) noexcept {
	do_not_optimize(pointer);
	clobber_memory();
}

BENCH_ALWAYS_INLINE void escape(void* pointer) noexcept {
	do_not_optimize(pointer);
	clobber_memory();
}

// Serializes the instruction stream around clock reads on x86 so the timed
// region cannot overlap with surrounding work. Other platforms fall back to a
// compiler barrier; the clock call itself is still a sequence point.
BENCH_ALWAYS_INLINE void timing_fence() noexcept {
#if (defined(__clang__) || defined(__GNUC__)) && (defined(__x86_64__) || defined(__i386__))
	asm volatile("lfence" : : : "memory");
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
	_mm_lfence();
#else
	clobber_memory();
#endif
}

struct Config {
	// Discarded samples that fill caches, train predictors, and raise CPU clocks.
	std::size_t warmup_samples = 8;
	// Warmup also continues until this much time has been spent in discarded
	// samples. Helps the CPU leave the cold-start frequency.
	std::chrono::nanoseconds min_warmup_duration{30'000'000};
	// Recorded samples used for statistics.
	std::size_t samples = 50;
	// Each recorded sample is stretched to at least this duration by repeating
	// the callable. Keeps clock resolution and fence cost negligible.
	std::chrono::nanoseconds min_sample_duration{1'000'000};
	std::size_t max_inner_iterations = 1u << 24;
	// When false, each sample runs the callable once. Use this if a call
	// mutates state and no setup callback restores it.
	bool auto_batch = true;
	// Pin the calling thread to one logical CPU for stabler timings.
	bool pin_thread = false;
	unsigned cpu_index = 0;
	// Print a stderr warning when the binary was built without NDEBUG.
	bool warn_if_unoptimized = true;
};

struct SampleStats {
	double min_ns = 0.0;
	double max_ns = 0.0;
	double mean_ns = 0.0;
	double median_ns = 0.0;
	double stddev_ns = 0.0;
	// stddev / mean; 0 when mean is 0.
	double cv = 0.0;
};

struct Result {
	std::string name;
	std::size_t warmup_samples = 0;
	std::size_t samples = 0;
	std::size_t inner_iterations = 1;
	SampleStats per_call;
	double calls_per_second = 0.0;
	// Per-call durations of recorded samples, in nanoseconds.
	std::vector<double> sample_ns;
};

// The measured callable is compiled at the surrounding optimization level.
// Barriers stop dead-code elimination, keep inputs/outputs observable, and
// prevent the timed loop from being collapsed. They do not freeze a pure
// function in source form: a Release build may still rewrite that function,
// which is the performance the optimized binary would actually have.
class Benchmark {
public:
	explicit Benchmark(Config config = {});

	const Config& config() const noexcept;
	void set_config(Config config);

	// Times fn(). The return value, if any, is passed through do_not_optimize().
	// Inner batching is allowed: fn must be safe to call repeatedly.
	template <typename Fn>
	Result run(std::string_view name, Fn&& fn);

	// setup() runs before every warmup and recorded sample and is not timed.
	// Use this when fn() mutates shared state (sort, shuffle, fill, ...).
	template <typename Setup, typename Fn>
	Result run(std::string_view name, Setup&& setup, Fn&& fn);

	static void print(const Result& result, std::ostream& os);
	static void print(const Result& result);
	static void print_table(const std::vector<Result>& results, std::ostream& os);
	static void print_table(const std::vector<Result>& results);

private:
	Config config_;
};

namespace detail {

using Clock = std::chrono::steady_clock;

class ThreadPin {
public:
	explicit ThreadPin(unsigned cpu_index);
	~ThreadPin();

	ThreadPin(const ThreadPin&) = delete;
	ThreadPin& operator=(const ThreadPin&) = delete;

private:
	bool active_ = false;
	std::uintptr_t previous_mask_ = 0;
};

void validate_config(const Config& config);
void warn_if_unoptimized(const Config& config);
Result finalize(std::string name, std::size_t warmup_samples, std::size_t inner_iterations,
				std::vector<double> sample_ns);

// noinline keeps the timed loop from absorbing the callable. The volatile
// pointer forces a real load of the callable object, so IPO cannot rewrite
// the call into a specialized ABI that drops captures.
template <typename Fn>
BENCH_NOINLINE decltype(auto) invoke_once(Fn& fn) {
	Fn* volatile escaped = &fn;
	clobber_memory();
	if constexpr (std::is_void_v<std::invoke_result_t<Fn&>>) {
		(*escaped)();
		clobber_memory();
	} else {
		decltype(auto) result = (*escaped)();
		do_not_optimize(result);
		return result;
	}
}

template <typename Fn>
BENCH_ALWAYS_INLINE void invoke_and_escape(Fn& fn) {
	if constexpr (std::is_void_v<std::invoke_result_t<Fn&>>) {
		invoke_once(fn);
		clobber_memory();
	} else {
		decltype(auto) result = invoke_once(fn);
		do_not_optimize(result);
	}
}

template <typename Setup, typename Fn>
void run_sample_body(Setup& setup, Fn& fn, std::size_t inner_iterations) {
	setup();
	clobber_memory();
	for (std::size_t i = 0; i < inner_iterations; ++i) {
		invoke_and_escape(fn);
	}
	clobber_memory();
}

template <typename Setup, typename Fn>
std::size_t calibrate_inner_iterations(Setup& setup, Fn& fn, const Config& config) {
	if (!config.auto_batch) {
		return 1;
	}

	std::size_t inner = 1;
	while (inner < config.max_inner_iterations) {
		setup();
		timing_fence();
		const auto start = Clock::now();
		timing_fence();
		for (std::size_t i = 0; i < inner; ++i) {
			invoke_and_escape(fn);
		}
		timing_fence();
		const auto stop = Clock::now();
		timing_fence();

		const auto elapsed = stop - start;
		if (elapsed >= config.min_sample_duration) {
			return inner;
		}

		if (inner > config.max_inner_iterations / 2) {
			return config.max_inner_iterations;
		}
		inner *= 2;
	}
	return inner;
}

template <typename Setup, typename Fn>
Result run_impl(std::string_view name, Setup& setup, Fn& fn, const Config& config) {
	validate_config(config);
	warn_if_unoptimized(config);

	ThreadPin pin{config.pin_thread ? config.cpu_index : unsigned(-1)};

	const std::size_t inner = calibrate_inner_iterations(setup, fn, config);

	std::size_t warmup_done = 0;
	const auto warmup_start = Clock::now();
	while (warmup_done < config.warmup_samples ||
		   (Clock::now() - warmup_start) < config.min_warmup_duration) {
		run_sample_body(setup, fn, inner);
		++warmup_done;
		if (warmup_done > 1'000'000) {
			break;
		}
	}

	std::vector<double> sample_ns;
	sample_ns.reserve(config.samples);

	for (std::size_t sample = 0; sample < config.samples; ++sample) {
		setup();
		clobber_memory();

		timing_fence();
		const auto start = Clock::now();
		timing_fence();

		for (std::size_t i = 0; i < inner; ++i) {
			invoke_and_escape(fn);
		}

		timing_fence();
		const auto stop = Clock::now();
		timing_fence();

		const auto elapsed_ns =
			std::chrono::duration<double, std::nano>(stop - start).count();
		sample_ns.push_back(elapsed_ns / static_cast<double>(inner));
	}

	return finalize(std::string(name), warmup_done, inner, std::move(sample_ns));
}

} // namespace detail

template <typename Fn>
Result Benchmark::run(std::string_view name, Fn&& fn) {
	auto setup = [] {};
	return detail::run_impl(name, setup, fn, config_);
}

template <typename Setup, typename Fn>
Result Benchmark::run(std::string_view name, Setup&& setup, Fn&& fn) {
	Config config = config_;
	// A setup callback usually means the callable mutates state. Repeating the
	// call without restoring that state would time a different workload.
	config.auto_batch = false;
	return detail::run_impl(name, setup, fn, config);
}

#undef BENCH_ALWAYS_INLINE
#undef BENCH_NOINLINE

} // namespace bench
