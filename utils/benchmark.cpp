#include "benchmark.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace bench {
namespace {

std::string format_duration_ns(double ns) {
	std::ostringstream out;
	out << std::fixed;

	const double abs_ns = std::abs(ns);
	if (abs_ns < 1'000.0) {
		out << std::setprecision(2) << ns << " ns";
	} else if (abs_ns < 1'000'000.0) {
		out << std::setprecision(2) << (ns / 1'000.0) << " us";
	} else if (abs_ns < 1'000'000'000.0) {
		out << std::setprecision(2) << (ns / 1'000'000.0) << " ms";
	} else {
		out << std::setprecision(3) << (ns / 1'000'000'000.0) << " s";
	}
	return out.str();
}

std::string format_rate(double calls_per_second) {
	std::ostringstream out;
	out << std::fixed;

	if (calls_per_second >= 1'000'000'000.0) {
		out << std::setprecision(2) << (calls_per_second / 1'000'000'000.0) << " G/s";
	} else if (calls_per_second >= 1'000'000.0) {
		out << std::setprecision(2) << (calls_per_second / 1'000'000.0) << " M/s";
	} else if (calls_per_second >= 1'000.0) {
		out << std::setprecision(2) << (calls_per_second / 1'000.0) << " k/s";
	} else {
		out << std::setprecision(2) << calls_per_second << " /s";
	}
	return out.str();
}

double median_of_sorted(const std::vector<double>& sorted) {
	const std::size_t n = sorted.size();
	if (n % 2 == 1) {
		return sorted[n / 2];
	}
	return 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
}

} // namespace

namespace detail {

ThreadPin::ThreadPin(unsigned cpu_index) {
	if (cpu_index == unsigned(-1)) {
		return;
	}

#if defined(_WIN32)
	if (cpu_index >= sizeof(DWORD_PTR) * 8) {
		throw std::invalid_argument("cpu_index is out of range for thread affinity");
	}
	const DWORD_PTR mask = DWORD_PTR{1} << cpu_index;
	const DWORD_PTR previous = SetThreadAffinityMask(GetCurrentThread(), mask);
	if (previous == 0) {
		throw std::runtime_error("SetThreadAffinityMask failed");
	}
	previous_mask_ = static_cast<std::uintptr_t>(previous);
	active_ = true;
#else
	(void)cpu_index;
#endif
}

ThreadPin::~ThreadPin() {
#if defined(_WIN32)
	if (active_) {
		SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(previous_mask_));
	}
#endif
}

void validate_config(const Config& config) {
	if (config.samples == 0) {
		throw std::invalid_argument("Config::samples must be at least 1");
	}
	if (config.max_inner_iterations == 0) {
		throw std::invalid_argument("Config::max_inner_iterations must be at least 1");
	}
	if (config.min_sample_duration.count() < 0) {
		throw std::invalid_argument("Config::min_sample_duration must be non-negative");
	}
	if (config.min_warmup_duration.count() < 0) {
		throw std::invalid_argument("Config::min_warmup_duration must be non-negative");
	}
}

void warn_if_unoptimized(const Config& config) {
#if !defined(NDEBUG)
	static bool warned = false;
	if (config.warn_if_unoptimized && !warned) {
		std::cerr << "warning: benchmark built without NDEBUG; timings reflect a debug build\n";
		warned = true;
	}
#else
	(void)config;
#endif
}

Result finalize(std::string name, std::size_t warmup_samples, std::size_t inner_iterations,
				std::vector<double> sample_ns) {
	if (sample_ns.empty()) {
		throw std::logic_error("benchmark produced no samples");
	}

	Result result;
	result.name = std::move(name);
	result.warmup_samples = warmup_samples;
	result.samples = sample_ns.size();
	result.inner_iterations = inner_iterations;
	result.sample_ns = std::move(sample_ns);

	std::vector<double> sorted = result.sample_ns;
	std::sort(sorted.begin(), sorted.end());

	result.per_call.min_ns = sorted.front();
	result.per_call.max_ns = sorted.back();
	result.per_call.median_ns = median_of_sorted(sorted);

	const double sum = std::accumulate(sorted.begin(), sorted.end(), 0.0);
	result.per_call.mean_ns = sum / static_cast<double>(sorted.size());

	if (sorted.size() > 1) {
		double squared = 0.0;
		for (double value : sorted) {
			const double delta = value - result.per_call.mean_ns;
			squared += delta * delta;
		}
		result.per_call.stddev_ns = std::sqrt(squared / static_cast<double>(sorted.size() - 1));
	}

	if (result.per_call.mean_ns > 0.0) {
		result.per_call.cv = result.per_call.stddev_ns / result.per_call.mean_ns;
		result.calls_per_second = 1'000'000'000.0 / result.per_call.median_ns;
	}

	return result;
}

} // namespace detail

Benchmark::Benchmark(Config config) : config_(std::move(config)) {
	detail::validate_config(config_);
}

const Config& Benchmark::config() const noexcept {
	return config_;
}

void Benchmark::set_config(Config config) {
	detail::validate_config(config);
	config_ = std::move(config);
}

void Benchmark::print(const Result& result, std::ostream& os) {
	os << "benchmark: " << result.name << '\n';
	os << "  samples:       " << result.samples << " (+" << result.warmup_samples
	   << " warmup)\n";
	os << "  inner iters:   " << result.inner_iterations << '\n';
	os << "  min:           " << format_duration_ns(result.per_call.min_ns) << '\n';
	os << "  median:        " << format_duration_ns(result.per_call.median_ns) << '\n';
	os << "  mean:          " << format_duration_ns(result.per_call.mean_ns) << '\n';
	os << "  max:           " << format_duration_ns(result.per_call.max_ns) << '\n';
	os << "  stddev:        " << format_duration_ns(result.per_call.stddev_ns) << '\n';
	os << "  cv:            " << std::fixed << std::setprecision(2) << (result.per_call.cv * 100.0)
	   << " %\n";
	os << "  throughput:    " << format_rate(result.calls_per_second) << "  (from median)\n";
}

void Benchmark::print(const Result& result) {
	print(result, std::cout);
}

void Benchmark::print_table(const std::vector<Result>& results, std::ostream& os) {
	os << std::left << std::setw(24) << "name" << std::right << std::setw(12) << "median"
	   << std::setw(12) << "mean" << std::setw(12) << "min" << std::setw(10) << "cv"
	   << std::setw(12) << "iters" << '\n';

	for (const Result& result : results) {
		std::ostringstream cv;
		cv << std::fixed << std::setprecision(1) << (result.per_call.cv * 100.0) << '%';
		os << std::left << std::setw(24) << result.name << std::right << std::setw(12)
		   << format_duration_ns(result.per_call.median_ns) << std::setw(12)
		   << format_duration_ns(result.per_call.mean_ns) << std::setw(12)
		   << format_duration_ns(result.per_call.min_ns) << std::setw(10) << cv.str()
		   << std::setw(12) << result.inner_iterations << '\n';
	}
}

void Benchmark::print_table(const std::vector<Result>& results) {
	print_table(results, std::cout);
}

} // namespace bench
