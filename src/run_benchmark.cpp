#include "run_benchmark.hpp"

#include "benchmark.hpp"

#include <algorithm>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace {

int sum_vector(const std::vector<int>& data) {
	int sum = 0;
	for (int value : data) {
		sum += value;
	}
	return sum;
}

} // namespace

void run_benchmark() {
	std::vector<int> data(1 << 16);
	std::mt19937 rng{42};
	std::iota(data.begin(), data.end(), 0);
	std::shuffle(data.begin(), data.end(), rng);

	bench::Config config;
	config.samples = 30;
	config.pin_thread = true;

	bench::Benchmark benchmark{config};

	const auto sum_result = benchmark.run("sum_vector", [&] {
		bench::escape(data.data());
		return sum_vector(data);
	});

	const auto accumulate_result = benchmark.run("std::accumulate", [&] {
		bench::escape(data.data());
		return std::accumulate(data.begin(), data.end(), 0);
	});

	const auto sort_result = benchmark.run(
		"std::sort",
		[&] {
			std::shuffle(data.begin(), data.end(), rng);
			bench::escape(data.data());
		},
		[&] { std::sort(data.begin(), data.end()); });

	bench::Benchmark::print(sum_result);
	std::cout << '\n';
	bench::Benchmark::print(accumulate_result);
	std::cout << '\n';
	bench::Benchmark::print(sort_result);
	std::cout << '\n';
	bench::Benchmark::print_table({sum_result, accumulate_result, sort_result});
}
