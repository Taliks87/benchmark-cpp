cmake_minimum_required(VERSION 3.27)
project(TestCpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(TestCpp src/main.cpp src/run_benchmark.cpp utils/benchmark.cpp)
target_include_directories(TestCpp PRIVATE src utils)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
	target_compile_options(TestCpp PRIVATE -Wall -Wextra -Wpedantic)
elseif(MSVC)
	target_compile_options(TestCpp PRIVATE /W4)
endif()
