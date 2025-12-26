#pragma once

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <iostream>
#include <vector>
#include <chrono> // TIME
#include <type_traits> // TIME

#define CUDA_CHECK(expr_to_check) do {            \
    cudaError_t result  = expr_to_check;          \
    if(result != cudaSuccess)                     \
    {                                             \
        fprintf(stderr,                           \
                "CUDA Runtime Error: %s:%i:%d = %s\n", \
                __FILE__,                         \
                __LINE__,                         \
                result,\
                cudaGetErrorString(result));      \
    }                                             \
} while(0)

#define TIME(call) [&]() { \
    auto start = std::chrono::high_resolution_clock::now(); \
    using ReturnType = decltype(call); \
    if constexpr (std::is_void_v<ReturnType>) { \
        call; \
        auto end = std::chrono::high_resolution_clock::now(); \
        std::chrono::duration<double, std::milli> duration = end - start; \
        std::cout << #call << " took: " << duration.count() << " ms" << std::endl; \
    } else { \
        auto result = call; \
        auto end = std::chrono::high_resolution_clock::now(); \
        std::chrono::duration<double, std::milli> duration = end - start; \
        std::cout << #call << " took: " << duration.count() << " ms" << std::endl; \
        return result; \
    } \
}()
///...