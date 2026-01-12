#include <iostream>
#include <chrono>      // TIME
#include <type_traits> // TIME
#include <cmath>
#include <algorithm>
#include <random>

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
} }()

double european_option_nodivd(float stock_price, float strike, float time, float risk_free_rate, float volatility) {
    float drift = (risk_free_rate - 0.5 * volatility * volatility) * time;
    float diffusion = volatility * sqrt(time);
    int N = 100000000;
    double total = 0.0; 
    static std::random_device rd;
    static std::mt19937 generator(rd());
    static std::normal_distribution<float> distribution(0.0f, 1.0f);
    float stock_price_exp_drift = stock_price * exp(drift);
    for (int i = 0; i < N; i++) {
        float Z = distribution(generator);
        float payoff = std::max((stock_price_exp_drift * expf(diffusion*Z) - strike), (float)0.0);
        total += payoff;
    }
    float mean = total / N;
    return mean * exp(-risk_free_rate * time);
}

int main()
{
    float stock_price = 100.0f;
    float strike = 100.0f;
    float time = 1.0f;
    float risk_free_rate = 0.05f;
    float volatility = 0.2f;
    float price = TIME(european_option_nodivd(stock_price, strike, time, risk_free_rate, volatility));
    std::cout << "Price: " << price << std::endl;
}