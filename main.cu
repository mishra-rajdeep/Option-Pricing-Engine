#include <curand_kernel.h>
#include <thrust/reduce.h>
#include <thrust/execution_policy.h>
#include "helpers.h"
#define BLOCK_SIZE 1024
int N_MAX = 100000000; 
curandStatePhilox4_32_10_t * d_rnd_state;
double * d_arr;
__device__ double d_sum_global;

__global__ void setup(curandStatePhilox4_32_10_t * state, unsigned long long seed) {
    int id = threadIdx.x + blockIdx.x * blockDim.x;
    curand_init(seed, id, 0, &state[id]);
}

__inline__ __device__ double warp_sum(double val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val; 
}

__inline__ __device__ double block_sum(double val) {
    __shared__ double shared[BLOCK_SIZE/32];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;
    val = warp_sum(val);
    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();
    double block_val = (threadIdx.x < BLOCK_SIZE/32) ? shared[lane] : (double) 0.0;
    if (wid == 0) {
        block_val = warp_sum(block_val);
    }
    return block_val;
}

__global__ void european_options_kernel(double * d_payoff, curandStatePhilox4_32_10_t * d_state, int N_simulations, int workers, float stock_price_exp_drift, float strike, float diffusion) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    double payoff = 0.0;
    if (idx < N_simulations) {
        curandStatePhilox4_32_10_t local_state = d_state[idx];
        #pragma unroll
        for (int i = 0; i < workers/2; i++) {
            float2 Z = curand_normal2(&local_state);
            payoff += fmaxf((stock_price_exp_drift * __expf(diffusion*Z.x) - strike), 0.0f);
            payoff += fmaxf((stock_price_exp_drift * __expf(diffusion*Z.y) - strike), 0.0f);
        }
        d_state[idx] = local_state;
    }
    double block_total = block_sum(payoff);
    if (threadIdx.x == 0) {
        atomicAdd(d_payoff, block_total);
    }
}

float european_option_nodivd(int num_threads, float stock_price, float strike, float time, float risk_free_rate, float volatility) {
    int workers_per_thread = 200; // !! Must be div by 2
    int N_simulations = (num_threads + workers_per_thread - 1)/workers_per_thread;
    float drift = (risk_free_rate - 0.5 * volatility * volatility) * time;
    float diffusion = volatility * sqrt(time);
    float stock_price_exp_drift = stock_price * exp(drift);
    CUDA_CHECK(cudaMemset(d_arr, 0, sizeof(double)));
    european_options_kernel<<<(N_simulations + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(d_arr, d_rnd_state, N_simulations, workers_per_thread, stock_price_exp_drift, strike, diffusion);
    CUDA_CHECK(cudaDeviceSynchronize());
    double sum;
    CUDA_CHECK(cudaMemcpy(&sum, d_arr, sizeof(double), cudaMemcpyDeviceToHost));
    double mean = sum / (N_simulations * workers_per_thread);
    return mean * exp(-risk_free_rate * time);
}

// void run_tester(){
//     float stock_price = 100.0f;
//     float strike = 100.0f;
//     float time = 1.0f;
//     float risk_free_rate = 0.05f;
//     float volatility = 0.2f;
//     double num_threads = 1;
//     while (num_threads <= N_MAX) {
//         double avg = 0; 
//         double tot = 0; 
//         for (int i = 0; i < 10; i++) {
//             auto start = std::chrono::high_resolution_clock::now();
//             avg += european_option_nodivd((int)num_threads, stock_price, strike, time, risk_free_rate, volatility);
//             auto end = std::chrono::high_resolution_clock::now();
//             std::chrono::duration<double, std::milli> duration = end - start;
//             tot += duration.count();
//         }
//         avg /= 10;
//         std::cout << num_threads << " " << avg << " " << tot/10 << std::endl;
//         num_threads = (1.1 * num_threads);
//     }
// }

int main() {
    CUDA_CHECK(cudaMalloc(&d_rnd_state, (N_MAX+BLOCK_SIZE) * sizeof(curandStatePhilox4_32_10_t)));
    setup<<<(N_MAX + 2*BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(d_rnd_state, 0);
    CUDA_CHECK(cudaMalloc(&d_arr, (N_MAX+BLOCK_SIZE) * sizeof(double)));
    ///////////////Setup complete///////////////
    float stock_price = 100.0f;
    float strike = 100.0f;
    float time = 1.0f;
    float risk_free_rate = 0.05f;
    float volatility = 0.2f;
    float price = TIME(european_option_nodivd(N_MAX, stock_price, strike, time, risk_free_rate, volatility));
    price = TIME(european_option_nodivd(N_MAX, stock_price, strike, time, risk_free_rate, volatility));
    price = TIME(european_option_nodivd(N_MAX, stock_price, strike, time, risk_free_rate, volatility));
    price = TIME(european_option_nodivd(N_MAX, stock_price, strike, time, risk_free_rate, volatility));
    price = TIME(european_option_nodivd(N_MAX, stock_price, strike, time, risk_free_rate, volatility));
    // std::cout << "Mean: " << price << std::endl;
    // run_tester(); 
    CUDA_CHECK(cudaFree(d_rnd_state));
    CUDA_CHECK(cudaFree(d_arr));
    return 0;
}