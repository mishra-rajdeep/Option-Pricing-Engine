#include "engine.cuh"
#define BLOCK_SIZE 1024

//////////// Kernels ////////////
__global__ void setup_rng(curandStatePhilox4_32_10_t * state, unsigned long long seed) {
    int id = threadIdx.x + blockIdx.x * blockDim.x;
    curand_init(seed, id, 0, &state[id]);
}

__global__ void setup_sobol(curandStateSobol32_t * state, curandDirectionVectors32_t * vectors) {
    // !TODO: Fix sobol
    // if (threadIdx.x == 0 && blockIdx.x == 0)
    //     curand_init(vectors, 0, state);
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

__global__ void european_call_kernel_naive(double * d_payoff, curandStatePhilox4_32_10_t * rnd_state, int N_simulations, int workers, float stock_price_exp_drift, float strike, float diffusion) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    double payoff = 0.0;
    if (idx < N_simulations) {
        curandStatePhilox4_32_10_t local_state = rnd_state[idx];
        #pragma unroll
        for (int i = 0; i < workers/2; i++) {
            float2 Z = curand_normal2(&local_state);
            payoff += fmaxf((stock_price_exp_drift * __expf(diffusion*Z.x) - strike), 0.0f);
            payoff += fmaxf((stock_price_exp_drift * __expf(diffusion*Z.y) - strike), 0.0f);
        }
        rnd_state[idx] = local_state;
    }
    double block_total = block_sum(payoff);
    if (threadIdx.x == 0) {
        atomicAdd(d_payoff, block_total);
    }
}

__global__ void european_call_kernel_antithetic(double * d_payoff, curandStatePhilox4_32_10_t * rnd_state, int N_simulations, int workers, float stock_price_exp_drift, float strike, float diffusion) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    double payoff = 0.0;
    if (idx < N_simulations) {
        curandStatePhilox4_32_10_t local_state = rnd_state[idx];
        #pragma unroll
        for (int i = 0; i < workers/2; i++) {
            float Z = curand_normal(&local_state);
            float f = __expf(diffusion*Z);
            payoff += fmaxf((stock_price_exp_drift * f - strike), 0.0f);
            payoff += fmaxf((stock_price_exp_drift / f - strike), 0.0f);
        }
        rnd_state[idx] = local_state;
    }
    double block_total = block_sum(payoff);
    if (threadIdx.x == 0) {
        atomicAdd(d_payoff, block_total);
    }
}

__global__ void european_call_kernel_sobol(double * d_payoff, curandStateSobol32_t * rnd_state, int N_simulations, int workers, float stock_price_exp_drift, float strike, float diffusion) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    double payoff = 0.0;
    if (idx < N_simulations) {
        curandStateSobol32_t local_state = rnd_state[0];
        skipahead(idx*workers, &local_state);
        #pragma unroll
        for (int i = 0; i < workers; i++) {
            float Z = curand_normal(&local_state);
            payoff += fmaxf((stock_price_exp_drift * __expf(diffusion*Z) - strike), 0.0f);
        }
    }
    double block_total = block_sum(payoff);
    if (threadIdx.x == 0) {
        atomicAdd(d_payoff, block_total);
    }
}

//////////// host functions ////////////
Engine::Engine(){
    CUDA_CHECK(cudaMalloc(&d_rnd_state, (N_MAX+BLOCK_SIZE) * sizeof(curandStatePhilox4_32_10_t)));
    CUDA_CHECK(cudaMalloc(&d_sobol_state, sizeof(curandStateSobol32_t)));
    setup_rng<<<(N_MAX + 2*BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(d_rnd_state, 0);
    // setup_sobol<<<1, 1>>>(d_sobol_state);
    // !TODO: fix sobol
    CUDA_CHECK(cudaMalloc(&d_arr, (N_MAX+BLOCK_SIZE) * sizeof(double)));
};

Engine::~Engine(){
    CUDA_CHECK(cudaFree(d_rnd_state));
    CUDA_CHECK(cudaFree(d_arr));
}

float Engine::european_call_nodivd_naive(int num_threads, float stock_price, float strike, float time, float risk_free_rate, float volatility)
{
    int workers_per_thread = 200; // !! Must be div by 2
    int N_simulations = (num_threads + workers_per_thread - 1) / workers_per_thread;
    float drift = (risk_free_rate - 0.5 * volatility * volatility) * time;
    float diffusion = volatility * sqrt(time);
    float stock_price_exp_drift = stock_price * exp(drift);
    CUDA_CHECK(cudaMemset(d_arr, 0, sizeof(double)));
    european_call_kernel_naive<<<(N_simulations + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(d_arr, d_rnd_state, N_simulations, workers_per_thread, stock_price_exp_drift, strike, diffusion);
    CUDA_CHECK(cudaDeviceSynchronize());
    double sum;
    CUDA_CHECK(cudaMemcpy(&sum, d_arr, sizeof(double), cudaMemcpyDeviceToHost));
    double mean = sum / (N_simulations * workers_per_thread);
    return mean * exp(-risk_free_rate * time);
}

float Engine::european_call_nodivd_antithetic(int num_threads, float stock_price, float strike, float time, float risk_free_rate, float volatility)
{
    int workers_per_thread = 200; // !! Must be div by 2
    int N_simulations = (num_threads + workers_per_thread - 1) / workers_per_thread;
    float drift = (risk_free_rate - 0.5 * volatility * volatility) * time;
    float diffusion = volatility * sqrt(time);
    float stock_price_exp_drift = stock_price * exp(drift);
    CUDA_CHECK(cudaMemset(d_arr, 0, sizeof(double)));
    european_call_kernel_antithetic<<<(N_simulations + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(d_arr, d_rnd_state, N_simulations, workers_per_thread, stock_price_exp_drift, strike, diffusion);
    CUDA_CHECK(cudaDeviceSynchronize());
    double sum;
    CUDA_CHECK(cudaMemcpy(&sum, d_arr, sizeof(double), cudaMemcpyDeviceToHost));
    double mean = sum / (N_simulations * workers_per_thread);
    return mean * exp(-risk_free_rate * time);
}

float Engine::european_call_nodivd_sobol(int num_threads, float stock_price, float strike, float time, float risk_free_rate, float volatility)
{
    int workers_per_thread = 200; // !! Must be div by 2
    int N_simulations = (num_threads + workers_per_thread - 1) / workers_per_thread;
    float drift = (risk_free_rate - 0.5 * volatility * volatility) * time;
    float diffusion = volatility * sqrt(time);
    float stock_price_exp_drift = stock_price * exp(drift);
    CUDA_CHECK(cudaMemset(d_arr, 0, sizeof(double)));
    european_call_kernel_sobol<<<(N_simulations + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(d_arr, d_sobol_state, N_simulations, workers_per_thread, stock_price_exp_drift, strike, diffusion);
    CUDA_CHECK(cudaDeviceSynchronize());
    double sum;
    CUDA_CHECK(cudaMemcpy(&sum, d_arr, sizeof(double), cudaMemcpyDeviceToHost));
    double mean = sum / (N_simulations * workers_per_thread);
    return mean * exp(-risk_free_rate * time);
}
