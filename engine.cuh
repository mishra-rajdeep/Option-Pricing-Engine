#include "helpers.cuh"

class Engine
{
    private:
        int N_MAX = 100000000; 
        curandStatePhilox4_32_10_t * d_rnd_state;
        curandStateSobol32_t * d_sobol_state;
        double * d_arr;
    public:
    int max_threads() { return N_MAX; }
    Engine();
    ~Engine();
    float european_call_nodivd_naive(int num_threads, float stock_price, float strike, float time, float risk_free_rate, float volatility);
    float european_call_nodivd_antithetic(int num_threads, float stock_price, float strike, float time, float risk_free_rate, float volatility);
    float european_call_nodivd_sobol(int num_threads, float stock_price, float strike, float time, float risk_free_rate, float volatility);

};