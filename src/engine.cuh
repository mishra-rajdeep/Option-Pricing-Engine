#include "helpers.cuh"

struct Option{
    float price, strike, time, risk_free_rate, volatility;
    float barrier; // for barrier options
    Option(float price, float strike, float time, float risk_free_rate, float volatility) : price(price), strike(strike), time(time), risk_free_rate(risk_free_rate), volatility(volatility) {}
    Option(float price, float strike, float time, float risk_free_rate, float volatility, float barrier) : price(price), strike(strike), time(time), risk_free_rate(risk_free_rate), volatility(volatility), barrier(barrier) {}
};

struct OptionGreeks{
    float delta, gamma, vega;
    OptionGreeks(float delta, float gamma, float vega) : delta(delta), gamma(gamma), vega(vega) {}
};

class Engine;
typedef float (Engine::*EnginePricer)(int, Option);

class Engine
{
    private:
        int N_MAX = 100000000; 
        curandStatePhilox4_32_10_t * d_rnd_state;
        curandStateSobol32_t * d_sobol_state;
        double * d_arr, *d_arr2, *d_arr3, *d_arr4;
    public:
    int max_threads() { return N_MAX; }
    Engine();
    ~Engine();

    float european_call_naive(int num_threads, Option option);
    float european_put_naive(int num_threads, Option option);
    float european_call_antithetic(int num_threads, Option option);
    float european_put_antithetic(int num_threads, Option option);
    float european_call_sobol(int num_threads, Option option);

    float asian_call(int num_threads, Option option);
    float asian_put(int num_threads, Option option);

    float digital_call(int num_threads, Option option);
    float digital_put(int num_threads, Option option);

    float barrier_call(int num_threads, Option option);
    float barrier_put(int num_threads, Option option);

    float lookback_call(int num_threads, Option option);
    float lookback_put(int num_threads, Option option);

    //TODO: launch kernels async ( but requires special functions for each option type)  
    float get_delta(int num_threads, Option option, EnginePricer pricer);
    float get_gamma(int num_threads, Option option, EnginePricer pricer);
    float get_vega(int num_threads, Option option, EnginePricer pricer);
    OptionGreeks get_greeks(int num_threads, Option option, EnginePricer pricer);

    // uses Cholesky decomposition + MC simulation
    float small_basket_european_call(int num_threads, std::vector<float> &price, std::vector<float> &volatility, 
        std::vector<float> &weights, std::vector<std::vector<float>> &correlation_matrix, float strike, float time, float risk_free_rate);
    float small_basket_european_put(int num_threads, std::vector<float> &price, 
        std::vector<float> &volatility, std::vector<float> &weights, std::vector<std::vector<float>> &correlation_matrix, float strike, float time, float risk_free_rate);

    // uses Principal Components for MC simulation
    float big_basket_european_call(int num_threads, std::vector<float> &price, 
        std::vector<float> &volatility, std::vector<float> &weights, std::vector<std::vector<float>> &correlation_matrix, float strike, float time, float risk_free_rate);
    float big_basket_european_put(int num_threads, std::vector<float> &price, 
        std::vector<float> &volatility, std::vector<float> &weights, std::vector<std::vector<float>> &correlation_matrix, float strike, float time, float risk_free_rate);

    std::vector<float> cholesky_decomp(std::vector<std::vector<float>> &matrix);
};