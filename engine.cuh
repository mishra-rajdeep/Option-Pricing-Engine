#include "helpers.cuh"

struct Stock{
    float price, strike, time, risk_free_rate, volatility;
    Stock(float price, float strike, float time, float risk_free_rate, float volatility) : price(price), strike(strike), time(time), risk_free_rate(risk_free_rate), volatility(volatility) {}
};

struct OptionGreeks{
    float delta, gamma, vega;
    OptionGreeks(float delta, float gamma, float vega) : delta(delta), gamma(gamma), vega(vega) {}
};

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
    float european_call_naive(int num_threads, Stock stock);
    float european_put_naive(int num_threads, Stock stock);
    float european_call_antithetic(int num_threads, Stock stock);
    float european_put_antithetic(int num_threads, Stock stock);
    float european_call_sobol(int num_threads, Stock stock);

    float asian_call(int num_threads, Stock stock);
    float asian_put(int num_threads, Stock stock);

    float digital_call(int num_threads, Stock stock);
    float digital_put(int num_threads, Stock stock);

    float barrier_call(int num_threads, float barrier, Stock stock);
    float barrier_put(int num_threads, float barrier, Stock stock);

    float lookback_call(int num_threads, Stock stock);
    float lookback_put(int num_threads, Stock stock);
};