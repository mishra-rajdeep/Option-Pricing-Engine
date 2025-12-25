#include "engine.cuh"

/* !TODO:
    0) Greeks !!!
    1) Antithetic variance reduction : (a) Z, -Z (b) sobol (c) control variates
    2) Exotic options: Asian, Lookback, Barrier, Digital
    3) Heston's model for stochastic volatility
    4) volatility curve fitting 
    5) Basket options
       (a) small basket : Matrixmul per thread 
       (b) large basket : PCA 
*/

void run_tester_naive_vs_antithetic(){
    class Engine engine;
    float stock_price = 100.0f;
    float strike = 100.0f;
    float time = 1.0f;
    float risk_free_rate = 0.05f;
    float volatility = 0.2f;
    double num_threads = 1;
    while (num_threads <= engine.max_threads()) {
        double avg_naive = engine.european_call_naive(num_threads, Stock(stock_price, strike, time, risk_free_rate, volatility)); 
        double avg_antithetic = engine.european_call_antithetic(num_threads, Stock(stock_price, strike, time, risk_free_rate, volatility)); 
        std::cout << num_threads << " " << avg_naive << " " << avg_antithetic << std::endl;
        num_threads = (1.1 * num_threads);
    }
}

int main() {
    float stock_price = 100.0f;
    float strike = 100.0f;
    float time = 1.0f;
    float risk_free_rate = 0.05f;
    float volatility = 0.2f;
    Engine engine;
    int N_MAX = engine.max_threads();
    float price = TIME(engine.european_call_antithetic(N_MAX, Stock(stock_price, strike, time, risk_free_rate, volatility)));
    price = TIME(engine.european_call_antithetic(N_MAX, Stock(stock_price, strike, time, risk_free_rate, volatility)));
    price = TIME(engine.asian_call(N_MAX, Stock(stock_price, strike, time, risk_free_rate, volatility)));
    price = TIME(engine.asian_call(N_MAX, Stock(stock_price, strike, time, risk_free_rate, volatility)));
    price = TIME(engine.asian_call(N_MAX, Stock(stock_price, strike, time, risk_free_rate, volatility)));
    std::cout << "Mean: " << price << std::endl;
    // run_tester_naive_vs_antithetic(); 
    
    return 0;
}