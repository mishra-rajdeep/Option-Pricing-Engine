import math 
import numpy as np
from scipy.stats import norm
import pandas as pd
import matplotlib.pyplot as plt

S = 100
K = 100
T = 1
r = 0.05
sigma= 0.2

def black_scholes_option_price(S, K, T, r, sigma):
    d1 = (math.log(S/K) + (r + sigma**2/2)*T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    call_price = S * norm.cdf(d1) - K * math.exp(-r*T) * norm.cdf(d2)
    put_price = K * math.exp(-r*T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    return call_price

def asian_call_mc(S0=100.0,K=100.0,T=1.0,r=0.05,sigma=0.2,n_steps=252,n_paths=5_000_00):
    dt = T / n_steps
    Z = np.random.randn(n_paths, n_steps)
    drift = (r - 0.5 * sigma**2) * dt
    diffusion = sigma * np.sqrt(dt) * Z
    log_returns = drift + diffusion
    log_S = np.cumsum(log_returns, axis=1)
    S_paths = S0 * np.exp(log_S)
    A = np.mean(S_paths, axis=1)
    payoff = np.maximum(A - K, 0.0)
    price = np.exp(-r * T) * np.mean(payoff)
    stderr = np.exp(-r * T) * np.std(payoff) / np.sqrt(n_paths)
    return price, stderr

asian_call_price = print(asian_call_mc())
true_price = (black_scholes_option_price(S, K, T, r, sigma))
true_price = float(f"{true_price:.6g}")
print(true_price)

df = pd.read_csv("data.txt", sep=r'\s+', header=None, engine='python')
df.columns = ['Num_Simulations', 'Estimate_Naive', 'Estimate_antithetic']
df['Abs_Error_Naive'] = abs(df['Estimate_Naive'] - true_price)
df['Abs_Error_antithetic'] = abs(df['Estimate_antithetic'] - true_price)

WINDOW_SIZE = 10 
df['Smoothed_Error_Naive'] = df['Abs_Error_Naive'].rolling(window=WINDOW_SIZE, min_periods=1).mean()
df['Smoothed_Error_Antithetic'] = df['Abs_Error_antithetic'].rolling(window=WINDOW_SIZE, min_periods=1).mean()

plt.figure(figsize=(10, 6))
plt.scatter(df['Num_Simulations'], df['Abs_Error_Naive'], color='blue', label='Naive', zorder=5)
plt.scatter(df['Num_Simulations'], df['Abs_Error_antithetic'], color='green', label='Antithetic', zorder=5)
plt.plot(df['Num_Simulations'], df['Smoothed_Error_Naive'], color='red', label='Naive (Smoothed)', zorder=4)
plt.plot(df['Num_Simulations'], df['Smoothed_Error_Antithetic'], color='purple', label='Antithetic (Smoothed)', zorder=4)
plt.xscale('log') 
plt.yscale('log')
plt.xlabel('Number of Simulations ($N$)')
plt.ylabel(r'Absolute Error')
plt.title('Monte Carlo Absolute Error Convergence')
plt.grid(True, which="both", ls="--", alpha=0.6)
plt.legend()

plt.tight_layout()
# plt.show()

# plt.savefig("naive_vs_antithetic.png")