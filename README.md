# CUDA Monte Carlo Option Pricing Engine

A high-performance C++/CUDA program for pricing financial derivatives using Monte Carlo simulations. This engine leverages GPU acceleration to simulate millions of paths in parallel, supporting various option types, variance reduction techniques, and multi-asset basket options.

## Features

### Supported Option Types
* **Vanilla:** European Call/Put.
* **Exotic:**
    * **Asian:** Average price options using daily time-stepping.
    * **Barrier:** Up-and-out/Down-and-out options with path monitoring.
    * **Lookback:** Fixed strike lookback options (min/max price path dependency).
    * **Digital:** All-or-nothing binary options.
* **Multi-Asset:**
    * **Small Baskets ($N \le 16$):** Exact correlation modeling using Cholesky Decomposition.
    * **Large Baskets ($N \le 500$):** High-dimensional correlation modeled via Principal Component Analysis (PCA) for factor reduction.

### Greeks Calculation
High-speed computation of first and second-order Greeks via finite difference methods on the GPU:
* **Delta** ($\Delta$), **Gamma** ($\Gamma$), and **Vega** ($\nu$).

### Optimization & Variance Reduction
* **Antithetic Variables:** Reduces estimator variance by simulating perfectly negatively correlated paths ($Z$ and $-Z$).
* **Quasi-Monte Carlo (Sobol):** Low-discrepancy sequences for $O(1/N)$ convergence (Beta).
* **Warp-Level Reductions:** High-efficiency summation using `__shfl_down_sync` to minimize shared memory overhead.
* **Philox RNG:** Counter-based random number generation for massive parallelism without state bottlenecks.

---

## 🏗 Project Structure

```text
├── include
│   ├── Eigen/        # Linear algebra for PCA (Big Baskets)
│   └── helpers.cuh   # CUDA error handling and utility macros
├── src
│   ├── engine.cu     # GPU Kernels and host implementations
│   ├── engine.cuh    # Class definitions and structures
│   ├── main.cu       # Entry point for testing
│   └── benchmark.cpp # Latency benchmarking
├── Makefile          # Build system
├── checker.py        # Validation script against Black-Scholes/Analytical solutions
└── naive_vs_antithetic.png # Convergence analysis plot
```
## 🔬 Implementation Highlights

### Efficient Parallel Reduction
To avoid the overhead of global memory atomics, the engine implements a multi-tier reduction strategy to aggregate simulation results efficiently:



* **Warp-Level:** Each warp (32 threads) performs a tree-based reduction using register shuffles (`__shfl_down_sync`). This avoids shared memory latency for the initial aggregation.
* **Block-Level:** Warp totals are stored in shared memory and reduced by the first warp.
* **Grid-Level:** A single `atomicAdd` per thread block updates the final payoff accumulator in global memory, minimizing contention.

### Dimensionality Reduction (PCA)
For large baskets (up to 500 assets), performing a full Cholesky decomposition and generating 500 correlated variables per path is computationally expensive and memory-intensive. 

The engine uses **Principal Component Analysis (PCA)** to project the correlation matrix into a lower-dimensional space:
* Generates only the top **8 principal factors**.
* Captures >95% of the total variance in typical market correlation matrices.
* Drastically increases simulation throughput by reducing the number of `curand_normal` calls and matrix-vector multiplications required per path.

## 📈 Convergence Analysis

### Naive vs. Antithetic Sampling
Variance reduction is critical for Monte Carlo efficiency. By utilizing antithetic variables, the engine significantly reduces the standard error of the price estimate.

![Convergence Plot](naive_vs_antithetic.png)

The plot above illustrates the RMSE (Root Mean Square Error) convergence. The Antithetic method typically achieves a significantly lower error margin than the Naive method for the same number of path simulations, resulting in faster "time-to-confidence" for pricing.

---

## 🛠 Prerequisites

* **CUDA Toolkit** (11.0 or higher recommended)
* **NVIDIA GPU** (Compute Capability 7.0+)
* **Eigen 3** (Used for PCA-based basket pricing)
* **C++17 Compiler**

---

## 💻 Usage

### Compilation
Build the project using the included Makefile:
```bash
make
```
