# Optimal Delivery Hell: Dynamic Buffer and Surge Pricing Strategies Under Stochastic Food Delivery Delays

[![DOI](https://doi.org/10.5281/zenodo.25081172)](https://doi.org/10.5281/zenodo.25081172)
[![License: CC BY 4.0](https://shields.io)](https://creativecommons.org)

A Monte Carlo simulation framework evaluating how food delivery platforms can escape **Optimal Delivery Hell**—balancing late-delivery penalties against customer cancellation elasticity under stochastic traffic noise and weather shocks.

![Net Profit Across Storm Probabilities by Pricing & Buffer Policy](profit_comparison.png)

## Overview

Raw machine learning ETA predictions fail in live delivery logistics because standard regression models predict the *mean* historical travel time. Under real-world traffic noise and sudden rainstorms, promising unbuffered point estimates causes frequent late deliveries and steep asymmetric penalties (`-₹100` per late order vs. `+₹60` per on-time order). Conversely, overreacting with extreme buffer times and steep surge fees drives customer cancellations to `100%`.

This repository contains the baseline ETA regression model, stochastic Monte Carlo simulation, and policy benchmarks from the paper:

1. **Naive App:** Trusts raw ML point predictions (`Buffer = 0 min`, `Surge = ₹0`).
2. **Hyper-Reactive App:** Panics whenever rain risk `p_shock > 0` (`Buffer = +30 min`, `Surge = ₹100`).
3. **Smart Dynamic App:** Scales buffer linearly (`B = floor(12 + 45 * p_shock)`) and applies a restrained `₹25` surge fee only when `p_shock >= 0.15`.

## Key Results

Across storm probabilities ranging from `0%` to `30%`, calibrated dynamic buffers paired with restrained surge pricing consistently outperform static and hyper-reactive strategies:

| Storm Probability (`p_shock`) | Naive App Profit (INR) | Hyper-Reactive Profit (INR) | Smart Dynamic Profit (INR) |
| :--- | :---: | :---: | :---: |
| **0% (Clear)** | `-131,640` | `-131,640` | **`300,100`** |
| **5%** | `-158,680` | `0` | **`273,360`** |
| **10%** | `-183,320` | `0` | **`249,120`** |
| **15%** | `-211,480` | `0` | **`242,550`** |
| **20%** | `-239,000` | `0` | **`224,560`** |
| **25%** | `-265,240` | `0` | **`209,300`** |
| **30%** | `-290,200` | `0` | **`203,205`** |

## Methodology

- **Baseline ETA Model:** Trains a Multiple Linear Regression model (`R² = 0.40`) on clear-weather trips (`<= 30 km`) from the Kaggle Food Delivery Dataset using Haversine distance, traffic density score, rider age, rider ratings, and batch size (`multiple_deliveries`).
- **Stochastic Delay Simulation:** Models actual delivery time as $T_{\text{actual}} = \hat{T}_{\text{base}} + \epsilon + J \cdot S$, combining everyday residual noise $\epsilon \sim \mathcal{N}(0, \sigma_{\text{res}}^2)$ with Bernoulli storm shocks $J \sim \text{Bernoulli}(p_{\text{shock}})$ and jump delays $S \sim \mathcal{N}(18.0, 5.0^2)$.
- **Customer Cancellation Model:** Models abandonment probability as $P_{\text{cancel}} = \min(0.015B + 0.008F, 1.0)$ as a function of promised buffer minutes $B$ and surge fee $F$ (INR).

## Getting Started

### Prerequisites

Install Python 3.8+ and the required dependencies:

```bash
pip install kagglehub numpy pandas scikit-learn matplotlib
```

### Running the Simulation

1. Clone the repository:
   ```bash
   git clone https://github.com
   cd Market-Simulation
   ```

2. Run the simulation script (automatically downloads the Kaggle dataset via `kagglehub` and prints sensitivity tables and policy benchmarks):
   ```bash
   python main.py
   ```

## How to Cite

If you use this code or research in your work, please cite the Zenodo archive:

> Banerjee, K. (2026). *Optimal Delivery Hell: Dynamic Buffer and Surge Pricing Strategies Under Stochastic Food Delivery Delays* (Version v1.0). Zenodo. https://doi.org

### BibTeX
```bibtex
@misc{banerjee_2026_25081172,
  author       = {Banerjee, Karam},
  title        = {Optimal Delivery Hell: Dynamic Buffer and Surge Pricing Strategies Under Stochastic Food Delivery Delays},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {v1.0},
  doi          = {10.5281/zenodo.25081172},
  url          = {https://doi.org}
}
```

## License

This project is licensed under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org) license.

