# Black-Scholes Option Pricer

A European option pricer with two interchangeable backends:

- **NumPy** — closed-form analytic price and Greeks (vectorized).
- **PyTorch** — same pricing formula, with Greeks computed via automatic
  differentiation, so they stay correct even if the pricing expression changes.

## Features

- European **call** and **put** pricing, with continuous dividend yield `q`.
- The five standard **Greeks**: delta, gamma, vega, theta, rho.
- **Implied volatility** solver (Newton's method) — scalar (NumPy) and batched (PyTorch).
- **Batched / GPU pricing** — price a whole portfolio or a strike × maturity
  surface in a single tensor op (`device="cuda"` for GPU).

## Install

```bash
pip install -r requirements.txt
```

PyTorch is optional — the NumPy backend works on its own. The torch backend
unlocks autograd Greeks, batched implied vol, and GPU pricing.

## Usage

```python
from black_scholes import bs_price_numpy, bs_greeks_numpy, bs_greeks_torch

# Single price
bs_price_numpy(S=100, K=105, T=1.0, r=0.05, sigma=0.20, option="call")  # 8.0214

# Full Greeks (either backend)
g = bs_greeks_torch(100, 105, 1.0, 0.05, 0.20, option="put")
print(g.delta, g.gamma, g.vega)

# Vectorized over an array of spots
import numpy as np
bs_price_numpy(np.linspace(80, 120, 5), 105, 1.0, 0.05, 0.20, option="call")
```

### Implied volatility & batched pricing

```python
from black_scholes import implied_vol_torch, bs_price_batch_torch
import numpy as np

# Implied vol for a batch of observed prices
ivs = implied_vol_torch(prices, S=100, K=105, T=1.0, r=0.05, option="call")

# Price a strike x maturity grid at once (broadcasting)
strikes = np.array([90., 100., 110.])[:, None]
mats    = np.array([0.25, 0.5, 1.0, 2.0])[None, :]
surface = bs_price_batch_torch(100, strikes, mats, 0.05, 0.20, option="call")  # (3, 4)
```

## Run the demo

```bash
python black_scholes.py
```

This prices a sample call and put with both backends (confirming they agree to
machine precision), runs an implied-vol round-trip, and prints a batched
price surface.

## Conventions

- `vega`, `rho` are per **1.00** (100%) change — divide by 100 for per-1%.
- `theta` is per **year** — divide by 365 for per-calendar-day.

## License

MIT
