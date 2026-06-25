"""Black-Scholes option pricer with NumPy and PyTorch backends.

Both backends price European options and compute the standard Greeks.
The NumPy backend uses closed-form analytic formulas; the PyTorch backend
reuses the same formulas but obtains the Greeks via automatic differentiation,
so they stay correct even if you tweak the pricing expression.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

try:
    import torch
    _HAS_TORCH = True
except ImportError:  # torch is optional; numpy backend still works without it
    _HAS_TORCH = False


# ---------------------------------------------------------------------------
# NumPy backend (closed-form analytic Greeks)
# ---------------------------------------------------------------------------

def _norm_cdf(x):
    """Standard normal CDF, vectorized over numpy arrays."""
    return 0.5 * (1.0 + np_erf(x / np.sqrt(2.0)))


def np_erf(x):
    """Vectorized error function (numpy has no native erf)."""
    return np.vectorize(math.erf)(x)


def _norm_pdf(x):
    """Standard normal PDF."""
    return np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)


@dataclass
class Greeks:
    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float

    def __repr__(self) -> str:
        return (
            f"Greeks(price={self.price:.6f}, delta={self.delta:.6f}, "
            f"gamma={self.gamma:.6f}, vega={self.vega:.6f}, "
            f"theta={self.theta:.6f}, rho={self.rho:.6f})"
        )


def _d1_d2(S, K, T, r, sigma, q):
    sqrtT = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT
    return d1, d2


def bs_price_numpy(S, K, T, r, sigma, q=0.0, option="call"):
    """Black-Scholes price for a European option (NumPy).

    Parameters
    ----------
    S : spot price
    K : strike price
    T : time to maturity (years)
    r : risk-free rate (continuously compounded)
    sigma : volatility (annualized)
    q : continuous dividend yield (default 0)
    option : "call" or "put"

    Scalars or numpy arrays are accepted (broadcasting applies).
    """
    S, K, T, r, sigma, q = map(np.asarray, (S, K, T, r, sigma, q))
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    disc = np.exp(-r * T)
    div = np.exp(-q * T)
    if option == "call":
        price = S * div * _norm_cdf(d1) - K * disc * _norm_cdf(d2)
    elif option == "put":
        price = K * disc * _norm_cdf(-d2) - S * div * _norm_cdf(-d1)
    else:
        raise ValueError("option must be 'call' or 'put'")
    return price


def bs_greeks_numpy(S, K, T, r, sigma, q=0.0, option="call") -> Greeks:
    """Price + analytic Greeks (NumPy). Returns per-unit conventions:

    vega  : per 1.00 change in sigma (divide by 100 for per-1%-vol)
    theta : per year (divide by 365 for per-calendar-day)
    rho   : per 1.00 change in r (divide by 100 for per-1%-rate)
    """
    Sa, Ka, Ta, ra, sa, qa = map(np.asarray, (S, K, T, r, sigma, q), [float] * 6)
    d1, d2 = _d1_d2(Sa, Ka, Ta, ra, sa, qa)
    disc = np.exp(-ra * Ta)
    div = np.exp(-qa * Ta)
    pdf_d1 = _norm_pdf(d1)

    price = bs_price_numpy(S, K, T, r, sigma, q, option)
    gamma = div * pdf_d1 / (Sa * sa * np.sqrt(Ta))
    vega = Sa * div * pdf_d1 * np.sqrt(Ta)

    if option == "call":
        delta = div * _norm_cdf(d1)
        theta = (
            -Sa * div * pdf_d1 * sa / (2 * np.sqrt(Ta))
            - ra * Ka * disc * _norm_cdf(d2)
            + qa * Sa * div * _norm_cdf(d1)
        )
        rho = Ka * Ta * disc * _norm_cdf(d2)
    else:  # put
        delta = div * (_norm_cdf(d1) - 1.0)
        theta = (
            -Sa * div * pdf_d1 * sa / (2 * np.sqrt(Ta))
            + ra * Ka * disc * _norm_cdf(-d2)
            - qa * Sa * div * _norm_cdf(-d1)
        )
        rho = -Ka * Ta * disc * _norm_cdf(-d2)

    return Greeks(
        price=float(price),
        delta=float(delta),
        gamma=float(gamma),
        vega=float(vega),
        theta=float(theta),
        rho=float(rho),
    )


# ---------------------------------------------------------------------------
# PyTorch backend (Greeks via autograd)
# ---------------------------------------------------------------------------

def _require_torch():
    if not _HAS_TORCH:
        raise ImportError("PyTorch is not installed. `pip install torch` to use the torch backend.")


def bs_price_torch(S, K, T, r, sigma, q=0.0, option="call"):
    """Black-Scholes price (PyTorch). Accepts python floats or torch tensors.

    Differentiable w.r.t. any input tensor with requires_grad=True, which is
    how the Greeks below are computed.
    """
    _require_torch()
    S, K, T, r, sigma, q = (
        x if torch.is_tensor(x) else torch.tensor(float(x), dtype=torch.double)
        for x in (S, K, T, r, sigma, q)
    )
    sqrtT = torch.sqrt(T)
    d1 = (torch.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT
    normal = torch.distributions.Normal(0.0, 1.0)
    disc = torch.exp(-r * T)
    div = torch.exp(-q * T)
    if option == "call":
        return S * div * normal.cdf(d1) - K * disc * normal.cdf(d2)
    elif option == "put":
        return K * disc * normal.cdf(-d2) - S * div * normal.cdf(-d1)
    raise ValueError("option must be 'call' or 'put'")


def bs_greeks_torch(S, K, T, r, sigma, q=0.0, option="call") -> Greeks:
    """Price + Greeks via automatic differentiation (PyTorch).

    Greeks are derivatives of price w.r.t. S (delta), S twice (gamma),
    sigma (vega), T (theta = -dPrice/dT), and r (rho). Conventions match
    the NumPy backend.
    """
    _require_torch()
    S = torch.tensor(float(S), dtype=torch.double, requires_grad=True)
    K = torch.tensor(float(K), dtype=torch.double)
    T = torch.tensor(float(T), dtype=torch.double, requires_grad=True)
    r = torch.tensor(float(r), dtype=torch.double, requires_grad=True)
    sigma = torch.tensor(float(sigma), dtype=torch.double, requires_grad=True)
    q = torch.tensor(float(q), dtype=torch.double)

    price = bs_price_torch(S, K, T, r, sigma, q, option)

    # First-order derivatives. create_graph=True so we can differentiate delta
    # again to get gamma.
    delta, vega, theta_dT, rho = torch.autograd.grad(
        price, (S, sigma, T, r), create_graph=True
    )
    # Second derivative w.r.t S -> gamma.
    gamma = torch.autograd.grad(delta, S, retain_graph=True)[0]

    return Greeks(
        price=price.item(),
        delta=delta.item(),
        gamma=gamma.item(),
        vega=vega.item(),
        theta=-theta_dT.item(),  # theta is decay: -dPrice/dT
        rho=rho.item(),
    )


# ---------------------------------------------------------------------------
# Implied volatility (invert price -> sigma via Newton's method)
# ---------------------------------------------------------------------------

def implied_vol_numpy(
    target_price, S, K, T, r, q=0.0, option="call",
    sigma0=0.2, tol=1e-8, max_iter=100,
):
    """Implied volatility from an observed option price (NumPy / Newton).

    Uses analytic vega as the Newton derivative. Falls back gracefully if vega
    collapses (deep ITM/OTM) by nudging sigma. Returns NaN if the target is
    outside the no-arbitrage bounds.

    Scalars only (use the torch version for batches).
    """
    intrinsic = max(
        (S - K * math.exp(-r * T)) if option == "call" else (K * math.exp(-r * T) - S),
        0.0,
    )
    if target_price < intrinsic - tol or target_price < 0:
        return float("nan")

    sigma = sigma0
    for _ in range(max_iter):
        g = bs_greeks_numpy(S, K, T, r, sigma, q, option)
        diff = g.price - target_price
        if abs(diff) < tol:
            return sigma
        if g.vega < 1e-12:  # vega vanished; perturb and retry
            sigma = sigma + 0.1 if diff < 0 else max(sigma - 0.1, 1e-4)
            continue
        sigma = max(sigma - diff / g.vega, 1e-9)  # keep sigma positive
    return sigma  # best estimate after max_iter


def implied_vol_torch(
    target_price, S, K, T, r, q=0.0, option="call",
    sigma0=0.2, tol=1e-8, max_iter=100,
):
    """Vectorized implied vol over a batch (PyTorch / Newton).

    All of target_price, S, K, T, r, q may be scalars or 1-D tensors/arrays
    that broadcast together. vega is obtained by autograd, so no separate
    derivative formula is needed. Returns a tensor of implied vols.
    """
    _require_torch()

    def _t(x):
        return x if torch.is_tensor(x) else torch.as_tensor(np.asarray(x, dtype=float))

    target = _t(target_price)
    Sb, Kb, Tb, rb, qb = map(_t, (S, K, T, r, q))
    shape = torch.broadcast_shapes(target.shape, Sb.shape, Kb.shape, Tb.shape, rb.shape, qb.shape)
    sigma = torch.full(shape, float(sigma0), dtype=torch.double)

    for _ in range(max_iter):
        s = sigma.detach().requires_grad_(True)
        price = bs_price_torch(Sb, Kb, Tb, rb, s, qb, option)
        diff = price - target
        if torch.max(torch.abs(diff)) < tol:
            sigma = s.detach()
            break
        (vega,) = torch.autograd.grad(price.sum(), s)
        vega = torch.clamp(vega, min=1e-12)
        sigma = torch.clamp(s.detach() - diff.detach() / vega, min=1e-9)
    return sigma


# ---------------------------------------------------------------------------
# Batched pricing (CPU or GPU) for whole portfolios at once
# ---------------------------------------------------------------------------

def bs_price_batch_torch(S, K, T, r, sigma, q=0.0, option="call", device=None):
    """Price a batch of options in one shot (PyTorch, optionally on GPU).

    Each argument may be a scalar or array/tensor; they broadcast together.
    Pass device="cuda" to run on GPU. Returns a tensor of prices.
    """
    _require_torch()
    dev = torch.device(device) if device is not None else torch.device("cpu")

    def _t(x):
        return torch.as_tensor(np.asarray(x, dtype=float), dtype=torch.double, device=dev)

    return bs_price_torch(*(_t(x) for x in (S, K, T, r, sigma, q)), option=option)


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    S, K, T, r, sigma, q = 100.0, 105.0, 1.0, 0.05, 0.20, 0.0

    print(f"Parameters: S={S} K={K} T={T} r={r} sigma={sigma} q={q}\n")

    for opt in ("call", "put"):
        g_np = bs_greeks_numpy(S, K, T, r, sigma, q, opt)
        print(f"[NumPy ] {opt:>4}: {g_np}")
        if _HAS_TORCH:
            g_pt = bs_greeks_torch(S, K, T, r, sigma, q, opt)
            print(f"[Torch ] {opt:>4}: {g_pt}")
            diff = abs(g_np.price - g_pt.price)
            print(f"         price agreement (|np - torch|): {diff:.2e}")
        print()

    # Vectorized pricing over a grid of spots (NumPy backend).
    spots = np.linspace(80, 120, 5)
    calls = bs_price_numpy(spots, K, T, r, sigma, q, "call")
    print("Vectorized call prices over spots:")
    for s, c in zip(spots, calls):
        print(f"  S={s:6.1f} -> {c:.4f}")

    # Implied vol round-trip: price with a known sigma, recover it.
    print("\nImplied volatility round-trip (target sigma = 0.20):")
    price_obs = bs_price_numpy(S, K, T, r, 0.20, q, "call")
    iv_np = implied_vol_numpy(price_obs, S, K, T, r, q, "call")
    print(f"  [NumPy ] recovered sigma = {iv_np:.8f}")
    if _HAS_TORCH:
        # Batch of three observed call prices at sigma = 0.10, 0.20, 0.30.
        sigmas_true = np.array([0.10, 0.20, 0.30])
        prices_obs = bs_price_batch_torch(S, K, T, r, sigmas_true, q, "call")
        iv_pt = implied_vol_torch(prices_obs, S, K, T, r, q, "call")
        print(f"  [Torch ] true     = {sigmas_true}")
        print(f"  [Torch ] recovered= {iv_pt.numpy()}")

    # Batched pricing over a full grid of strikes x maturities at once.
    if _HAS_TORCH:
        strikes = np.array([90.0, 100.0, 110.0])[:, None]   # shape (3, 1)
        mats = np.array([0.25, 0.5, 1.0, 2.0])[None, :]     # shape (1, 4)
        grid = bs_price_batch_torch(S, strikes, mats, r, sigma, q, "call")
        print("\nBatched call-price surface (rows=strikes 90/100/110, cols=T 0.25/0.5/1/2):")
        print(np.round(grid.numpy(), 4))
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"  (computed on: {dev}; pass device='cuda' to bs_price_batch_torch for GPU)")
