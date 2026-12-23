"""Hybrid AI-NWP Multi-Model Forecast Blending System (demo on synthetic data).

Blends daily temperature forecasts from a physics-based NWP model and two AI models.
Run: python forecast_blending.py
"""
import numpy as np

MODELS = ["NWP", "AI-Model-A", "AI-Model-B"]


def make_data(days=730, seed=42):
    """Create synthetic observations and forecasts with different errors."""
    rng = np.random.default_rng(seed)
    t = np.arange(days)
    obs = 25 + 6 * np.sin(2 * np.pi * t / 365) + rng.normal(0, 2, days)
    forecasts = np.column_stack([
        obs + 1.2 + rng.normal(0, 1.5, days),         # NWP: warm bias
        obs - 0.8 + rng.normal(0, 1.3, days),         # AI A: cold bias
        0.9 * obs + 2.5 + rng.normal(0, 1.6, days),   # AI B: damped extremes
    ])
    return forecasts, obs


def rmse(pred, obs):
    return np.sqrt(np.mean((pred - obs) ** 2))


def inverse_mse_blend(train_x, train_y, test_x):
    """Remove each model's bias, then give accurate models more weight."""
    bias = (train_x - train_y[:, None]).mean(axis=0)
    mse = ((train_x - bias - train_y[:, None]) ** 2).mean(axis=0)
    weights = (1 / mse) / (1 / mse).sum()
    return (test_x - bias) @ weights, weights


def ridge_blend(train_x, train_y, test_x, alpha=1.0):
    """Learn the blend with ridge regression (intercept not penalised)."""
    x_mean, y_mean = train_x.mean(axis=0), train_y.mean()
    xc = train_x - x_mean
    coef = np.linalg.solve(xc.T @ xc + alpha * np.eye(xc.shape[1]),
                           xc.T @ (train_y - y_mean))
    return (test_x - x_mean) @ coef + y_mean


def main():
    x, y = make_data()
    split = int(0.7 * len(y))  # chronological split: train on past, test on future
    train_x, test_x, train_y, test_y = x[:split], x[split:], y[:split], y[split:]

    weighted, weights = inverse_mse_blend(train_x, train_y, test_x)
    results = {name: test_x[:, i] for i, name in enumerate(MODELS)}
    results["Simple average"] = test_x.mean(axis=1)
    results["Inverse-MSE blend"] = weighted
    results["Ridge ML blend"] = ridge_blend(train_x, train_y, test_x)

    print(f"{'Forecast':<20}RMSE (deg C)")
    for name, pred in results.items():
        print(f"{name:<20}{rmse(pred, test_y):.3f}")
    print("\nWeights:", ", ".join(f"{m}={w:.2f}" for m, w in zip(MODELS, weights)))


if __name__ == "__main__":
    main()
