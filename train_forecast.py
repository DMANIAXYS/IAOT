import os
import json
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
np.random.seed(2026)

CLOSED_DAYS = {4, 5}            # Friday and Saturday closed
OPEN_HOURS  = list(range(8, 20)) # 08:00 to 19:00
EXAM_MONTHS = {12, 1, 5, 6}     # End-of-semester revision and exam months


def true_library_occupancy_curve(month: int, weekday: int, hour: int) -> float:
    """Models hourly, weekly, and seasonal library occupancy ratios."""
    if weekday in CLOSED_DAYS or hour < 8 or hour > 19:
        return 0.0

    hourly_profile = {
        8: 0.16, 9: 0.34, 10: 0.54, 11: 0.64, 12: 0.50, 13: 0.62,
        14: 0.74, 15: 0.78, 16: 0.72, 17: 0.56, 18: 0.36, 19: 0.10,
    }[hour]

    day_multiplier = {
        6: 0.92,  # Sunday
        0: 1.04,  # Monday
        1: 1.08,  # Tuesday
        2: 1.05,  # Wednesday
        3: 0.86,  # Thursday
    }[weekday]

    month_multiplier = {
        1: 1.34, 2: 0.62, 3: 0.88, 4: 0.96, 5: 1.32, 6: 1.38,
        7: 0.28, 8: 0.24, 9: 0.68, 10: 0.90, 11: 1.02, 12: 1.30,
    }[month]

    evening_exam_boost = 0.12 if (month in EXAM_MONTHS and hour in {16, 17, 18}) else 0.0
    occ = hourly_profile * day_multiplier * month_multiplier + evening_exam_boost
    return float(np.clip(occ, 0.0, 0.98))


def encode_forecast_features(month: int, weekday: int, hour: int) -> np.ndarray:
    """Encodes cyclical hour/month features and academic exam flags."""
    is_closed = 1.0 if weekday in CLOSED_DAYS else 0.0
    is_exam = 1.0 if month in EXAM_MONTHS else 0.0
    h_norm = (hour - 8.0) / 11.0
    h_angle = 2.0 * np.pi * h_norm
    m_angle = 2.0 * np.pi * ((month - 1.0) / 12.0)

    return np.array(
        [
            h_norm, np.sin(h_angle), np.cos(h_angle),
            weekday / 6.0, is_closed,
            np.sin(m_angle), np.cos(m_angle), is_exam,
        ],
        dtype=np.float64,
    )


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def train_forecast_nn(X: np.ndarray, y: np.ndarray, epochs: int = 350, lr: float = 0.035, batch_size: int = 64):
    """Trains a regression MLP (8 -> 48 -> 24 -> 1) predicting normalized occupancy."""
    n_samples, in_dim = X.shape
    h1, h2 = 48, 24

    W1 = np.random.randn(in_dim, h1) * np.sqrt(2.0 / in_dim)
    b1 = np.zeros((1, h1))
    W2 = np.random.randn(h1, h2) * np.sqrt(2.0 / h1)
    b2 = np.zeros((1, h2))
    W3 = np.random.randn(h2, 1) * np.sqrt(2.0 / h2)
    b3 = np.zeros((1, 1))

    y_col = y.reshape(-1, 1)

    for _ in range(epochs):
        perm = np.random.permutation(n_samples)
        Xs, ys = X[perm], y_col[perm]
        for start in range(0, n_samples, batch_size):
            xb = Xs[start : start + batch_size]
            yb = ys[start : start + batch_size]
            m = xb.shape[0]

            z1 = xb @ W1 + b1
            a1 = np.maximum(0, z1)
            z2 = a1 @ W2 + b2
            a2 = np.maximum(0, z2)
            z3 = a2 @ W3 + b3
            pred = sigmoid(z3)

            dz3 = (2.0 * (pred - yb) * pred * (1.0 - pred)) / m
            dW3 = a2.T @ dz3
            db3 = np.sum(dz3, axis=0, keepdims=True)

            da2 = dz3 @ W3.T
            dz2 = da2 * (z2 > 0)
            dW2 = a1.T @ dz2
            db2 = np.sum(dz2, axis=0, keepdims=True)

            da1 = dz2 @ W2.T
            dz1 = da1 * (z1 > 0)
            dW1 = xb.T @ dz1
            db1 = np.sum(dz1, axis=0, keepdims=True)

            W3 -= lr * dW3
            b3 -= lr * db3
            W2 -= lr * dW2
            b2 -= lr * db2
            W1 -= lr * dW1
            b1 -= lr * db1

    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "W3": W3, "b3": b3}


if __name__ == "__main__":
    X_list, y_list = [], []
    for _ in range(12):
        for month in range(1, 13):
            for weekday in range(7):
                for hour in OPEN_HOURS:
                    base = true_library_occupancy_curve(month, weekday, hour)
                    noisy = 0.0 if weekday in CLOSED_DAYS else np.clip(base + np.random.normal(0, 0.035), 0.0, 1.0)
                    X_list.append(encode_forecast_features(month, weekday, hour))
                    y_list.append(noisy)

    X = np.array(X_list, dtype=np.float64)
    y = np.array(y_list, dtype=np.float64)

    split = int(0.8 * len(X))
    perm = np.random.permutation(len(X))
    X, y = X[perm], y[perm]

    weights = train_forecast_nn(X[:split], y[:split], epochs=350, lr=0.035)

    a1 = np.maximum(0, X[split:] @ weights["W1"] + weights["b1"])
    a2 = np.maximum(0, a1 @ weights["W2"] + weights["b2"])
    preds = sigmoid(a2 @ weights["W3"] + weights["b3"]).flatten()
    mae_pct = np.mean(np.abs(preds - y[split:])) * 100.0
    print(f"[INFO] Forecast NN Mean Absolute Error: +/-{mae_pct:.2f}% capacity")

    out_path = os.path.join(BASE_DIR, "library_forecast_weights.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({k: v.tolist() for k, v in weights.items()}, f)
    print(f"[INFO] Saved forecast weights to {out_path}")