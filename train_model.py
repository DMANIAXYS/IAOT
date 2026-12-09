import os
import json
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
np.random.seed(42)


def generate_library_dataset(n_samples: int = 6000) -> pd.DataFrame:
    """Builds a balanced dataset covering nominal operation and four sensor fault modes."""
    data = []
    per_class = n_samples // 5

    # Class 0: Nominal operation (occupancy ratio, CO2, and Noise correlate)
    for _ in range(per_class):
        occ_ratio = np.random.uniform(0.0, 0.95)
        co2 = np.clip(int(350 + occ_ratio * 3500 + np.random.normal(0, 110)), 0, 4095)
        noise = np.clip(int(280 + occ_ratio * 3400 + np.random.normal(0, 130)), 0, 4095)
        data.append([round(occ_ratio, 4), co2, noise, 0])

    # Class 1: Door counter fault (undercounting or ghost-counting relative to room sensors)
    for idx in range(per_class):
        if idx % 2 == 0:
            true_occ = np.random.uniform(0.20, 0.95)
            door_occ = np.random.uniform(0.0, max(0.02, true_occ - 0.14))
        else:
            true_occ = np.random.uniform(0.0, 0.15)
            door_occ = np.random.uniform(true_occ + 0.15, 1.0)
        co2 = np.clip(int(350 + true_occ * 3500 + np.random.normal(0, 110)), 0, 4095)
        noise = np.clip(int(280 + true_occ * 3400 + np.random.normal(0, 130)), 0, 4095)
        data.append([round(door_occ, 4), co2, noise, 1])

    # Class 2: CO2 sensor fault (rail drop-out or drift spike)
    for idx in range(per_class):
        true_occ = np.random.uniform(0.10, 0.95)
        door_occ = float(np.clip(true_occ + np.random.uniform(-0.03, 0.03), 0.0, 1.0))
        noise = np.clip(int(280 + true_occ * 3400 + np.random.normal(0, 130)), 0, 4095)
        expected_co2 = int(350 + true_occ * 3500)

        if idx % 2 == 0 and expected_co2 >= 800:
            co2 = np.random.randint(0, max(120, expected_co2 - 550))
        else:
            co2 = np.random.randint(min(3900, expected_co2 + 550), 4096)
        data.append([round(door_occ, 4), co2, noise, 2])

    # Class 3: Noise sensor fault (dead microphone or electrical saturation)
    for idx in range(per_class):
        true_occ = np.random.uniform(0.10, 0.95)
        door_occ = float(np.clip(true_occ + np.random.uniform(-0.03, 0.03), 0.0, 1.0))
        co2 = np.clip(int(350 + true_occ * 3500 + np.random.normal(0, 110)), 0, 4095)
        expected_noise = int(280 + true_occ * 3400)

        if idx % 2 == 0 and expected_noise >= 720:
            noise = np.random.randint(0, max(120, expected_noise - 500))
        else:
            noise = np.random.randint(min(3900, expected_noise + 500), 4096)
        data.append([round(door_occ, 4), co2, noise, 3])

    # Class 4: Multi-sensor discrepancy
    for idx in range(per_class):
        door_occ = np.random.uniform(0.0, 0.95)
        if idx % 2 == 0:
            co2 = np.random.randint(2850, 4096)
            noise = np.random.randint(0, 420)
        else:
            co2 = np.random.randint(0, 420)
            noise = np.random.randint(2850, 4096)
        data.append([round(door_occ, 4), co2, noise, 4])

    df = pd.DataFrame(data, columns=["occ_ratio", "co2_raw", "noise_raw", "label"])
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


def softmax(z: np.ndarray) -> np.ndarray:
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def train_mlp(X_train: np.ndarray, y_train: np.ndarray, epochs: int = 450, lr: float = 0.045, batch_size: int = 64):
    """Trains a 3-layer MLP (3 -> 48 -> 24 -> 5) with ReLU activations and cross-entropy loss."""
    n_samples, in_dim = X_train.shape
    h1_dim, h2_dim, out_dim = 48, 24, 5

    W1 = np.random.randn(in_dim, h1_dim) * np.sqrt(2.0 / in_dim)
    b1 = np.zeros((1, h1_dim))
    W2 = np.random.randn(h1_dim, h2_dim) * np.sqrt(2.0 / h1_dim)
    b2 = np.zeros((1, h2_dim))
    W3 = np.random.randn(h2_dim, out_dim) * np.sqrt(2.0 / h2_dim)
    b3 = np.zeros((1, out_dim))

    Y_onehot = np.eye(out_dim)[y_train]

    for _ in range(epochs):
        perm = np.random.permutation(n_samples)
        X_shuf, Y_shuf = X_train[perm], Y_onehot[perm]

        for start in range(0, n_samples, batch_size):
            xb = X_shuf[start : start + batch_size]
            yb = Y_shuf[start : start + batch_size]
            m = xb.shape[0]

            z1 = xb @ W1 + b1
            a1 = np.maximum(0, z1)
            z2 = a1 @ W2 + b2
            a2 = np.maximum(0, z2)
            z3 = a2 @ W3 + b3
            probs = softmax(z3)

            dz3 = (probs - yb) / m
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
    df = generate_library_dataset(6000)
    X = np.column_stack([
        df["occ_ratio"].values,
        df["co2_raw"].values / 4095.0,
        df["noise_raw"].values / 4095.0,
    ])
    y = df["label"].values

    split = int(0.8 * len(df))
    weights = train_mlp(X[:split], y[:split], epochs=450, lr=0.045)

    a1 = np.maximum(0, X[split:] @ weights["W1"] + weights["b1"])
    a2 = np.maximum(0, a1 @ weights["W2"] + weights["b2"])
    preds = np.argmax(softmax(a2 @ weights["W3"] + weights["b3"]), axis=1)
    acc = np.mean(preds == y[split:]) * 100.0
    print(f"[INFO] 5-Class Fault NN Test Accuracy: {acc:.2f}%")

    serializable = {k: v.tolist() for k, v in weights.items()}
    serializable["feature_importance"] = np.mean(np.abs(weights["W1"]), axis=1).tolist()

    model_path = os.path.join(BASE_DIR, "library_ai_weights.json")
    with open(model_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f)
    print(f"[INFO] Saved model weights to {model_path}")