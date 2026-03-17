"""
Train and compare:
1) Baseline LSTM forecaster
2) LSTM forecaster with temporal attention

Outputs:
- metrics CSV/JSON
- prediction CSV
- forecast and loss plots
- attention visualization
- short performance analysis report
"""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler


@dataclass
class ExperimentConfig:
    data_path: str
    datetime_col: str
    target_col: str
    lookback: int
    horizon: int
    train_ratio: float
    val_ratio: float
    lstm_units: int
    dropout: float
    learning_rate: float
    batch_size: int
    epochs: int
    seed: int
    plot_points: int
    attention_sample: int
    output_dir: str
    models_dir: str
    save_models: bool


def parse_args() -> ExperimentConfig:
    parser = argparse.ArgumentParser(
        description="Time series forecasting: LSTM vs LSTM + Attention"
    )
    parser.add_argument(
        "--data-path",
        default="data/processed_power_data.csv",
        help="Input CSV path.",
    )
    parser.add_argument(
        "--datetime-col",
        default="Datetime",
        help="Datetime column name.",
    )
    parser.add_argument(
        "--target-col",
        default="Global_active_power",
        help="Target value column name.",
    )
    parser.add_argument(
        "--lookback",
        type=int,
        default=48,
        help="Number of historical time steps per input sample.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=1,
        help="Forecast horizon. 1 = single-step prediction.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.70,
        help="Chronological train split ratio.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Chronological validation split ratio.",
    )
    parser.add_argument(
        "--lstm-units",
        type=int,
        default=64,
        help="Hidden units in LSTM layers.",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.10,
        help="Dropout inside LSTM layers.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
        help="Adam learning rate.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Batch size.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Max training epochs (early stopping enabled).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--plot-points",
        type=int,
        default=400,
        help="How many test points to show in forecast plot.",
    )
    parser.add_argument(
        "--attention-sample",
        type=int,
        default=-1,
        help="Test sample index for attention visualization; -1 means last sample.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/attention_experiment",
        help="Directory to write metrics/plots/report.",
    )
    parser.add_argument(
        "--models-dir",
        default="models",
        help="Directory to write trained model files.",
    )
    parser.add_argument(
        "--no-save-models",
        action="store_true",
        help="Disable model file saving.",
    )

    args = parser.parse_args()
    return ExperimentConfig(
        data_path=args.data_path,
        datetime_col=args.datetime_col,
        target_col=args.target_col,
        lookback=args.lookback,
        horizon=args.horizon,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        lstm_units=args.lstm_units,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        epochs=args.epochs,
        seed=args.seed,
        plot_points=args.plot_points,
        attention_sample=args.attention_sample,
        output_dir=args.output_dir,
        models_dir=args.models_dir,
        save_models=not args.no_save_models,
    )


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_series(
    data_path: str, datetime_col: str, target_col: str
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    df = pd.read_csv(data_path)
    if datetime_col not in df.columns:
        raise ValueError(f"Datetime column '{datetime_col}' not found in {data_path}.")
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in {data_path}.")

    df[datetime_col] = pd.to_datetime(df[datetime_col], errors="coerce")
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=[datetime_col, target_col]).sort_values(datetime_col).reset_index(
        drop=True
    )

    timestamps = df[datetime_col].to_numpy()
    values = df[target_col].to_numpy(dtype=np.float32)
    return df, timestamps, values


def split_boundaries(
    n: int, train_ratio: float, val_ratio: float
) -> Tuple[int, int, int]:
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1.")
    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be between 0 and 1.")
    if train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio + val_ratio must be < 1.")

    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    test_end = n
    return train_end, val_end, test_end


def build_windowed_splits(
    scaled_values: np.ndarray,
    lookback: int,
    horizon: int,
    train_end: int,
    val_end: int,
) -> Dict[str, np.ndarray]:
    X_train, y_train, idx_train = [], [], []
    X_val, y_val, idx_val = [], [], []
    X_test, y_test, idx_test = [], [], []

    total = len(scaled_values)
    for i in range(lookback, total - horizon + 1):
        x = scaled_values[i - lookback : i]
        y = scaled_values[i : i + horizon].reshape(-1)
        target_end = i + horizon - 1

        if target_end < train_end:
            X_train.append(x)
            y_train.append(y)
            idx_train.append(i)
        elif i >= train_end and target_end < val_end:
            X_val.append(x)
            y_val.append(y)
            idx_val.append(i)
        elif i >= val_end:
            X_test.append(x)
            y_test.append(y)
            idx_test.append(i)

    def _arr(items: list, shape_hint: Tuple[int, ...]) -> np.ndarray:
        if items:
            return np.asarray(items, dtype=np.float32)
        return np.empty(shape_hint, dtype=np.float32)

    return {
        "X_train": _arr(X_train, (0, lookback, 1)),
        "y_train": _arr(y_train, (0, horizon)),
        "idx_train": np.asarray(idx_train, dtype=np.int32),
        "X_val": _arr(X_val, (0, lookback, 1)),
        "y_val": _arr(y_val, (0, horizon)),
        "idx_val": np.asarray(idx_val, dtype=np.int32),
        "X_test": _arr(X_test, (0, lookback, 1)),
        "y_test": _arr(y_test, (0, horizon)),
        "idx_test": np.asarray(idx_test, dtype=np.int32),
    }


def inverse_transform_matrix(matrix: np.ndarray, scaler: MinMaxScaler) -> np.ndarray:
    original_shape = matrix.shape
    flat = matrix.reshape(-1, 1)
    inv = scaler.inverse_transform(flat)
    return inv.reshape(original_shape)


def build_baseline_lstm(cfg: ExperimentConfig) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(cfg.lookback, 1), name="input_sequence")
    x = tf.keras.layers.LSTM(
        cfg.lstm_units, dropout=cfg.dropout, name="baseline_lstm"
    )(inputs)
    x = tf.keras.layers.Dense(max(8, cfg.lstm_units // 2), activation="relu")(x)
    outputs = tf.keras.layers.Dense(cfg.horizon, name="forecast")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="baseline_lstm_model")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


def build_lstm_attention(
    cfg: ExperimentConfig,
) -> Tuple[tf.keras.Model, tf.keras.Model]:
    inputs = tf.keras.Input(shape=(cfg.lookback, 1), name="input_sequence")
    seq = tf.keras.layers.LSTM(
        cfg.lstm_units,
        return_sequences=True,
        dropout=cfg.dropout,
        name="encoder_lstm",
    )(inputs)
    query = tf.keras.layers.Lambda(
        lambda t: t[:, -1:, :], name="last_timestep_query"
    )(seq)

    attention_layer = tf.keras.layers.Attention(name="temporal_attention")
    context, attention_scores = attention_layer(
        [query, seq], return_attention_scores=True
    )

    context_vec = tf.keras.layers.Flatten(name="context_flatten")(context)
    query_vec = tf.keras.layers.Flatten(name="query_flatten")(query)
    combined = tf.keras.layers.Concatenate(name="query_context_concat")(
        [query_vec, context_vec]
    )
    x = tf.keras.layers.Dense(max(8, cfg.lstm_units // 2), activation="relu")(combined)
    outputs = tf.keras.layers.Dense(cfg.horizon, name="forecast")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="lstm_attention_model")
    attention_model = tf.keras.Model(
        inputs=inputs, outputs=attention_scores, name="attention_scores_model"
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model, attention_model


def train_model(
    model: tf.keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    batch_size: int,
    epochs: int,
) -> tf.keras.callbacks.History:
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=6, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5
        ),
    ]
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=2,
        callbacks=callbacks,
    )
    return history


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true_flat = y_true.reshape(-1)
    y_pred_flat = y_pred.reshape(-1)
    rmse = float(np.sqrt(mean_squared_error(y_true_flat, y_pred_flat)))
    mae = float(mean_absolute_error(y_true_flat, y_pred_flat))
    denom = np.where(np.abs(y_true_flat) < 1e-8, np.nan, np.abs(y_true_flat))
    mape = float(np.nanmean(np.abs((y_true_flat - y_pred_flat) / denom)) * 100.0)
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape}


def plot_loss_curves(
    baseline_history: tf.keras.callbacks.History,
    attention_history: tf.keras.callbacks.History,
    output_path: Path,
) -> None:
    plt.figure(figsize=(10, 5))
    plt.plot(baseline_history.history["loss"], label="Baseline Train Loss")
    plt.plot(baseline_history.history["val_loss"], label="Baseline Val Loss")
    plt.plot(attention_history.history["loss"], label="Attention Train Loss")
    plt.plot(attention_history.history["val_loss"], label="Attention Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_forecast(
    times: np.ndarray,
    actual: np.ndarray,
    baseline_pred: np.ndarray,
    attention_pred: np.ndarray,
    plot_points: int,
    output_path: Path,
) -> None:
    n = len(times)
    points = min(plot_points, n)
    start = max(0, n - points)

    plt.figure(figsize=(12, 5))
    plt.plot(times[start:], actual[start:], label="Actual", linewidth=1.6)
    plt.plot(times[start:], baseline_pred[start:], label="Baseline LSTM", linewidth=1.2)
    plt.plot(
        times[start:],
        attention_pred[start:],
        label="LSTM + Attention",
        linewidth=1.2,
    )
    plt.xlabel("Datetime")
    plt.ylabel("Global Active Power")
    plt.title("Forecast Comparison on Test Set")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_attention(
    history_values: np.ndarray,
    attention_weights: np.ndarray,
    output_path: Path,
) -> None:
    steps = np.arange(1, len(history_values) + 1)
    lags = np.arange(len(attention_weights), 0, -1)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=False)
    axes[0].plot(steps, history_values, color="#1f77b4")
    axes[0].set_title("Input History for Selected Forecast Sample")
    axes[0].set_xlabel("History Position (Oldest -> Latest)")
    axes[0].set_ylabel("Global Active Power")

    axes[1].bar(lags, attention_weights, color="#ff7f0e")
    axes[1].set_title("Attention Weight by Lag")
    axes[1].set_xlabel("Lag (1 = Most Recent)")
    axes[1].set_ylabel("Weight")
    axes[1].invert_xaxis()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    cfg = parse_args()
    set_seed(cfg.seed)

    output_dir = Path(cfg.output_dir)
    models_dir = Path(cfg.models_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    df, timestamps, values = load_series(
        cfg.data_path, cfg.datetime_col, cfg.target_col
    )
    n = len(values)
    train_end, val_end, test_end = split_boundaries(
        n, cfg.train_ratio, cfg.val_ratio
    )

    scaler = MinMaxScaler()
    scaler.fit(values[:train_end].reshape(-1, 1))
    scaled = scaler.transform(values.reshape(-1, 1)).astype(np.float32)

    splits = build_windowed_splits(
        scaled, cfg.lookback, cfg.horizon, train_end=train_end, val_end=val_end
    )
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]
    idx_test = splits["idx_test"]

    if len(X_train) == 0 or len(X_val) == 0 or len(X_test) == 0:
        raise ValueError(
            "Insufficient samples after windowing. "
            "Try smaller lookback/horizon or different split ratios."
        )

    baseline_model = build_baseline_lstm(cfg)
    baseline_history = train_model(
        baseline_model,
        X_train,
        y_train,
        X_val,
        y_val,
        batch_size=cfg.batch_size,
        epochs=cfg.epochs,
    )

    attention_model, attention_scores_model = build_lstm_attention(cfg)
    attention_history = train_model(
        attention_model,
        X_train,
        y_train,
        X_val,
        y_val,
        batch_size=cfg.batch_size,
        epochs=cfg.epochs,
    )

    if cfg.save_models:
        baseline_model.save(models_dir / "baseline_lstm.keras")
        attention_model.save(models_dir / "lstm_attention.keras")

    baseline_pred_scaled = baseline_model.predict(X_test, verbose=0)
    attention_pred_scaled = attention_model.predict(X_test, verbose=0)

    y_test_actual = inverse_transform_matrix(y_test, scaler)
    baseline_pred_actual = inverse_transform_matrix(baseline_pred_scaled, scaler)
    attention_pred_actual = inverse_transform_matrix(attention_pred_scaled, scaler)

    baseline_metrics = compute_metrics(y_test_actual, baseline_pred_actual)
    attention_metrics = compute_metrics(y_test_actual, attention_pred_actual)

    metrics_df = pd.DataFrame(
        [
            {"Model": "Baseline_LSTM", **baseline_metrics},
            {"Model": "LSTM_Attention", **attention_metrics},
        ]
    )
    metrics_df.to_csv(output_dir / "metrics_comparison.csv", index=False)

    with (output_dir / "metrics_comparison.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "config": asdict(cfg),
                "dataset_rows": int(n),
                "split_indices": {
                    "train_end": int(train_end),
                    "val_end": int(val_end),
                    "test_end": int(test_end),
                },
                "window_counts": {
                    "train": int(len(X_train)),
                    "val": int(len(X_val)),
                    "test": int(len(X_test)),
                },
                "baseline_metrics": baseline_metrics,
                "attention_metrics": attention_metrics,
            },
            f,
            indent=2,
        )

    test_times = pd.to_datetime(timestamps[idx_test])
    predictions_df = pd.DataFrame(
        {
            cfg.datetime_col: test_times,
            "Actual": y_test_actual[:, 0],
            "Baseline_LSTM_Pred": baseline_pred_actual[:, 0],
            "LSTM_Attention_Pred": attention_pred_actual[:, 0],
        }
    )
    predictions_df.to_csv(output_dir / "test_predictions.csv", index=False)

    plot_loss_curves(
        baseline_history=baseline_history,
        attention_history=attention_history,
        output_path=output_dir / "loss_curves.png",
    )
    plot_forecast(
        times=test_times.to_numpy(),
        actual=y_test_actual[:, 0],
        baseline_pred=baseline_pred_actual[:, 0],
        attention_pred=attention_pred_actual[:, 0],
        plot_points=cfg.plot_points,
        output_path=output_dir / "forecast_comparison.png",
    )

    sample_idx = cfg.attention_sample if cfg.attention_sample >= 0 else len(X_test) - 1
    sample_idx = min(max(sample_idx, 0), len(X_test) - 1)
    sample_global_start = int(idx_test[sample_idx])
    att_scores = attention_scores_model.predict(
        X_test[sample_idx : sample_idx + 1], verbose=0
    )[0, 0, :]
    history_scaled = X_test[sample_idx].reshape(-1, 1)
    history_actual = scaler.inverse_transform(history_scaled).reshape(-1)
    plot_attention(
        history_values=history_actual,
        attention_weights=att_scores,
        output_path=output_dir / "attention_weights.png",
    )

    lag_order = np.argsort(att_scores)[::-1]
    top_k = min(5, len(lag_order))
    top_lags = []
    for idx in lag_order[:top_k]:
        lag = cfg.lookback - idx
        weight = float(att_scores[idx])
        hist_time = pd.to_datetime(timestamps[sample_global_start - cfg.lookback + idx])
        top_lags.append({"lag": int(lag), "weight": weight, "history_time": str(hist_time)})

    rmse_improve = (
        (baseline_metrics["RMSE"] - attention_metrics["RMSE"])
        / baseline_metrics["RMSE"]
        * 100.0
    )
    mae_improve = (
        (baseline_metrics["MAE"] - attention_metrics["MAE"])
        / baseline_metrics["MAE"]
        * 100.0
    )
    mape_improve = (
        (baseline_metrics["MAPE"] - attention_metrics["MAPE"])
        / baseline_metrics["MAPE"]
        * 100.0
    )

    analysis_lines = [
        "# Performance Analysis",
        "",
        f"- Dataset: `{cfg.data_path}`",
        f"- Target: `{cfg.target_col}`",
        f"- Samples (rows): `{n}`",
        f"- Train/Val/Test split indices: `{train_end}/{val_end}/{test_end}`",
        f"- Window setup: lookback `{cfg.lookback}`, horizon `{cfg.horizon}`",
        f"- Window counts: train `{len(X_train)}`, val `{len(X_val)}`, test `{len(X_test)}`",
        "",
        "## Metrics",
        "",
        f"- Baseline LSTM: RMSE `{baseline_metrics['RMSE']:.6f}`, MAE `{baseline_metrics['MAE']:.6f}`, MAPE `{baseline_metrics['MAPE']:.3f}%`",
        f"- LSTM + Attention: RMSE `{attention_metrics['RMSE']:.6f}`, MAE `{attention_metrics['MAE']:.6f}`, MAPE `{attention_metrics['MAPE']:.3f}%`",
        "",
        "## Relative Change (Attention vs Baseline)",
        "",
        f"- RMSE improvement: `{rmse_improve:.2f}%`",
        f"- MAE improvement: `{mae_improve:.2f}%`",
        f"- MAPE improvement: `{mape_improve:.2f}%`",
        "",
        "## Attention Interpretability (Selected Sample)",
        "",
        f"- Selected test sample index: `{sample_idx}`",
        f"- Forecast timestamp (first horizon step): `{pd.to_datetime(timestamps[sample_global_start])}`",
        "- Top attended lags (1 = most recent):",
    ]
    for item in top_lags:
        analysis_lines.append(
            f"  - Lag `{item['lag']}` with weight `{item['weight']:.6f}` (history time `{item['history_time']}`)"
        )

    (output_dir / "performance_analysis.md").write_text(
        "\n".join(analysis_lines), encoding="utf-8"
    )

    summary = {
        "baseline_metrics": baseline_metrics,
        "attention_metrics": attention_metrics,
        "improvement_percent": {
            "RMSE": rmse_improve,
            "MAE": mae_improve,
            "MAPE": mape_improve,
        },
    }
    print(json.dumps(summary, indent=2))
    print(f"Saved outputs to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
