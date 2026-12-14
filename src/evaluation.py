import numpy as np
import pandas as pd


def forecast_metrics(series, col):
    y = series.actual.to_numpy()
    pred = series[col].to_numpy()
    error = np.abs(y - pred)
    denom = np.abs(y) + np.abs(pred)
    ratio = np.divide(2 * error, denom, out=np.zeros_like(error), where=denom > 0)
    w = series.weight.abs().to_numpy()
    return dict(
        MAE=error.mean(),
        RMSE=np.sqrt(np.mean(error**2)),
        sMAPE_ratio=ratio.mean(),
        abs_weighted_sMAPE=np.average(ratio, weights=w) if w.sum() else None,
        MAE_train_z=np.mean(error / series.scale),
        RMSE_train_z=np.sqrt(np.mean((error / series.scale) ** 2)),
        n=len(y),
    )


def rolling_forecast(
    model,
    groups,
    times,
    features,
    target,
    weight,
    horizon,
    period,
    origins,
    means,
    scales,
    level_scales,
    target_mode,
    splits,
):
    records = []
    for part, lo, hi in splits:
        starts = np.linspace(
            lo, hi - horizon, min(origins, (hi - lo) // horizon), dtype=int
        )
        assert len(starts) > 0 and np.all(np.diff(starts) >= horizon)
        for i in starts:
            windows = []
            for station, series in groups.items():
                window = series.iloc[i - max(32, horizon) : i][features].copy()
                window["station"] = station
                windows.append(window)
            history = (
                pd.concat(windows)
                .reset_index()
                .set_index(["station", "date"])
                .sort_index()
            )
            pred = model.predict(history).prediction
            for station, series in groups.items():
                future = times[i : i + horizon]
                assert (pred.loc[station].index == future).all(), (
                    pred.loc[station].index,
                    future,
                )
                forecast_values = (
                    pred.loc[station].to_numpy() * scales[station] + means[station]
                )
                if target_mode.startswith("delta"):
                    forecast_values = series[target].iloc[i - 1] + np.cumsum(
                        forecast_values
                    )
                for h, stamp in enumerate(future):
                    records.append(
                        (
                            part,
                            station,
                            times[i - 1],
                            stamp,
                            h + 1,
                            series.at[stamp, target],
                            series.at[stamp, weight],
                            forecast_values[h],
                            series[target].iloc[i - 1],
                            series[target].iloc[i + (h % period) - period],
                            level_scales[station],
                        )
                    )
    data = pd.DataFrame(
        records,
        columns=[
            "split",
            "station",
            "origin",
            "timestamp",
            "h",
            "actual",
            "weight",
            "T2f",
            "Persistence",
            "SeasonalNaive",
            "scale",
        ],
    )
    assert np.isfinite(data.select_dtypes("number")).all().all()
    return data


def save_results(data, out):
    val = data[data.split == "val"]
    alpha = min(
        np.linspace(0, 1, 21),
        key=lambda a: np.abs(
            val.actual - (a * val.T2f + (1 - a) * val.Persistence)
        ).mean(),
    )
    data["Calibrated"] = alpha * data.T2f + (1 - alpha) * data.Persistence
    result = []
    for part, series in data.groupby("split"):
        for method in ["T2f", "Persistence", "SeasonalNaive", "Calibrated"]:
            result.append(
                dict(split=part, model=method, **forecast_metrics(series, method))
            )
    out.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(result)
    metrics.to_csv(out / "metrics.csv", index=False)
    data.to_csv(out / "predictions.csv", index=False)
    return float(alpha)


# Evaluation of the saved six-model ensemble (does not retrain T2f).
ENSEMBLE_MEMBERS = (
    "last", "daily", "weekly", "nlinear", "dlinear", "ridge_calendar"
)


def ensemble_metrics(actual, prediction):
    actual = np.asarray(actual, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if actual.shape != prediction.shape or not np.isfinite(prediction).all():
        raise ValueError("Prediction and target must have the same finite shape")
    error = np.abs(actual - prediction)
    denom = np.abs(actual) + np.abs(prediction)
    smape = np.divide(2 * error, denom, out=np.zeros_like(error), where=denom > 0)
    return {
        "MAE": float(error.mean()),
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "sMAPE_percent": float(100 * smape.mean()),
    }


def explain_saved_stacking(folder, repeats=30, seed=42, pruning_limit=1e-12):
    """Recalculate Shapley, window-level PFI and pruning from saved test forecasts.

    This is an explanation of an already fitted Stacking model; weights are not
    learned or adjusted using the test labels.
    """
    import json
    from pathlib import Path

    folder = Path(folder)
    info = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
    weights = np.array([info["weights"][key] for key in ENSEMBLE_MEMBERS], dtype=float)
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1, atol=1e-9):
        raise ValueError("Stacking weights must be nonnegative and sum to 1")
    with np.load(folder / "forecasts.npz", allow_pickle=False) as archive:
        predictions = np.stack(
            [archive[key] for key in ENSEMBLE_MEMBERS], axis=-1
        ).astype(np.float64)
        actual = archive["actual"].astype(np.float64)
        station = archive["series"]
        origins = archive["origin"]
        saved = archive["stacked"].astype(np.float64)

    full = predictions @ weights
    max_reconstruction_error = float(np.max(np.abs(saved - full)))
    if max_reconstruction_error > 5e-6:
        raise AssertionError("Saved predictions do not match fixed Stacking weights")

    reference = predictions[:, :, 0]
    shapley = (predictions - reference[:, :, None]) * weights
    np.testing.assert_allclose(reference + shapley.sum(axis=-1), full, atol=1e-12)

    baseline_mae = ensemble_metrics(actual, full)["MAE"]
    groups = [np.flatnonzero(station == name) for name in np.unique(station)]
    importance = []
    for i, name in enumerate(ENSEMBLE_MEMBERS):
        rng = np.random.default_rng(seed)  # Same stream for each member.
        effects = []
        for _ in range(repeats):
            shifted = predictions[:, :, i].copy()
            for group in groups:
                if len(group) > 1:
                    offset = int(rng.integers(1, len(group)))
                    shifted[group] = np.roll(shifted[group], offset, axis=0)
            changed = full + weights[i] * (shifted - predictions[:, :, i])
            effects.append(ensemble_metrics(actual, changed)["MAE"] - baseline_mae)
        importance.append((np.mean(effects), np.std(effects, ddof=1) if repeats > 1 else 0))

    keep = weights > pruning_limit
    if not keep.any():
        raise ValueError("No Stacking members remain after pruning")
    reduced = predictions[:, :, keep] @ (weights[keep] / weights[keep].sum())
    difference = float(np.max(np.abs(full - reduced)))
    table = pd.DataFrame({
        "member": ENSEMBLE_MEMBERS,
        "weight_percent": weights * 100,
        "mean_abs_shapley": np.abs(shapley).mean(axis=(0, 1)),
        "PFI_delta_MAE": [value[0] for value in importance],
        "PFI_sd": [value[1] for value in importance],
        "kept": keep,
    })
    scores = pd.DataFrame([
        {"ensemble": "full", "members": len(weights), **ensemble_metrics(actual, full)},
        {"ensemble": "pruned", "members": int(keep.sum()), **ensemble_metrics(actual, reduced)},
    ])
    example = pd.DataFrame({
        "member": ENSEMBLE_MEMBERS,
        "forecast": predictions[0, -1, :],
        "weight_percent": weights * 100,
        "shapley": shapley[0, -1, :],
    })
    summary = {
        "station": str(station[0]),
        "origin": str(origins[0]),
        "reference": float(reference[0, -1]),
        "actual": float(actual[0, -1]),
        "forecast": float(full[0, -1]),
        "points": int(actual.size),
        "windows": int(len(actual)),
        "max_reconstruction_error": max_reconstruction_error,
        "max_pruning_difference": difference,
    }
    return table, scores, example, summary
