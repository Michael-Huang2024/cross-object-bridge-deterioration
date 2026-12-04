"""Frozen static-configuration replacement and TFT confirmation.

Run: python -B src/run_configuration_confirmation.py

The environment class is constant because the previous baseline contained no
exposure descriptor, and strict no-new-information preservation was requested.
MaterialClass is a coarse deterministic replacement for the old barrier input.
The simulator, targets, masks, reference, splits, and TFT hyperparameters stay
identical to the formal TFT experiment.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.data.encoders import MultiNormalizer, NaNLabelEncoder, TorchNormalizer

import run_tft as original
from run_experiment import ROOT, HISTORY, HORIZON, TARGETS, splits

STAGE1_SEEDS = (101, 227, 419)
CONFIRM_SEEDS = (613, 827, 1031, 1217, 1459)
ARMS = original.ARMS
OUT = ROOT / "outputs" / "configuration_confirmation"
RESULTS = OUT / "metrics.json"
SNAPSHOT = OUT / "frozen_snapshot.json"
MATERIAL_BINS = (0.94, 1.06)  # fixed thirds of old barrier range [0.82, 1.18]


def configured_frame(seed):
    frame, metadata = original.window_frame(seed)
    frame["EnvironmentClass"] = 0.0  # common nominal chloride-exposed class
    frame["CoverThickness"] = frame["cover"]
    frame["MaterialClass"] = np.searchsorted(MATERIAL_BINS,
                                               frame["barrier"].to_numpy(),
                                               side="right").astype(float)
    assert frame.EnvironmentClass.eq(0).all()
    assert np.array_equal(frame.CoverThickness.to_numpy(), frame.cover.to_numpy())
    assert np.array_equal(frame.MaterialClass.to_numpy(),
                          np.searchsorted(MATERIAL_BINS, frame.barrier.to_numpy(),
                                          side="right").astype(float))
    return frame, metadata


def configured_arm_frame(frame, arm):
    static_reals = ["EnvironmentClass", "CoverThickness", "MaterialClass",
                    "origin_time"]
    if arm == "A1":
        static_reals += ["D_ref_origin", "J_ref_origin"]
    elif arm == "A1-shuffled":
        frame = frame.rename(columns={"D_ref_shuffled": "D_ref_origin",
                                      "J_ref_shuffled": "J_ref_origin"})
        frame = frame.loc[:, ~frame.columns.duplicated(keep="last")]
        static_reals += ["D_ref_origin", "J_ref_origin"]
    keep = ["window_id", "time_idx", "cell", "object", "origin", *static_reals,
            *TARGETS]
    df = frame[keep].copy()
    assert "cover" not in df and "barrier" not in df
    return df, static_reals


def configured_datasets(frame, arm, seed):
    df, static_reals = configured_arm_frame(frame, arm)
    train_cells, val_cells, test_cells = splits(seed)
    assert not (set(train_cells) & set(val_cells))
    assert not (set(train_cells) & set(test_cells))
    assert not (set(val_cells) & set(test_cells))
    train_df = df[df.cell.isin(train_cells)].copy()
    val_df = df[df.cell.isin(val_cells)].copy()
    test_df = df[df.cell.isin(test_cells)].copy()
    all_window_ids = np.array([str(i) for i in range(7500)])
    training = TimeSeriesDataSet(
        train_df, time_idx="time_idx", target=list(TARGETS), group_ids=["window_id"],
        max_encoder_length=HISTORY, min_encoder_length=HISTORY,
        max_prediction_length=HORIZON, min_prediction_length=HORIZON,
        static_reals=static_reals, time_varying_unknown_reals=list(TARGETS),
        target_normalizer=MultiNormalizer([
            TorchNormalizer(method="standard", center=True) for _ in TARGETS
        ]),
        categorical_encoders={
            "__group_id__window_id": NaNLabelEncoder(add_nan=False).fit(all_window_ids),
            "window_id": NaNLabelEncoder(add_nan=False).fit(all_window_ids),
        },
        add_relative_time_idx=False, add_target_scales=False,
        add_encoder_length=False, randomize_length=False,
    )
    val = TimeSeriesDataSet.from_dataset(training, val_df, stop_randomization=True)
    test = TimeSeriesDataSet.from_dataset(training, test_df, stop_randomization=True)
    assert (len(training), len(val), len(test)) == (4500, 1500, 1500)
    assert not training.time_varying_known_reals
    assert training.time_varying_unknown_reals == list(TARGETS)
    return training, val, test, test_df


def improvement(data, seed, arm, target=1):
    a0 = data[f"{seed}/A0"]["rmse"][target]
    other = data[f"{seed}/{arm}"]["rmse"][target]
    return 100 * (a0 - other) / a0


def stage1_preserved(data):
    correct = np.array([improvement(data, s, "A1") for s in STAGE1_SEEDS])
    shuffled = np.array([improvement(data, s, "A1-shuffled") for s in STAGE1_SEEDS])
    return bool(np.all(correct > 0) and np.all(correct > shuffled)
                and np.mean(correct) > 0)


def scientific_snapshot():
    config = {
        "configuration": {
            "EnvironmentClass": "constant 0: broad chloride-exposed domain",
            "CoverThickness": "exact old cover",
            "MaterialClass": "searchsorted(old barrier, [0.94, 1.06], right)",
            "old_barrier_exposed": False,
            "time_variable": "origin_time = origin / 31",
        },
        "stage1_seeds": STAGE1_SEEDS,
        "confirmatory_seeds": CONFIRM_SEEDS,
        "model": {
            "hidden_size": original.HIDDEN_SIZE,
            "hidden_continuous_size": original.HIDDEN_CONTINUOUS_SIZE,
            "attention_head_size": original.ATTENTION_HEAD_SIZE,
            "lstm_layers": original.LSTM_LAYERS,
            "dropout": original.DROPOUT,
            "learning_rate": original.LEARNING_RATE,
            "batch_size": original.BATCH_SIZE,
            "max_epochs": original.MAX_EPOCHS,
            "patience": original.PATIENCE,
        },
        "source_sha256": {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in ("src/run_experiment.py", "src/run_tft.py",
                         "src/run_configuration_confirmation.py")
        },
    }
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    return {"sha256": hashlib.sha256(encoded).hexdigest(), "configuration": config}


def load_results():
    if RESULTS.exists():
        return json.loads(RESULTS.read_text(encoding="utf-8"))
    return {}


def save_results(data):
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(data, indent=2), encoding="utf-8")


def run_stage(seeds, data, snapshot=None):
    for seed in seeds:
        if snapshot is not None:
            assert scientific_snapshot()["sha256"] == snapshot["sha256"]
        frame, metadata = configured_frame(seed)
        for arm in ARMS:
            key = f"{seed}/{arm}"
            if key not in data:
                data[key] = original.run_one(
                    frame, metadata, seed, arm,
                    dataset_builder=configured_datasets, output_root=OUT / "checkpoints"
                )
                save_results(data)
    return data


def main():
    data = load_results()
    run_stage(STAGE1_SEEDS, data)
    preserved = stage1_preserved(data)
    print("CONFIGURATION_MECHANISM_PRESERVED:", "YES" if preserved else "NO", flush=True)
    # Stage 1 is reported before any confirmatory seed is run.
    from report_configuration_confirmation import write_report
    write_report(data, snapshot=None)
    if not preserved:
        return
    current = scientific_snapshot()
    if SNAPSHOT.exists():
        snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        assert snapshot["sha256"] == current["sha256"]
    else:
        SNAPSHOT.write_text(json.dumps(current, indent=2), encoding="utf-8")
        snapshot = current
    print("FROZEN_CONFIGURATION_SHA256:", snapshot["sha256"], flush=True)
    run_stage(CONFIRM_SEEDS, data, snapshot)
    write_report(data, snapshot=snapshot)
    print("CONFIRMATORY_TFT_MODELS_COMPLETED:", len(data), flush=True)


if __name__ == "__main__":
    main()
