"""Formal frozen nine-run TFT comparison. Run: python -B src/run_tft.py.

Uses the existing simulator and window definition without changing them. The only
additional information in A1 is the two same-cell A medians at the origin.
"""

import argparse
import json
import re
import time
from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
pd.set_option("future.infer_string", False)
import torch
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data.encoders import MultiNormalizer, NaNLabelEncoder, TorchNormalizer
from pytorch_forecasting.metrics import MultiLoss, RMSE
from sklearn.metrics import r2_score

from run_experiment import (ROOT, T, HISTORY, HORIZON, TARGETS, N_CELL,
                            simulate, splits)

SEEDS = (101, 227, 419)
ARMS = ("A0", "A1", "A1-shuffled")
RUN_DIR = ROOT / "outputs" / "tft"
RESULT_PATH = RUN_DIR / "metrics.json"
HIDDEN_SIZE = 32
HIDDEN_CONTINUOUS_SIZE = 16
ATTENTION_HEAD_SIZE = 4
LSTM_LAYERS = 1
DROPOUT = 0.10
LEARNING_RATE = 1e-3
BATCH_SIZE = 128
MAX_EPOCHS = 100
PATIENCE = 10


def source_data(seed):
    if seed == 101 and (ROOT / "data" / "basket.npz").exists():
        with np.load(ROOT / "data" / "basket.npz") as data:
            observed, cell, kind, static, reference = (
                data[k].copy() for k in ("observed", "cell", "kind", "static", "reference")
            )
    else:
        _, observed, cell, kind, static, reference = simulate(seed)
    assert observed.shape == (500, 32, 5)
    assert np.sum(kind == 0) == 200 and np.sum(kind == 1) == 300
    assert np.isnan(observed[kind == 0, :, 2:]).all()
    assert np.isnan(observed[kind == 1, :, :2]).all()
    return observed, cell, kind, static, reference


def window_frame(seed):
    observed, cell, kind, static, reference = source_data(seed)
    rng = np.random.default_rng(seed + 1)
    permutation = rng.permutation(N_CELL)
    wrong_map = np.empty(N_CELL, dtype=int)
    wrong_map[permutation] = np.roll(permutation, 1)
    assert np.all(wrong_map != np.arange(N_CELL))
    records = []
    meta = []
    window = 0
    for i in np.flatnonzero(kind == 1):
        c = int(cell[i])
        for origin in range(HISTORY - 1, T - HORIZON):
            correct = reference[c, origin].copy()
            shuffled = reference[wrong_map[c], origin].copy()
            # Both references are indexed ONLY at the forecast origin. There is
            # no reference lookup at origin+1 .. origin+HORIZON.
            assert np.allclose(correct, np.median(
                observed[(cell == c) & (kind == 0), origin, :2], axis=0))
            assert np.allclose(shuffled, np.median(
                observed[(cell == wrong_map[c]) & (kind == 0), origin, :2], axis=0))
            window_id = str(window)
            for k, actual_time in enumerate(range(origin - HISTORY + 1,
                                                   origin + HORIZON + 1)):
                values = observed[i, actual_time, 2:]
                records.append((window_id, k, c, i, origin, static[i, 0],
                                static[i, 1], origin / (T - 1),
                                correct[0], correct[1], shuffled[0], shuffled[1],
                                values[0], values[1], values[2]))
            meta.append((window_id, c, i, origin))
            window += 1
    assert window == 7500
    columns = ["window_id", "time_idx", "cell", "object", "origin", "cover",
               "barrier", "origin_time", "D_ref_origin", "J_ref_origin",
               "D_ref_shuffled", "J_ref_shuffled", *TARGETS]
    frame = pd.DataFrame.from_records(records, columns=columns)
    metadata = pd.DataFrame.from_records(meta, columns=["window_id", "cell", "object", "origin"])
    assert len(frame) == 7500 * (HISTORY + HORIZON)
    assert frame.groupby("window_id").size().eq(HISTORY + HORIZON).all()
    return frame, metadata


def arm_frame(frame, arm):
    static_reals = ["cover", "barrier", "origin_time"]
    if arm == "A1":
        static_reals += ["D_ref_origin", "J_ref_origin"]
    elif arm == "A1-shuffled":
        frame = frame.rename(columns={"D_ref_shuffled": "D_ref_origin",
                                      "J_ref_shuffled": "J_ref_origin"})
        frame = frame.loc[:, ~frame.columns.duplicated(keep="last")]
        static_reals += ["D_ref_origin", "J_ref_origin"]
    # A0 has no reference columns in the dataset at all.
    keep = ["window_id", "time_idx", "cell", "object", "origin", *static_reals, *TARGETS]
    return frame[keep].copy(), static_reals


def datasets(frame, arm, seed):
    df, static_reals = arm_frame(frame, arm)
    train_cells, val_cells, test_cells = splits(seed)
    assert len(set(train_cells) & set(val_cells)) == 0
    assert len(set(train_cells) & set(test_cells)) == 0
    assert len(set(val_cells) & set(test_cells)) == 0
    train_df = df[df.cell.isin(train_cells)].copy()
    val_df = df[df.cell.isin(val_cells)].copy()
    test_df = df[df.cell.isin(test_cells)].copy()
    # Window ids are mechanics only, never model covariates. Fitting this label
    # encoder to all possible ids prevents unseen groups collapsing together.
    group_encoder = NaNLabelEncoder(add_nan=False).fit(np.array([str(i) for i in range(7500)]))
    training = TimeSeriesDataSet(
        train_df, time_idx="time_idx", target=list(TARGETS), group_ids=["window_id"],
        max_encoder_length=HISTORY, min_encoder_length=HISTORY,
        max_prediction_length=HORIZON, min_prediction_length=HORIZON,
        static_reals=static_reals, time_varying_unknown_reals=list(TARGETS),
        target_normalizer=MultiNormalizer([
            TorchNormalizer(method="standard", center=True) for _ in TARGETS
        ]),
        categorical_encoders={"__group_id__window_id": group_encoder,
                              "window_id": NaNLabelEncoder(add_nan=False).fit(
                                  np.array([str(i) for i in range(7500)]))},
        add_relative_time_idx=False, add_target_scales=False,
        add_encoder_length=False, randomize_length=False,
    )
    val = TimeSeriesDataSet.from_dataset(training, val_df, stop_randomization=True)
    test = TimeSeriesDataSet.from_dataset(training, test_df, stop_randomization=True)
    assert len(training) == 4500 and len(val) == 1500 and len(test) == 1500
    assert not training.time_varying_known_reals
    assert training.time_varying_unknown_reals == list(TARGETS)
    for ds in (training, val, test):
        assert ds.max_encoder_length == HISTORY and ds.max_prediction_length == HORIZON
    return training, val, test, test_df


def raw_metrics(y, pred):
    y = np.asarray(y)
    pred = np.asarray(pred)
    assert y.shape == pred.shape and y.shape[1:] == (HORIZON, 3)
    return {
        "rmse": np.sqrt(np.mean((pred - y) ** 2, axis=(0, 1))).tolist(),
        "mae": np.mean(np.abs(pred - y), axis=(0, 1)).tolist(),
        "r2": [float(r2_score(y[:, :, j].ravel(), pred[:, :, j].ravel())) for j in range(3)],
        "horizon_rmse": np.sqrt(np.mean((pred - y) ** 2, axis=0)).tolist(),
    }


def collect_predictions(model, loader):
    # predict() returns values back-transformed by the train-fitted normalizers.
    output = model.predict(loader, mode="prediction", return_y=True,
                           return_index=True, trainer_kwargs={"accelerator": "gpu" if torch.cuda.is_available() else "cpu",
                                                              "devices": 1, "logger": False})
    pred = np.stack([tensor.detach().cpu().numpy() for tensor in output.output], axis=-1)
    truth = np.stack([tensor.detach().cpu().numpy() for tensor in output.y[0]], axis=-1)
    assert pred.shape == truth.shape
    ids = output.index["window_id"].astype(str).to_numpy()
    return ids, truth, pred


def run_one(frame, metadata, seed, arm, dry_run=False,
            dataset_builder=datasets, output_root=RUN_DIR):
    pl.seed_everything(seed, workers=True)
    torch.set_float32_matmul_precision("medium")
    training, val, test, test_df = dataset_builder(frame, arm, seed)
    train_loader = training.to_dataloader(train=True, batch_size=BATCH_SIZE, num_workers=0)
    val_loader = val.to_dataloader(train=False, batch_size=BATCH_SIZE, num_workers=0)
    test_loader = test.to_dataloader(train=False, batch_size=BATCH_SIZE, num_workers=0)
    model = TemporalFusionTransformer.from_dataset(
        training, hidden_size=HIDDEN_SIZE, hidden_continuous_size=HIDDEN_CONTINUOUS_SIZE,
        attention_head_size=ATTENTION_HEAD_SIZE, lstm_layers=LSTM_LAYERS,
        dropout=DROPOUT, learning_rate=LEARNING_RATE,
        loss=MultiLoss([RMSE() for _ in TARGETS]), output_size=[1, 1, 1],
        log_interval=-1, reduce_on_plateau_patience=1000,
    )
    if dry_run:
        batch = next(iter(train_loader))
        with torch.no_grad():
            out = model(batch[0])
        print("PREFLIGHT", arm, "samples", len(training), len(val), len(test),
              "prediction_shapes", [tuple(x.shape) for x in out.prediction])
        return None
    run_path = output_root / str(seed) / arm
    run_path.mkdir(parents=True, exist_ok=True)
    checkpoint = ModelCheckpoint(dirpath=run_path, monitor="val_loss", mode="min",
                                 save_top_k=1, filename="best-{epoch:02d}-{val_loss:.5f}")
    stopper = EarlyStopping(monitor="val_loss", mode="min", patience=PATIENCE)
    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1,
        max_epochs=MAX_EPOCHS, gradient_clip_val=0.5, callbacks=[checkpoint, stopper],
        logger=False, enable_progress_bar=False, enable_model_summary=False,
        deterministic="warn", enable_checkpointing=True,
    )
    start = time.perf_counter()
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    elapsed = time.perf_counter() - start
    best = TemporalFusionTransformer.load_from_checkpoint(checkpoint.best_model_path)
    ids, truth, pred = collect_predictions(best, test_loader)
    scores = raw_metrics(truth, pred)
    assert len(ids) == 1500
    assert len(np.unique(ids)) == 1500
    # Confirm predict(return_y=True) is on the original, not normalized, scale.
    expected = np.stack([
        test_df.loc[test_df.window_id == window_id]
        .sort_values("time_idx").loc[lambda x: x.time_idx >= HISTORY, list(TARGETS)]
        .to_numpy()
        for window_id in ids
    ])
    assert np.allclose(truth, expected, rtol=1e-5, atol=1e-5)
    cell_lookup = metadata.set_index("window_id")["cell"]
    cells = cell_lookup.loc[ids].to_numpy()
    per_cell = {}
    for c in np.unique(cells):
        mask = cells == c
        per_cell[str(c)] = float(np.sqrt(np.mean((pred[mask, :, 1] - truth[mask, :, 1]) ** 2)))
    scores.update({"per_cell_crebar": per_cell,
                   "best_epoch": int(re.search(r"best-epoch=(\d+)", checkpoint.best_model_path).group(1)),
                   "best_val_loss": float(checkpoint.best_model_score),
                   "training_seconds": float(elapsed),
                   "checkpoint": str(checkpoint.best_model_path)})
    print(f"DONE seed={seed} arm={arm} epoch={scores['best_epoch']} "
          f"val={scores['best_val_loss']:.4f} time={elapsed:.1f}s "
          f"Crebar_RMSE={scores['rmse'][1]:.5f}", flush=True)
    return scores


def read_results():
    if RESULT_PATH.exists():
        return json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    return {}


def save_results(results):
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        frame, metadata = window_frame(101)
        for arm in ARMS:
            run_one(frame, metadata, 101, arm, dry_run=True)
        return
    results = read_results()
    for seed in SEEDS:
        frame, metadata = window_frame(seed)
        for arm in ARMS:
            key = f"{seed}/{arm}"
            if key not in results:
                results[key] = run_one(frame, metadata, seed, arm)
                save_results(results)
    print("NINE_TFT_MODELS_COMPLETED", len(results), flush=True)


if __name__ == "__main__":
    main()
