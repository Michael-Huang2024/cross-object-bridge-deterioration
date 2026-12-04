"""Frozen reverse Big-Basket signal check and optional TFT experiment."""

import argparse
import json
import re
import time

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
import numpy as np
import pandas as pd
pd.set_option("future.infer_string", False)
import torch
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data.encoders import MultiNormalizer, NaNLabelEncoder, TorchNormalizer
from pytorch_forecasting.metrics import MultiLoss, RMSE
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import run_tft as frozen
from run_experiment import ROOT, T, HISTORY, HORIZON, N_CELL, simulate, splits
from run_configuration_confirmation import MATERIAL_BINS

SEEDS = (101, 227, 419)
ARMS = ("R0", "R1", "R1-shuffled")
TARGETS = ("Deff", "Jcl")
OUT = ROOT / "outputs" / "reverse"
FAST_PATH = OUT / "fast_metrics.json"
TFT_PATH = OUT / "tft_metrics.json"


def source(seed):
    _, observed, cell, kind, static, _ = simulate(seed)
    assert observed.shape == (500, 32, 5)
    assert np.sum(kind == 0) == 200 and np.sum(kind == 1) == 300
    assert np.isnan(observed[kind == 0, :, 2:]).all()
    assert np.isnan(observed[kind == 1, :, :2]).all()
    ref = np.stack([np.median(observed[(cell == c) & (kind == 1), :, 2:], axis=0)
                    for c in range(N_CELL)])
    rng = np.random.default_rng(seed + 1)
    permutation = rng.permutation(N_CELL)
    wrong = np.empty(N_CELL, dtype=int)
    wrong[permutation] = np.roll(permutation, 1)
    assert np.all(wrong != np.arange(N_CELL))
    return observed, cell, kind, static, ref, wrong


def configured(static_row):
    cover, barrier = static_row
    return np.array([0.0, cover,
                     float(np.searchsorted(MATERIAL_BINS, barrier, side="right"))])


def fast_data(seed):
    observed, cell, kind, static, ref, wrong = source(seed)
    own, correct, shuffled, target, groups = [], [], [], [], []
    for i in np.flatnonzero(kind == 0):
        c = cell[i]
        for origin in range(HISTORY - 1, T - HORIZON):
            own.append(np.r_[observed[i, origin - HISTORY + 1:origin + 1, :2].ravel(),
                             configured(static[i]), origin / (T - 1)])
            correct.append(ref[c, origin])
            shuffled.append(ref[wrong[c], origin])
            target.append(observed[i, origin + HORIZON, :2])
            groups.append(c)
    own, correct, shuffled = map(np.asarray, (own, correct, shuffled))
    features = {"R0": own, "R1": np.c_[own, correct],
                "R1-shuffled": np.c_[own, shuffled]}
    y, groups = np.asarray(target), np.asarray(groups)
    assert own.shape == (5000, 14) and y.shape == (5000, 2)
    assert np.isfinite(y).all()
    return features, y, groups


def metrics(y, p):
    return {"rmse": [float(np.sqrt(mean_squared_error(y[:, j], p[:, j]))) for j in range(2)],
            "mae": [float(mean_absolute_error(y[:, j], p[:, j])) for j in range(2)],
            "r2": [float(r2_score(y[:, j], p[:, j])) for j in range(2)]}


def fast_seed(seed):
    features, y, groups = fast_data(seed)
    train_cells, val_cells, test_cells = splits(seed)
    train = np.isin(groups, train_cells)
    val = np.isin(groups, val_cells)
    test = np.isin(groups, test_cells)
    assert (train.sum(), val.sum(), test.sum()) == (3000, 1000, 1000)
    data = {}
    for model_name in ("Ridge", "MLP"):
        for arm in ARMS:
            x = features[arm]
            if model_name == "Ridge":
                model = make_pipeline(StandardScaler(), Ridge(alpha=20.0))
                model.fit(x[train], y[train])
                predict = lambda z: model.predict(z)
            else:
                sx, sy = StandardScaler(), StandardScaler()
                xt, yt = sx.fit_transform(x[train]), sy.fit_transform(y[train])
                model = MLPRegressor(hidden_layer_sizes=(48, 24), activation="relu",
                                     alpha=1.0, early_stopping=True,
                                     validation_fraction=0.15, n_iter_no_change=12,
                                     max_iter=180, random_state=seed)
                model.fit(xt, yt)
                predict = lambda z: sy.inverse_transform(model.predict(sx.transform(z)))
            data[f"{model_name}/{arm}"] = {"val": metrics(y[val], predict(x[val])),
                                             "test": metrics(y[test], predict(x[test]))}
    return data


def improvement(data, seed, model, arm, target):
    a = data[str(seed)][f"{model}/R0"]["test"]["rmse"][target]
    b = data[str(seed)][f"{model}/{arm}"]["test"]["rmse"][target]
    return 100 * (a - b) / a


def verdict(matched, shuffled):
    matched, shuffled = np.asarray(matched), np.asarray(shuffled)
    positive = int(np.sum(matched > 0))
    beats = int(np.sum(matched > shuffled))
    comparable = (positive >= 2 and np.all(shuffled[matched > 0] > 0)
                  and np.mean(shuffled[matched > 0]) >= 0.8 * np.mean(matched[matched > 0]))
    if comparable or positive <= 1:
        return "NONE"
    if positive == 3 and np.mean(matched) > 5 and beats == 3:
        return "ROBUST"
    if positive >= 2 and np.mean(matched) > 0 and beats >= 2:
        return "PROMISING"
    return "NONE"


def fast_gate(data):
    # A supporting signal in either predeclared fast model triggers TFT.
    return any(verdict([improvement(data, s, m, "R1", 1) for s in SEEDS],
                       [improvement(data, s, m, "R1-shuffled", 1) for s in SEEDS])
               in ("ROBUST", "PROMISING") for m in ("Ridge", "MLP"))


def frame(seed):
    observed, cell, kind, static, ref, wrong = source(seed)
    records, metadata = [], []
    window = 0
    for i in np.flatnonzero(kind == 0):
        c = int(cell[i])
        config = configured(static[i])
        for origin in range(HISTORY - 1, T - HORIZON):
            corr = ref[c, origin]
            shuf = ref[wrong[c], origin]
            assert np.allclose(corr, np.median(observed[(cell == c) & (kind == 1), origin, 2:], axis=0))
            assert np.allclose(shuf, np.median(observed[(cell == wrong[c]) & (kind == 1), origin, 2:], axis=0))
            window_id = str(window)
            for k, actual_time in enumerate(range(origin - HISTORY + 1, origin + HORIZON + 1)):
                a = observed[i, actual_time, :2]
                records.append((window_id, k, c, i, origin, *config, origin / (T - 1),
                                *corr, *shuf, *a))
            metadata.append((window_id, c, i, origin))
            window += 1
    assert window == 5000
    names = ["window_id", "time_idx", "cell", "object", "origin",
             "EnvironmentClass", "CoverThickness", "MaterialClass", "origin_time",
             "Csurf_ref_origin", "Crebar_ref_origin", "Damage_ref_origin",
             "Csurf_ref_shuffled", "Crebar_ref_shuffled", "Damage_ref_shuffled", *TARGETS]
    return pd.DataFrame.from_records(records, columns=names), pd.DataFrame.from_records(
        metadata, columns=["window_id", "cell", "object", "origin"])


def datasets(all_frame, arm, seed):
    static_reals = ["EnvironmentClass", "CoverThickness", "MaterialClass", "origin_time"]
    if arm == "R1":
        static_reals += ["Csurf_ref_origin", "Crebar_ref_origin", "Damage_ref_origin"]
    elif arm == "R1-shuffled":
        all_frame = all_frame.rename(columns={f"{x}_ref_shuffled": f"{x}_ref_origin"
                                              for x in ("Csurf", "Crebar", "Damage")})
        all_frame = all_frame.loc[:, ~all_frame.columns.duplicated(keep="last")]
        static_reals += ["Csurf_ref_origin", "Crebar_ref_origin", "Damage_ref_origin"]
    keep = ["window_id", "time_idx", "cell", "object", "origin", *static_reals, *TARGETS]
    df = all_frame[keep].copy()
    train_cells, val_cells, test_cells = splits(seed)
    train, val, test = (df[df.cell.isin(cells)].copy()
                        for cells in (train_cells, val_cells, test_cells))
    ids = np.array([str(i) for i in range(5000)])
    training = TimeSeriesDataSet(
        train, time_idx="time_idx", target=list(TARGETS), group_ids=["window_id"],
        max_encoder_length=HISTORY, min_encoder_length=HISTORY,
        max_prediction_length=HORIZON, min_prediction_length=HORIZON,
        static_reals=static_reals, time_varying_unknown_reals=list(TARGETS),
        target_normalizer=MultiNormalizer([TorchNormalizer(method="standard", center=True)
                                           for _ in TARGETS]),
        categorical_encoders={"__group_id__window_id": NaNLabelEncoder(add_nan=False).fit(ids),
                              "window_id": NaNLabelEncoder(add_nan=False).fit(ids)},
        add_relative_time_idx=False, add_target_scales=False,
        add_encoder_length=False, randomize_length=False)
    validation = TimeSeriesDataSet.from_dataset(training, val, stop_randomization=True)
    testing = TimeSeriesDataSet.from_dataset(training, test, stop_randomization=True)
    assert (len(training), len(validation), len(testing)) == (3000, 1000, 1000)
    assert training.time_varying_unknown_reals == list(TARGETS)
    assert not training.time_varying_known_reals
    return training, validation, testing, test


def tft_scores(truth, pred):
    assert truth.shape == pred.shape and truth.shape[1:] == (HORIZON, 2)
    return {"rmse": np.sqrt(np.mean((pred - truth) ** 2, axis=(0, 1))).tolist(),
            "mae": np.mean(np.abs(pred - truth), axis=(0, 1)).tolist(),
            "r2": [float(r2_score(truth[:, :, j].ravel(), pred[:, :, j].ravel()))
                   for j in range(2)],
            "horizon_rmse": np.sqrt(np.mean((pred - truth) ** 2, axis=0)).tolist()}


def tft_one(all_frame, metadata, seed, arm, dry_run=False):
    pl.seed_everything(seed, workers=True)
    torch.set_float32_matmul_precision("medium")
    training, validation, testing, test_df = datasets(all_frame, arm, seed)
    train_loader = training.to_dataloader(train=True, batch_size=frozen.BATCH_SIZE, num_workers=0)
    val_loader = validation.to_dataloader(train=False, batch_size=frozen.BATCH_SIZE, num_workers=0)
    test_loader = testing.to_dataloader(train=False, batch_size=frozen.BATCH_SIZE, num_workers=0)
    model = TemporalFusionTransformer.from_dataset(
        training, hidden_size=frozen.HIDDEN_SIZE,
        hidden_continuous_size=frozen.HIDDEN_CONTINUOUS_SIZE,
        attention_head_size=frozen.ATTENTION_HEAD_SIZE, lstm_layers=frozen.LSTM_LAYERS,
        dropout=frozen.DROPOUT, learning_rate=frozen.LEARNING_RATE,
        loss=MultiLoss([RMSE() for _ in TARGETS]), output_size=[1, 1],
        log_interval=-1, reduce_on_plateau_patience=1000)
    if dry_run:
        with torch.no_grad():
            output = model(next(iter(train_loader))[0])
        print("PREFLIGHT", seed, arm, len(training), len(validation), len(testing),
              [tuple(x.shape) for x in output.prediction], flush=True)
        return None
    run_path = OUT / "checkpoints" / str(seed) / arm
    run_path.mkdir(parents=True, exist_ok=True)
    checkpoint = ModelCheckpoint(dirpath=run_path, monitor="val_loss", mode="min",
                                 save_top_k=1, filename="best-{epoch:02d}-{val_loss:.5f}")
    stopper = EarlyStopping(monitor="val_loss", mode="min", patience=frozen.PATIENCE)
    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1,
        max_epochs=frozen.MAX_EPOCHS, gradient_clip_val=0.5,
        callbacks=[checkpoint, stopper], logger=False, enable_progress_bar=False,
        enable_model_summary=False, deterministic="warn", enable_checkpointing=True)
    start = time.perf_counter()
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    elapsed = time.perf_counter() - start
    best = TemporalFusionTransformer.load_from_checkpoint(checkpoint.best_model_path)
    output = best.predict(test_loader, mode="prediction", return_y=True, return_index=True,
                          trainer_kwargs={"accelerator": "gpu" if torch.cuda.is_available() else "cpu",
                                          "devices": 1, "logger": False})
    pred = np.stack([z.detach().cpu().numpy() for z in output.output], axis=-1)
    truth = np.stack([z.detach().cpu().numpy() for z in output.y[0]], axis=-1)
    ids = output.index["window_id"].astype(str).to_numpy()
    assert len(ids) == 1000 and len(np.unique(ids)) == 1000
    expected = np.stack([test_df.loc[test_df.window_id == wid]
                         .sort_values("time_idx").loc[lambda x: x.time_idx >= HISTORY,
                                                       list(TARGETS)].to_numpy() for wid in ids])
    assert np.allclose(truth, expected, rtol=1e-5, atol=1e-5)
    scores = tft_scores(truth, pred)
    lookup = metadata.set_index("window_id")["cell"]
    cells = lookup.loc[ids].to_numpy()
    scores["per_cell_jcl"] = {str(c): float(np.sqrt(np.mean((pred[cells == c, :, 1]
                                                - truth[cells == c, :, 1]) ** 2)))
                              for c in np.unique(cells)}
    scores.update({"best_epoch": int(re.search(r"best-epoch=(\d+)", checkpoint.best_model_path).group(1)),
                   "best_val_loss": float(checkpoint.best_model_score),
                   "training_seconds": float(elapsed), "checkpoint": str(checkpoint.best_model_path)})
    print(f"DONE seed={seed} arm={arm} epoch={scores['best_epoch']} "
          f"time={elapsed:.1f}s Jcl_RMSE={scores['rmse'][1]:.6f}", flush=True)
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fast = json.loads(FAST_PATH.read_text()) if FAST_PATH.exists() else {}
    for seed in SEEDS:
        if str(seed) not in fast:
            fast[str(seed)] = fast_seed(seed)
            FAST_PATH.write_text(json.dumps(fast, indent=2))
            print("FAST_DONE", seed, flush=True)
    gate = fast_gate(fast)
    print("JCL_FAST_GATE", "PASS" if gate else "FAIL", flush=True)
    if not gate:
        return
    if args.dry_run:
        all_frame, metadata = frame(SEEDS[0])
        for arm in ARMS:
            tft_one(all_frame, metadata, SEEDS[0], arm, dry_run=True)
        return
    results = json.loads(TFT_PATH.read_text()) if TFT_PATH.exists() else {}
    for seed in SEEDS:
        all_frame, metadata = frame(seed)
        for arm in ARMS:
            key = f"{seed}/{arm}"
            if key not in results:
                results[key] = tft_one(all_frame, metadata, seed, arm)
                TFT_PATH.write_text(json.dumps(results, indent=2))
    print("REVERSE_TFT_MODELS_COMPLETED", len(results), flush=True)


if __name__ == "__main__":
    main()
