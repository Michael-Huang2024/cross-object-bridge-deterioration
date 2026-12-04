"""MC dropout on frozen confirmatory forward TFT checkpoints; no fitting.

Run: python -B src/run_mc_dropout.py --pilot
     python -B src/run_mc_dropout.py --full
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from pytorch_forecasting import TemporalFusionTransformer

import run_tft
from run_configuration_confirmation import CONFIRM_SEEDS, configured_frame, configured_datasets
from run_experiment import ROOT, HISTORY, HORIZON, TARGETS

OUT = ROOT / "outputs" / "mc_dropout_forward"
ORIGINAL = ROOT / "outputs" / "configuration_confirmation" / "metrics.json"
ARMS = ("A0", "A1")
N_DRAWS = 100
BATCH = run_tft.BATCH_SIZE
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def weight_hash(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def dropouts(model):
    return [(name, module) for name, module in model.named_modules()
            if isinstance(module, torch.nn.modules.dropout._DropoutNd)]


def enable_mc(model):
    model.eval()
    active = []
    for name, module in dropouts(model):
        if module.p > 0:
            module.train()
            active.append((name, float(module.p)))
    assert active, "Checkpoint has no effective dropout modules"
    assert all(not m.training for m in model.modules()
               if isinstance(m, torch.nn.modules.batchnorm._BatchNorm))
    assert all(not m.training for m in model.modules()
               if not isinstance(m, torch.nn.modules.dropout._DropoutNd) and m is not model)
    return active


def prepare(seed, arm):
    frame, metadata = configured_frame(seed)
    _, _, test, test_df = configured_datasets(frame, arm, seed)
    # The exact test dataset and normalization are inherited from the training code.
    loader = test.to_dataloader(train=False, batch_size=BATCH, num_workers=0)
    batches, ids, truths = [], [], []
    for x, y in loader:
        index = test.x_to_index(x)
        ids.extend(index["window_id"].astype(str).tolist())
        truth = np.stack([z.detach().cpu().numpy() for z in y[0]], axis=-1)
        truths.append(truth)
        batches.append({k: (v.to(DEVICE) if isinstance(v, torch.Tensor) else
                            [item.to(DEVICE) for item in v] if isinstance(v, list) else v)
                        for k, v in x.items()})
    ids = np.array(ids)
    truth = np.concatenate(truths, axis=0)
    assert ids.shape == (1500,) and len(set(ids)) == 1500
    assert truth.shape == (1500, HORIZON, len(TARGETS))
    # Test the physical-scale targets and the fixed order against the raw window frame.
    expected = np.stack([test_df.loc[test_df.window_id == wid]
                         .sort_values("time_idx").loc[lambda d: d.time_idx >= HISTORY,
                                                       list(TARGETS)].to_numpy()
                         for wid in ids])
    assert np.allclose(truth, expected, rtol=1e-5, atol=1e-5)
    lookup = metadata.set_index("window_id")
    object_id = lookup.loc[ids, "object"].to_numpy(dtype=np.int32)
    origin = lookup.loc[ids, "origin"].to_numpy(dtype=np.int16)
    cell = lookup.loc[ids, "cell"].to_numpy(dtype=np.int16)
    return batches, ids, truth, object_id, origin, cell


@torch.inference_mode()
def forward_pass(model, batches):
    pieces = []
    for x in batches:
        result = model(x).prediction
        arrays = []
        for value in result:
            if value.ndim == 3 and value.shape[-1] == 1:
                value = value.squeeze(-1)
            arrays.append(value.detach().cpu().numpy())
        pieces.append(np.stack(arrays, axis=-1))
    output = np.concatenate(pieces, axis=0)
    assert output.shape == (1500, HORIZON, len(TARGETS))
    assert np.isfinite(output).all()
    return output


def scores(y, p):
    error = p - y
    return {"rmse": np.sqrt(np.mean(error ** 2, axis=(0, 1))).tolist(),
            "mae": np.mean(np.abs(error), axis=(0, 1)).tolist(),
            "horizon_rmse": np.sqrt(np.mean(error ** 2, axis=0)).tolist()}


def check_original(actual, original, seed, arm):
    old = np.asarray(original[f"{seed}/{arm}"]["rmse"])
    new = np.asarray(actual["rmse"])
    relative = np.abs(new - old) / old
    if not (np.all(relative < 0.005) and np.all(np.abs(new - old) < 2e-5)):
        raise RuntimeError(f"Eval RMSE mismatch {seed}/{arm}: {new} vs {old}, relative {relative}")
    return relative.tolist()


def model_run(seed, arm, original, limit):
    key = f"{seed}/{arm}"
    checkpoint = Path(original[key]["checkpoint"])
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    started = time.perf_counter()
    model = TemporalFusionTransformer.load_from_checkpoint(str(checkpoint), map_location=DEVICE)
    model.to(DEVICE)
    model.eval()
    assert float(model.hparams.dropout) == 0.1
    modules = [(name, float(module.p)) for name, module in dropouts(model)]
    assert modules and any(p > 0 for _, p in modules)
    before = weight_hash(model)
    batches, ids, truth, object_id, origin, cell = prepare(seed, arm)
    run_dir = OUT / str(seed) / arm
    run_dir.mkdir(parents=True, exist_ok=True)
    index_path = run_dir / "aligned_test.npz"
    if index_path.exists():
        with np.load(index_path) as saved:
            assert np.array_equal(saved["window_id"], ids)
            assert np.allclose(saved["truth"], truth)
            assert np.array_equal(saved["object_id"], object_id)
            assert np.array_equal(saved["forecast_origin"], origin)
    else:
        np.savez_compressed(index_path, window_id=ids, object_id=object_id,
                            forecast_origin=origin, cell=cell,
                            horizon=np.arange(1, HORIZON + 1),
                            target=np.array(TARGETS), truth=truth)
    eval_path = run_dir / "eval_prediction.npy"
    if eval_path.exists():
        eval_pred = np.load(eval_path)
    else:
        eval_pred = forward_pass(model, batches)
        np.save(eval_path, eval_pred)
    eval_score = scores(truth, eval_pred)
    eval_relative = check_original(eval_score, original, seed, arm)
    active = enable_mc(model)
    assert weight_hash(model) == before
    array_path = run_dir / "mc_predictions.npy"
    progress_path = run_dir / "progress.json"
    if array_path.exists():
        array = np.lib.format.open_memmap(array_path, mode="r+")
        assert array.shape == (N_DRAWS, 1500, HORIZON, len(TARGETS))
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        completed = int(progress["completed"])
        assert progress["checkpoint_sha256"] == sha256(checkpoint)
        assert progress["weight_sha256"] == before
    else:
        array = np.lib.format.open_memmap(array_path, mode="w+", dtype="float32",
                                          shape=(N_DRAWS, 1500, HORIZON, len(TARGETS)))
        completed = 0
        progress = {"completed": 0, "elapsed_prediction_seconds": 0.0,
                    "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
                    "weight_sha256": before, "draw_seed_formula": "20260929 + train_seed*1000 + arm_offset + draw_index",
                    "arm_offset": 0 if arm == "A0" else 500000}
        atomic_json(progress_path, progress)
    arm_offset = 0 if arm == "A0" else 500000
    for draw in range(completed, limit):
        # Distinct, deterministic stream for each draw; never reuse the same seed.
        draw_seed = 20260929 + seed * 1000 + arm_offset + draw
        torch.manual_seed(draw_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(draw_seed)
        tick = time.perf_counter()
        array[draw] = forward_pass(model, batches)
        array.flush()
        progress["completed"] = draw + 1
        progress["elapsed_prediction_seconds"] += time.perf_counter() - tick
        atomic_json(progress_path, progress)
        if (draw + 1) % 10 == 0:
            print("PROGRESS", key, draw + 1, "/", N_DRAWS,
                  f"seconds={progress['elapsed_prediction_seconds']:.1f}", flush=True)
    assert weight_hash(model) == before
    assert all(not m.training for m in model.modules()
               if isinstance(m, torch.nn.modules.batchnorm._BatchNorm))
    assert all(m.training for _, m in dropouts(model) if m.p > 0)
    completed = progress["completed"]
    if completed >= 10:
        sample = np.asarray(array[:completed])
        variation = np.std(sample, axis=0)
        nonzero_fraction = float(np.mean(variation > 1e-8))
        if nonzero_fraction < 0.99 or float(np.mean(variation)) <= 0:
            raise RuntimeError(f"MC dropout inactive for {key}: fraction={nonzero_fraction}")
    else:
        nonzero_fraction = None
    manifest = {"seed": seed, "arm": arm, "checkpoint": str(checkpoint),
                "checkpoint_sha256": sha256(checkpoint), "weight_sha256_before_after": before,
                "configuration_snapshot_sha256": json.loads((ROOT / "outputs" / "configuration_confirmation" /
                                                            "frozen_snapshot.json").read_text())["sha256"],
                "dropout_hparam": float(model.hparams.dropout), "dropout_modules": modules,
                "active_dropout_modules": active, "batchnorm_training_count": 0,
                "eval_rmse": eval_score["rmse"], "original_eval_rmse": original[key]["rmse"],
                "eval_relative_rmse_difference": eval_relative,
                "completed_draws": completed, "nonzero_prediction_sd_fraction": nonzero_fraction,
                "prediction_seconds": progress["elapsed_prediction_seconds"],
                "setup_and_run_seconds": time.perf_counter() - started,
                "device": str(DEVICE), "torch_version": torch.__version__}
    atomic_json(run_dir / "manifest.json", manifest)
    print("DONE", key, "draws", completed,
          "eval_Crebar", f"{eval_score['rmse'][1]:.6f}",
          "nonzero_fraction", nonzero_fraction, flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pilot", action="store_true")
    group.add_argument("--full", action="store_true")
    args = parser.parse_args()
    original = json.loads(ORIGINAL.read_text(encoding="utf-8"))
    for seed in CONFIRM_SEEDS:
        for arm in ARMS:
            assert f"{seed}/{arm}" in original
    if args.pilot:
        for arm in ARMS:
            model_run(CONFIRM_SEEDS[0], arm, original, 10)
    else:
        for seed in CONFIRM_SEEDS:
            for arm in ARMS:
                model_run(seed, arm, original, N_DRAWS)


if __name__ == "__main__":
    main()
