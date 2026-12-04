"""V4 CNN on TeCo neutral (0) versus non-neutral (1), retaining all 165 sentences."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from data import N_CHANNELS, N_SENTENCES, PARTICIPANTS, _norm, _read_subject, load_labels
from followup_common import atomic_csv, atomic_json, file_record, fit_network, next_validation, participant_split, set_seed
from v4_independent_audit import score

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("neutral_vs_nonneutral", "arbitrary_sentence_labels")
SEEDS = (45, 62)


def targets(sentiments, seed):
    actual = (np.asarray(sentiments) != 0).astype(np.int64)
    # V5 control design: shuffle at the sentence level, once per initialization seed.
    return dict(zip(TARGETS, (actual, np.random.default_rng(seed).permutation(actual))))


def load_all(trt, labels_csv):
    labels = load_labels(labels_csv)
    if (labels.key.duplicated().any() or len(labels) != N_SENTENCES
            or labels.sentiment_label.value_counts().to_dict() != {-1: 55, 0: 55, 1: 55}):
        raise ValueError("Expected unique sentence texts and 55 negative, neutral and positive sentences each.")
    lookup = dict(zip(labels.key, labels.sentiment_label))
    X = np.zeros((len(PARTICIPANTS), N_SENTENCES, 49, N_CHANNELS), dtype=np.float32)
    reference = None
    for reader, (name, code) in enumerate(PARTICIPANTS):
        rows = _read_subject(trt, name)
        texts = {}
        for trial in rows.values():
            sid = trial["sentenceId"]
            if not isinstance(sid, (int, np.integer)) or not 1 <= sid <= N_SENTENCES or sid in texts:
                raise ValueError(f"Invalid sentence ID in {code}: {sid}")
            texts[sid] = _norm(trial["persian_sentence"])
            for position, word in trial["word"].items():
                vec = np.asarray(word["TRT_total"])
                if not isinstance(position, (int, np.integer)) or not 0 <= position < 49:
                    raise ValueError(f"Invalid word position: {code}, sentence {sid}")
                if vec.shape == (2,):
                    continue
                if vec.shape != (N_CHANNELS,) or not np.isfinite(vec).all():
                    raise ValueError(f"Invalid feature vector: {code}, sentence {sid}, word {position}")
                X[reader, sid - 1, position] = vec
        if len(texts) != N_SENTENCES or set(texts.values()) != set(lookup):
            raise ValueError(f"Incomplete native ID to label-text join for {code}")
        if reference is None:
            reference = texts
        elif reference != texts:
            raise ValueError(f"Native ID and text mapping differs for {code}")
    if not np.isfinite(X).all():
        raise ValueError("Non-finite float32 feature")
    ids = np.arange(1, N_SENTENCES + 1)
    return X, np.array([lookup[reference[i]] for i in ids]), ids


def measure(y, probabilities):
    values = score(y, probabilities)
    tn, fp, fn, tp = (values[key] for key in ("tn", "fp", "fn", "tp"))
    values.update(f1_class_0=2*tn/(2*tn+fp+fn), f1_class_1=2*tp/(2*tp+fp+fn),
                  recall_class_0=tn/(tn+fp), recall_class_1=tp/(tp+fn))
    values["balanced_accuracy"] = (values["recall_class_0"] + values["recall_class_1"]) / 2
    return values


def verify(job, split, y, ids, fingerprint):
    if (job["split"] != split or job["run_sha256"] != fingerprint
            or job["sentence_ids"] != ids.tolist() or job["labels"] != y.tolist()):
        raise ValueError(f"Saved predictions have different provenance or targets: {split}")
    verified = measure(y, job["probabilities"])
    if verified != job["metrics"]:
        raise ValueError(f"Saved probabilities disagree with metrics: {split}")
    return verified


def describe(trt, labels, config_path, data, sentiments, ids):
    codes = [code for _, code in PARTICIPANTS]
    zero = ~np.any(data, axis=(2, 3))
    config = json.loads(config_path.read_text())
    if config["seeds"] != list(SEEDS) or config["preprocessing"] != "raw":
        raise ValueError("Unexpected source V4 settings")
    return {
        "task": "neutral=0 vs nonneutral=1; 165 familiar sentence IDs; leave one reader out",
        "config": config, "stimulus_counts": {"neutral": 55, "nonneutral": 110},
        "features": "one reader / sentence, 49 padded word positions by 126 channels, raw TRT_total",
        "zero_policy": "retain entire zero inputs, matching the original V4 confirmation",
        "zero_counts_by_reader": {code: int(zero[p].sum()) for p, code in enumerate(codes)},
        "zero_counts_by_polarity": {str(label): int(zero[:, sentiments == label].sum()) for label in (-1, 0, 1)},
        "majority_class_baseline": {"prediction": "always nonneutral", "accuracy": 110/165,
                                    "macro_f1": 0.4, "balanced_accuracy": 0.5},
        "class_weights": None, "sampling": "all examples, no rebalancing",
        "control": "one class-count-preserving permutation of native sentence labels per seed shared by all readers",
        "real_labels_by_native_id": dict(zip(map(str, ids), np.asarray(sentiments, dtype=int).tolist())),
        "arbitrary_labels_by_native_id": {str(seed): targets(sentiments, seed)[TARGETS[1]].tolist() for seed in SEEDS},
        "n_fits": len(SEEDS) * len(codes) * len(TARGETS),
        "inputs": [file_record(labels)] + [file_record(trt / f"{name}_trt_total.pickle") for name, _ in PARTICIPANTS],
        "sources": [file_record(path) for path in [Path(__file__), config_path] + [
            ROOT / "src" / name for name in ("model.py", "data.py", "followup_common.py", "v4_independent_audit.py")]],
    }


def save_definition(path, definition):
    if path.exists():
        if json.loads(path.read_text()) != definition:
            raise ValueError(f"Definition changed. Preserve existing results and use a new directory: {path}")
    else:
        atomic_json(definition, str(path))
    return hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()


def run(args):
    config_path = ROOT / "configs/v4_low_lr_confirmation.json"
    X, sentiments, ids = load_all(args.trt_dir, args.labels_csv)
    definition = describe(args.trt_dir, args.labels_csv, config_path, X, sentiments, ids)
    print("Classes: 55 neutral and 110 non-neutral. Majority macro F1 = 0.400, accuracy = 0.667.")
    print("All-zero examples retained by reader:", definition["zero_counts_by_reader"], flush=True)
    if args.prepare_only:
        return
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
    import sklearn
    import tensorflow as tf
    from model import build_cnn

    if not tf.config.list_physical_devices("GPU"):
        raise ValueError("The input check passed. Select a Colab GPU for CNN training.")
    definition["runtime"] = {"python": sys.version.split()[0], "tensorflow": tf.__version__,
                             "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__}
    out = args.out_dir
    if not (out / "definition.json").exists() and out.exists() and any(out.iterdir()):
        raise ValueError(f"Output contains files without a definition: {out}")
    fingerprint = save_definition(out / "definition.json", definition)
    codes = [code for _, code in PARTICIPANTS]
    config = definition["config"]
    records = []
    for target in TARGETS:
        for seed in SEEDS:
            y = targets(sentiments, seed)[target]
            for test_index, test in enumerate(codes):
                validation = next_validation(codes, test)
                split = {"target": target, "seed": seed, "test": test, "validation": validation,
                         "train": [code for code in codes if code not in (test, validation)]}
                path = out / "fits" / f"{target}_{seed}_{test}.json"
                if not path.exists():
                    print(f"Training {len(records)+1}/48: {target}, seed {seed}, test {test}", flush=True)
                    tf.keras.backend.clear_session()
                    set_seed(seed, config["deterministic_ops"])
                    x_fit, y_fit, x_val, y_val, fit_codes, _ = participant_split(X, y, codes, test, validation)
                    if fit_codes != split["train"]:
                        raise ValueError("Reader partition differs from plan")
                    model = build_cnn(x_fit.shape[1:] + (1,), lr=config["learning_rate"])
                    model, _, checkpoint = fit_network(model, x_fit[..., None], y_fit, x_val[..., None], y_val, config)
                    probabilities = model.predict(X[test_index][..., None], verbose=0)
                    job = {"run_sha256": fingerprint, "split": split, "checkpoint": checkpoint,
                           "sentence_ids": ids.tolist(), "labels": y.tolist(), "probabilities": probabilities.tolist(),
                           "metrics": measure(y, probabilities)}
                    atomic_json(job, str(path))
                saved = json.loads(path.read_text())
                metrics = verify(saved, split, y, ids, fingerprint)
                records.append({"target": target, "seed": seed, "test_reader": test, **metrics})
                print(f"Verified {len(records)}/48: {target}, {seed}, {test}, macro F1 {metrics['macro_f1']:.3f}", flush=True)
    frame = pd.DataFrame(records)
    summary = frame.groupby("target")[["macro_f1","accuracy","balanced_accuracy","f1_class_0","f1_class_1",
                                      "recall_class_0","recall_class_1"]].mean()
    summary["fits"] = frame.groupby("target").size()
    summary["one_class_fits"] = frame.groupby("target").collapsed.sum()
    atomic_csv(frame, str(out / "reader_seed_metrics.csv"))
    atomic_csv(summary.reset_index(), str(out / "summary.csv"))
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("trt-dir", "labels-csv", "out-dir"):
        parser.add_argument("--" + argument, type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    run(parser.parse_args())
