"""Compare recording duration, sentence length and visible padding in TeCo (CPU).

Reads MATLAB dataset shapes and sentence headers; waveform samples are never loaded.
Matching uses reader, native sentence ID and normalized Persian text.
"""
import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np

from data import PARTICIPANTS, _norm, _read_subject

READER_DIRS = ("armin", "arya", "eisa", "elahe", "farzam", "javad",
               "mehrnaz", "nastaran", "razie", "sajad", "sharzad", "yaser")
SAMPLE_RATE = 1200


def rank(values):
    values = np.asarray(values)
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def spearman(x, y):
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def collect(raw_root, trt_dir, labels_csv):
    with open(labels_csv, encoding="utf-8-sig") as handle:
        labels = {_norm(row["sentence"]): int(row["sentiment_label"]) for row in csv.DictReader(handle)}
    if len(labels) != 165:
        raise ValueError("Expected 165 unique TeCo Task 1 sentence labels.")
    observations = []
    for (name, code), directory in zip(PARTICIPANTS, READER_DIRS):
        thin = {row["sentenceId"]: row for row in _read_subject(trt_dir, name).values()}
        with h5py.File(raw_root / directory / "task1.mat") as mat:
            group = mat["main_structure"]
            id_refs, raw_refs, text_refs = (group[k][()].ravel() for k in ("id", "raw_data", "persian_sentence"))
            if not (len(id_refs) == len(raw_refs) == len(text_refs) == len(thin) == 165):
                raise ValueError(f"Incomplete source for {name}")
            seen = set()
            for id_ref, raw_ref, text_ref in zip(id_refs, raw_refs, text_refs):
                sid = int(mat[id_ref][()].item())
                row = thin[sid]
                text = _norm("".join(chr(int(v)) for v in mat[text_ref][()].ravel()))
                if sid in seen or text != _norm(row["persian_sentence"]):
                    raise ValueError(f"Sentence mismatch for {name}, {sid}")
                seen.add(sid)
                shape = mat[raw_ref].shape
                if len(shape) != 2 or shape[1] != 126 or not shape[0]:
                    raise ValueError(f"Unexpected raw recording dimensions for {name}, {sid}: {shape}")
                visible = [i + 1 for i, w in row["word"].items()
                           if np.shape(w["TRT_total"]) == (126,) and np.any(w["TRT_total"])]
                observations.append((code, sid, labels[text], len(row["persian_sentence"].split()),
                                     shape[0] / SAMPLE_RATE, max(visible, default=0)))
    return observations


def summarize(observations):
    # Every sentence contributes once. Reader medians avoid treating repeated
    # measurements of the same text as independent observations.
    from collections import defaultdict
    by_sentence = defaultdict(list)
    for _, sid, y, words, seconds, last_slot in observations:
        by_sentence[sid].append((y, words, seconds, last_slot))
    data = []
    for sid, rows in sorted(by_sentence.items()):
        arr = np.array(rows)
        if len(rows) != 12 or len(set(arr[:, 0])) != 1 or len(set(arr[:, 1])) != 1:
            raise ValueError(f"Reader alignment failed for sentence {sid}.")
        data.append(np.median(arr, axis=0))
    arr = np.array(data)
    y, words, seconds, last_slot = arr.T
    output = {"sampling_rate_hz": SAMPLE_RATE, "n_recordings": len(observations),
              "n_distinct_sentences": len(data), "aggregation": "median over 12 readers within sentence",
              "duration_vs_word_count_spearman": spearman(seconds, words),
              "duration_vs_last_nonzero_slot_spearman": spearman(seconds, last_slot),
              "word_count_vs_last_nonzero_slot_spearman": spearman(words, last_slot),
              "class_means": {}}
    reader_stats = {}
    for code in sorted({row[0] for row in observations}):
        reader_rows = np.array([row[2:] for row in observations if row[0] == code])
        reader_stats[code] = spearman(reader_rows[:, 1], reader_rows[:, 3])
    output["word_count_vs_last_nonzero_slot_per_reader_spearman"] = reader_stats
    for code, name in ((-1, "negative"), (0, "neutral"), (1, "positive")):
        selection = arr[y == code]
        output["class_means"][name] = dict(sentences=len(selection), mean_words=selection[:, 1].mean(),
                                           mean_reading_seconds=selection[:, 2].mean(),
                                           mean_last_nonzero_slot=selection[:, 3].mean())
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw-root", "trt-dir", "labels-csv", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    result = summarize(collect(args.raw_root, args.trt_dir, args.labels_csv))
    serialized = json.dumps(result, indent=2, allow_nan=False)
    args.output.write_text(serialized + "\n")
    print(serialized)
