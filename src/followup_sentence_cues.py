"""Sentence retrieval and fixed-coverage CNN inputs for the TRT studies."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from data import PARTICIPANTS, _norm, _read_subject
from followup_common import atomic_csv
from followup_confounds import measurement_features
from followup_neutral import load_all
from followup_zuco_data import READERS, prepare

FIXED_WORDS = 4


@dataclass
class Dataset:
    name: str
    x: np.ndarray
    reader: np.ndarray
    sentence: np.ndarray
    target: np.ndarray
    lengths: dict
    reader_order: tuple


def load_teco(trt, labels):
    """Join native stimulus position to the original English/ZuCo source ID."""
    trt = Path(trt)
    x, sentiments, native = load_all(trt, Path(labels))
    frame = pd.read_csv(labels)
    frame['key'] = frame.sentence.map(_norm)
    by_text = frame.set_index('key', verify_integrity=True)
    trials = _read_subject(trt, PARTICIPANTS[0][0])
    text = {t['sentenceId']: t['persian_sentence'] for t in trials.values()}
    ids = np.array([by_text.loc[_norm(text[s]), 'sentence_id'] for s in native], dtype=int)
    if len(set(ids)) != len(ids):
        raise ValueError('TeCo source-stimulus ID is not unique.')
    keep = sentiments != 0
    readers = tuple(code for _, code in PARTICIPANTS)
    return Dataset('teco', x[:, keep].reshape(-1, *x.shape[2:]),
                   np.repeat(readers, keep.sum()), np.tile(ids[keep], len(readers)),
                   np.tile((sentiments[keep] == 1).astype(int), len(readers)),
                   {i: len(text[n].split()) for i, n in zip(ids, native)}, readers)


def load_zuco(cache, labels):
    x, people, sent, ids, y, _ = prepare(cache, labels)
    lengths = {row.sentence_id: len(row.sentence.split()) for row in pd.read_csv(labels).itertuples()}
    return Dataset('zuco', x, np.asarray(READERS)[people], ids[sent], y[sent], lengths, READERS)


def retrieval(dataset):
    """Reuse the TeCo template rule, then give it the true word count for the restricted test."""
    _, features, _ = measurement_features(dataset.x)
    features = features.astype(float)
    has_values = np.any(dataset.x != 0, axis=(1, 2))
    records = []
    for pos, reader in enumerate(dataset.reader_order):
        val = dataset.reader_order[(pos + 1) % len(dataset.reader_order)]
        train = (dataset.reader != reader) & (dataset.reader != val)
        test = np.flatnonzero(dataset.reader == reader)
        ids = np.unique(dataset.sentence[train])
        templates = np.stack([features[train & (dataset.sentence == sid)].mean(axis=0) for sid in ids])
        lengths = np.asarray([dataset.lengths[sid] for sid in ids])
        distances = np.square(features[test, None, :] - templates[None, :, :]).sum(axis=-1)
        for idx, distances_row in zip(test, distances):
            sid = dataset.sentence[idx]
            if sid not in ids:
                raise ValueError(f'No fit-reader template for the test sentence {sid}.')
            for name, eligible in [('all_sentences', np.ones(len(ids), bool)),
                                   ('same_word_count', lengths == dataset.lengths[sid])]:
                best = eligible & np.isclose(distances_row, distances_row[eligible].min(), atol=1e-10, rtol=0)
                records.append(dict(dataset=dataset.name, reader=reader, sentence_id=sid, words=dataset.lengths[sid],
                                    has_values=bool(has_values[idx]), candidates=int(eligible.sum()), selection=name,
                                    top1=float((best & (ids == sid)).sum()/best.sum()),
                                    guessing=1/int(eligible.sum())))
    return pd.DataFrame(records)


def retrieval_summary(frame):
    # The equal-count test with >=2 options answers the question without awarding
    # credit for lengths that identify a unique sentence.
    meaningful = frame.loc[frame.selection.eq('same_word_count') & frame.candidates.gt(1)]
    key = pd.MultiIndex.from_frame(meaningful[['reader', 'sentence_id']])
    same_trials = frame.loc[frame.set_index(['reader', 'sentence_id']).index.isin(key)]
    parts = [
        frame.assign(evaluation='all_trials'),
        same_trials.assign(evaluation='length_group_has_alternatives'),
        same_trials.loc[same_trials.has_values].assign(evaluation='length_group_has_alternatives_nonzero'),
    ]
    return pd.concat(parts).groupby(['dataset', 'evaluation', 'selection'], as_index=False).agg(
        accuracy=('top1', 'mean'), guessing=('guessing', 'mean'),
        mean_candidates=('candidates', 'mean'), trials=('sentence_id', 'size'))


def save_retrieval(dataset, out):
    detail = retrieval(dataset)
    summary = retrieval_summary(detail)
    out = Path(out)
    atomic_csv(detail, str(out/f'{dataset.name}_retrieval_trials.csv'))
    atomic_csv(summary, str(out/f'{dataset.name}_retrieval_summary.csv'))
    return summary


def fixed_coverage(x):
    """Four fully observed words in source order, with or without their original positions."""
    full = np.all(x != 0, axis=-1)
    keep = full.sum(axis=1) >= FIXED_WORDS
    raw = x[keep]
    chosen = full[keep] & (full[keep].cumsum(axis=1) <= FIXED_WORDS)
    positioned = np.where(chosen[..., None], raw, 0)
    packed = np.zeros_like(raw)
    packed[:, :FIXED_WORDS] = raw[chosen].reshape(len(raw), FIXED_WORDS, raw.shape[-1])
    return keep, {'raw': raw, 'four_original_slots': positioned, 'four_fixed_slots': packed}
