"""Read the verified ZuCo SR word-EEG cache and build sentence-level split metadata."""
import csv
import hashlib
import json
import os
import random
import re
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

READERS = tuple('ZAB ZDM ZDN ZGW ZJM ZJN ZJS ZKB ZKH ZKW ZMG ZPH'.split())
BANDS = ['t1', 't2', 'a1', 'a2', 'b1', 'b2', 'g1', 'g2']
N_WORDS, N_CHANNELS = 49, 105


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as f:
        json.dump(obj, f, allow_nan=False, separators=(',', ':'))
        temporary = f.name
    os.replace(temporary, path)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def sentence_key(text):
    return re.sub('[^a-z0-9]+', ' ', text.lower()).strip()


def labels_from_file(path):
    with open(path, encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    labels = {int(r['sentence_id']): int(r['sentiment_label']) for r in rows}
    texts = {int(r['sentence_id']): sentence_key(r['sentence']) for r in rows}
    if (len(labels) != len(rows) or len(set(texts.values())) != len(rows) or '' in texts.values()
            or Counter(labels.values()) != {-1: 123, 0: 137, 1: 140}):
        raise ValueError('Expected the corrected 400 unique ZuCo SR sentence labels.')
    return labels, texts


def band_vectors(features):
    """Root-sum-square across eight bands (per word and electrode); no reader/word averaging."""
    if features.ndim != 3 or features.shape[1:] != (len(BANDS), N_CHANNELS):
        raise ValueError(f'Unexpected ZuCo TRT array shape {features.shape}')
    if np.isinf(features).any():
        raise ValueError('Infinite band amplitudes in the cache.')
    valid = np.isfinite(features).all(axis=1)
    values = np.sqrt(np.square(np.nan_to_num(features, nan=0.).astype(np.float64)).sum(axis=1))
    vectors = np.where(valid, values, 0).astype(np.float32)
    if not np.isfinite(vectors).all():
        raise ValueError('Band combination exceeds the float32 range.')
    return vectors, valid


def prepare(cache, labels_path):
    cache = Path(cache)
    info = json.loads((cache / 'word_eeg_summary.json').read_text())
    if (info.get('measure') != 'TRT' or info.get('bands') != BANDS or info.get('n_channels') != 105
            or set(info.get('subjects', [])) != set(READERS)):
        raise ValueError('Expected the existing complete SR TRT word cache (12 readers, eight bands × 105 channels).')
    labels, texts = labels_from_file(labels_path)
    ids = np.array(sorted(i for i, y in labels.items() if y != 0))
    index = {int(s): i for i, s in enumerate(ids)}
    X, readers, sentences, availability, seen_hashes = [], [], [], {}, {}
    word_sequences = {}
    for r, reader in enumerate(READERS):
        with np.load(cache / f'{reader}.npz', allow_pickle=False) as data:
            sentence_ids = data['sentence_id']
            target = data['label']
            offsets = data['offsets']
            features = data['features']
            words = data['words']
            if (sentence_ids.ndim != 1 or len(set(sentence_ids.tolist())) != len(sentence_ids)
                    or target.shape != sentence_ids.shape
                    or not np.issubdtype(sentence_ids.dtype, np.integer) or not np.issubdtype(offsets.dtype, np.integer)
                    or offsets.shape != (len(sentence_ids)+1,) or offsets[0] != 0 or offsets[-1] != len(features)
                    or np.any(np.diff(offsets) < 0) or len(words) != len(features)
                    or list(data['sample_id']) != [f'{reader}_{s:04d}' for s in sentence_ids]):
                raise ValueError(f'{reader}: invalid cache identity or word offsets')
            if any(labels.get(int(s)) != y for s, y in zip(sentence_ids, target)):
                raise ValueError(f'{reader}: cache labels disagree with the corrected labels')
            vectors, valid = band_vectors(features)
            missing_ids = sorted(set(index) - set(sentence_ids.tolist()))
            recorded_zero = []
            text_discrepancies = []
            valid_pairs = total_pairs = 0
            for j in np.argsort(sentence_ids):
                sid = int(sentence_ids[j])
                if sid not in index:
                    continue
                lo, hi = offsets[j:j+2]
                tokens = tuple(str(word) for word in words[lo:hi])
                if word_sequences.setdefault(sid, tokens) != tokens:
                    raise ValueError(f'{reader}/{sid}: word sequence differs across readers.')
                # The canonical cache joins the original sentence field. Reconstructed
                # word strings can differ in tokenization, so record rather than override.
                if sentence_key(' '.join(tokens)).replace(' ', '') != texts[sid].replace(' ', ''):
                    text_discrepancies.append(sid)
                if hi - lo > N_WORDS:
                    raise ValueError(f'{reader}/{sid} has {hi-lo} words; review before truncating.')
                trial = np.zeros((N_WORDS, N_CHANNELS), dtype=np.float32)
                trial[:hi-lo] = vectors[lo:hi]
                valid_pairs += int(valid[lo:hi].sum())
                total_pairs += int((hi-lo) * N_CHANNELS)
                if np.any(trial):
                    h = hashlib.sha256(trial.tobytes()).hexdigest()
                    if h in seen_hashes:
                        raise ValueError(f'Duplicate nonzero input: {seen_hashes[h]} and {reader}/{sid}')
                    seen_hashes[h] = (reader, int(sid))
                else:
                    recorded_zero.append(int(sid))
                X.append(trial)
                readers.append(r)
                sentences.append(index[sid])
            if not valid_pairs or len(recorded_zero) + len(missing_ids) == len(ids):
                raise ValueError(f'{reader}: no usable EEG; inspect the input cache.')
            availability[reader] = {'absent_cache_ids': missing_ids, 'observed_zero_ids': recorded_zero,
                                    'word_text_reconstruction_differs_from_label_csv_ids': text_discrepancies,
                                    'actual_word_electrodes_missing_a_band': total_pairs-valid_pairs,
                                    'actual_word_electrodes': total_pairs}
    return (np.stack(X), np.array(readers), np.array(sentences), ids,
            np.array([int(labels[s] == 1) for s in ids]), availability)


def sentence_plan(y):
    """Five deterministic groups, stratified by sentiment. Freeze one V8 mapping within groups."""
    rng = np.random.default_rng(20261102)
    group = np.full(len(y), -1)
    for value in (0, 1):
        chunks = np.array_split(rng.permutation(np.flatnonzero(y == value)), 5)
        for i, chunk in enumerate(chunks):
            group[chunk] = i
    shuffled = y.copy()
    mapping = random.Random(908172)
    for fold in range(5):
        rows = np.flatnonzero(group == fold)
        values = y[rows].tolist()
        mapping.shuffle(values)
        shuffled[rows] = values
    nonzero = y.tolist()
    random.Random(20261103).shuffle(nonzero)
    return group, {'real': y, 'v8_arbitrary': shuffled, 'nonzero_arbitrary': np.array(nonzero),
                   **{f'v4_arbitrary_{seed}': np.random.default_rng(seed).permutation(y) for seed in (45, 62)}}


def jobs():
    for protocol, seeds in [('v4', (45, 62)), ('v8', (45, 62)), ('nonzero', (11, 23, 37))]:
        for split in range(5 if protocol == 'v8' else len(READERS)):
            for seed in seeds:
                for target in ['real', 'arbitrary']:
                    yield (protocol, split, seed, target)


def partition(job, readers, sentences, groups, zero):
    protocol, split, seed, label = job
    if protocol == 'v8':
        test = groups[sentences] == split
        val = groups[sentences] == (split + 1) % 5
    else:
        test = readers == split
        val = readers == (split + 1) % len(READERS)
    eligible = ~zero if protocol == 'nonzero' else np.ones(len(readers), dtype=bool)
    fit, val, test = [np.flatnonzero(eligible & x) for x in (~(val | test), val, test)]
    if protocol == 'v8':
        if any(set(readers[k]) != set(range(len(READERS))) for k in (fit, val, test)):
            raise ValueError(f'{job}: missing reader in a seen-reader partition')
        split_units = [set(sentences[k]) for k in (fit, val, test)]
    elif not set(sentences[test]) <= set(sentences[fit]):
        raise ValueError(f'{job}: some intended shared test sentences are absent from training')
    else:
        split_units = [set(readers[k]) for k in (fit, val, test)]
    if any(split_units[a] & split_units[b] for a, b in ((0, 1), (0, 2), (1, 2))):
        raise ValueError(f'{job}: leakage across split units')
    return fit, val, test


def target_key(job):
    protocol, _, seed, target = job
    if target == 'real':
        return 'real'
    return f'v4_arbitrary_{seed}' if protocol == 'v4' else f'{protocol}_arbitrary'
