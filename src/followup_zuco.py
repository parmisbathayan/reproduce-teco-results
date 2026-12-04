"""ZuCo replication of the post-presentation V4/V8 measurements. No model weights are persisted."""
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from followup_zuco_data import (
    BANDS, READERS, atomic_json, digest, jobs, partition, prepare, sentence_plan, target_key,
)
from followup_common import fit_network
from v4_independent_audit import fit_independent, heartbeat, score, set_seed

SETTINGS = {'epochs': 100, 'start_epoch': 10, 'patience': 40, 'batch_size': 64,
            'lr': .0001, 'loss': 'binary_crossentropy', 'checkpoint': 'validation_macro_f1'}


def scores_by_reader(readers, seeds, truth, probabilities):
    records = []
    for seed in sorted(set(seeds)):
        for r in sorted(set(readers)):
            take = (readers == r) & (seeds == seed)
            if not np.any(take):
                raise ValueError('Empty reader/seed evaluation')
            records.append({'reader': READERS[r], 'seed': int(seed), **score(truth[take], probabilities[take])})
    correct = sum(x['correct'] for x in records)
    n = sum(x['n_test'] for x in records)
    return {'mean_reader_seed_macro_f1': np.mean([x['macro_f1'] for x in records]).item(),
            'correct': correct, 'n': n, 'accuracy': correct/n,
            'one_class_predictions': sum(x['collapsed'] for x in records), 'by_reader_seed': records}


def zero_diagnostic(readers, sentences, ids, real, zero):
    predictions = np.empty(len(readers), dtype=int)
    for r in range(len(READERS)):
        fit = (readers != r) & (readers != (r+1) % len(READERS))
        for flag in (False, True):
            labels = real[sentences[fit & (zero == flag)]]
            if not len(labels):
                labels = real[sentences[fit]]
            predictions[(readers == r) & (zero == flag)] = int(labels.sum() > len(labels)/2)
    repeats = {str(ids[s]): [READERS[i] for i in readers[(sentences == s) & zero]]
               for s in np.unique(sentences[zero])}
    return {'observed_all_zero_count': int(zero.sum()), 'observed_trials': int(len(zero)),
            'observed_zero_by_sentiment': np.bincount(real[sentences[zero]], minlength=2).tolist(),
            'same_sentence_zero_in_multiple_readers': {s: c for s,c in repeats.items() if len(c) >= 2},
            'zero_flag_only': scores_by_reader(readers, np.zeros(len(readers), int),
                                               real[sentences], np.eye(2)[predictions]),
            'decision_rule': 'Fit class majority per zero flag on the 10 fit readers; use training majority for unseen flag; ties negative.'}


def preflight(cache, labels, out):
    X, readers, sentences, ids, real, availability = prepare(cache, labels)
    groups, targets = sentence_plan(real)
    zero = ~np.any(X != 0, axis=(1, 2))
    job_plan = []
    for job in jobs():
        counts = {}
        for role, indices in zip(('fit', 'validation', 'test'), partition(job, readers, sentences, groups, zero)):
            y = targets[target_key(job)][sentences[indices]]
            if set(y) != {0, 1}:
                raise ValueError(f'{job}: one class missing from a partition')
            counts[role] = dict(trials=len(indices), sentences=len(set(sentences[indices])),
                                readers=len(set(readers[indices])), class_counts=np.bincount(y).tolist())
        job_plan.append(dict(zip(('protocol', 'split', 'seed', 'target'), job), **counts))
    src = Path(__file__).resolve().parent
    source_hashes = {name: hashlib.sha256((src/name).read_bytes()).hexdigest() for name in
                     ['followup_zuco_data.py', 'followup_zuco.py', 'followup_common.py',
                      'v4_independent_audit.py', 'model.py']}
    definition = {
        'dataset': 'ZuCo 1.0 SR, positive vs negative, all 263 signed sentence IDs',
        'settings': SETTINGS, 'bands': BANDS, 'readers': READERS, 'shape': X.shape[1:],
        'feature': 'per-electrode root-sum-square of eight TRT band amplitudes (broadband proxy)',
        'absent_trial': 'excluded; recorded zero retained except nonzero audit',
        'missing_electrode': 'zero when any band missing; retain 105 electrode positions',
        'split_seed': 20261102, 'v8_mapping_seed': 908172, 'nonzero_mapping_seed': 20261103,
        'group_roles': 'V8 tests group i, validates next group, trains on the other three',
        'source_hashes': source_hashes, 'labels_sha256': hashlib.sha256(Path(labels).read_bytes()).hexdigest(),
        'X_sha256': hashlib.sha256(memoryview(X).cast('B')).hexdigest(),
        'row_keys_sha256': digest(np.column_stack([readers, ids[sentences]]).tolist()),
        'sentence_plan': [{'sentence_id': int(sid), 'group': int(groups[i]),
                           **{k: int(v[i]) for k,v in targets.items()}} for i, sid in enumerate(ids)],
    }
    out = Path(out)
    run_hash = digest(definition)
    manifest = out / 'definition.json'
    if manifest.is_file() and digest(json.loads(manifest.read_text())) != run_hash:
        raise ValueError('Result folder already holds a different source, data or plan. Use a separate folder.')
    atomic_json(manifest, definition)
    audit = zero_diagnostic(readers, sentences, ids, real, zero)
    audit['sentence_ids_absent_from_all_readers'] = sorted(set(ids.tolist()) - set(ids[sentences].tolist()))
    atomic_json(out/'availability.json', availability)
    atomic_json(out/'zero_diagnostic.json', audit)
    atomic_json(out/'fit_plan.json', job_plan)
    print(f"{len(ids)} sentences, {len(READERS)} readers, {len(X)} recorded examples, {int(zero.sum())} zero.")
    print('Absent trial counts:', {r: len(a['absent_cache_ids']) for r,a in availability.items()})
    print('Sentence IDs absent from every reader:', audit['sentence_ids_absent_from_all_readers'])
    print('Word/text reconstruction differences:', {
        r: len(a['word_text_reconstruction_differs_from_label_csv_ids']) for r,a in availability.items()})
    print('Zero-flag-only mean macro-F1:', round(audit['zero_flag_only']['mean_reader_seed_macro_f1'], 4))
    return X, readers, sentences, ids, groups, targets, zero, out, run_hash


def job_path(out, job):
    protocol, split, seed, target = job
    return out/'jobs'/f'{protocol}_{split}_{seed}_{target}.json'


def check_file(obj, run_hash, job, test, truth, reader_codes, sentence_ids):
    if (obj['run_hash'] != run_hash or tuple(obj['job']) != job or obj['row'] != test.tolist()
            or obj['truth'] != truth.tolist() or obj['reader'] != reader_codes
            or obj['sentence_id'] != sentence_ids.tolist()):
        raise ValueError(f'{job}: saved predictions do not match the preflight definition')
    probabilities = np.asarray(obj['probabilities'])
    if score(truth, probabilities) != obj['score'] or digest(obj['probabilities']) != obj['probability_hash']:
        raise ValueError(f'{job}: saved probabilities/scores disagree')
    return probabilities


def train(state, protocols=('v4','v8','nonzero')):
    import pandas as pd
    import sklearn
    import tensorflow as tf
    from model import build_cnn
    if not tf.config.list_physical_devices('GPU'):
        raise RuntimeError('CNN training requires an active Colab GPU. CPU is sufficient for preflight.')
    X, readers, sentences, ids, groups, targets, zero, out, run_hash = state
    selected = [j for j in jobs() if j[0] in protocols]
    if not selected:
        raise ValueError('Select at least one protocol')
    runtime = {'python': sys.version.split()[0], 'tensorflow': tf.__version__, 'numpy': np.__version__,
               'pandas': pd.__version__, 'sklearn': sklearn.__version__}
    for num, job in enumerate(selected, 1):
        fit, val, test = partition(job, readers, sentences, groups, zero)
        y = targets[target_key(job)][sentences]
        reader_codes, sentence_ids = [READERS[r] for r in readers[test]], ids[sentences[test]]
        path = job_path(out, job)
        if path.is_file():
            prior = json.loads(path.read_text())
            check_file(prior, run_hash, job, test, y[test], reader_codes, sentence_ids)
            print(f'{num}/{len(selected)} verified {path.stem}', flush=True)
            continue
        tf.keras.backend.clear_session()
        set_seed(job[2])
        model = build_cnn((*X.shape[1:], 1), lr=SETTINGS['lr'])
        print(f'{num}/{len(selected)} training {path.stem}', flush=True)
        with heartbeat(path.stem):
            arrays = (X[fit,...,None], y[fit], X[val,...,None], y[val])
            if job[0] == 'nonzero':
                history, checkpoint = fit_independent(model, *arrays, SETTINGS)
            else:
                model, frame, checkpoint = fit_network(model, *arrays, SETTINGS)
                history = frame.to_dict('records')
        probabilities = model.predict(X[test,...,None], verbose=0).tolist()
        result = {'job': job, 'run_hash': run_hash, 'runtime': runtime,
                  'parameter_count': model.count_params(), 'row': test.tolist(), 'truth': y[test].tolist(),
                  'reader': reader_codes, 'sentence_id': sentence_ids.tolist(),
                  'score': score(y[test], probabilities), 'probabilities': probabilities,
                  'probability_hash': digest(probabilities), 'checkpoint': checkpoint, 'history': history}
        atomic_json(path, result)
        check_file(json.loads(path.read_text()), run_hash, job, test, y[test], reader_codes, sentence_ids)


def summarize(state, protocols=('v4','v8','nonzero')):
    X, readers, sentences, ids, groups, targets, zero, out, run_hash = state
    packets = defaultdict(list)
    runtimes = {}
    selected = [j for j in jobs() if j[0] in protocols]
    if not selected:
        raise ValueError('Select at least one protocol')
    for job in selected:
        path = job_path(out, job)
        if not path.is_file():
            raise ValueError(f'Incomplete run: {path.name} missing. Resume training first.')
        obj = json.loads(path.read_text())
        runtimes[digest(obj['runtime'])] = obj['runtime']
        fit, _, test = partition(job, readers, sentences, groups, zero)
        labels = targets[target_key(job)][sentences]
        truth = labels[test]
        p = check_file(obj, run_hash, job, test, truth, [READERS[r] for r in readers[test]], ids[sentences[test]])
        majority = int(labels[fit].mean() > 0.5)
        packets[job[0],job[3]].append((test, np.full(len(test), job[2]), truth, p,
                                     np.tile(np.eye(2)[majority], (len(test), 1))))
    summary = {}
    for (protocol, target), chunks in packets.items():
        row, seed, truth, p, baseline = (np.concatenate(parts) for parts in zip(*chunks))
        allowed = np.flatnonzero(~zero if protocol == 'nonzero' else np.ones(len(zero), bool))
        for k in set(seed):
            if not np.array_equal(np.sort(row[seed == k]), allowed):
                raise ValueError(f'{protocol}/{target}: incomplete or duplicate out-of-fold test predictions')
        key = f'{protocol}_{target}'
        summary[key] = scores_by_reader(readers[row], seed, truth, p)
        summary[key+'_training_majority'] = scores_by_reader(readers[row], seed, truth, baseline)
        if protocol != 'nonzero':
            # V4 only rescored; the exact same reader/sentence/seed keys are used by both protocols.
            for g in range(5):
                mask = groups[sentences[row]] == g
                summary[f'{key}_group_{g}'] = scores_by_reader(readers[row[mask]], seed[mask], truth[mask], p[mask])
    summary['verified_fits'] = len(selected)
    summary['runtime_versions_observed'] = list(runtimes.values())
    summary['zero_flag_only'] = json.loads((out/'zero_diagnostic.json').read_text())['zero_flag_only']
    summary['comparisons'] = {
        'positive_means_higher_shared_sentence_score': {
            group: summary['v4_real'+suffix]['mean_reader_seed_macro_f1'] -
                   summary['v8_real'+suffix]['mean_reader_seed_macro_f1']
            for group, suffix in [('all_sentences',''), ('fixed_fold_0','_group_0')]
            if {'v4', 'v8'} <= set(protocols)},
        'arbitrary_labels': 'V4 mapping per seed, V8 one group-preserving mapping, nonzero one global mapping. Descriptive controls.',
        'interpretation': 'V4 and V8 change reader and sentence familiarity and training composition together. Their contrast alone cannot identify a reader effect.',
    }
    filename = 'summary.json' if len(selected) == sum(1 for _ in jobs()) else 'summary_' + '_'.join(protocols) + '.json'
    atomic_json(out/filename, summary)
    for key in ['v4_real_group_0','v8_real_group_0','v4_real','v4_arbitrary','v8_real','v8_arbitrary',
                'nonzero_real','nonzero_arbitrary','zero_flag_only']:
        if key not in summary:
            continue
        v = summary[key]
        print(f"{key:22} mean macro-F1 {v['mean_reader_seed_macro_f1']:.4f}   {v['correct']}/{v['n']} correct")
    return summary
