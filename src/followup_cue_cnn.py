"""Run matched V4 cue interventions and pooled V4/V8 using the original CNN."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from followup_common import fit_network, set_seed
from followup_pooled import fitting_scales, pooled_groups
from followup_sentence_cues import Dataset, FIXED_WORDS, fixed_coverage
from followup_zuco_data import atomic_json, digest
from v4_independent_audit import heartbeat, score

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT/'configs/v4_low_lr_confirmation.json').read_text())
SEEDS = (45, 62)


def reader_folds(data):
    for i, reader in enumerate(data.reader_order):
        candidate = (i+1) % len(data.reader_order)
        if data.name == 'pooled':
            cohort = tuple(r for r in data.reader_order if r.split('/')[0] == reader.split('/')[0])
            validation = cohort[(cohort.index(reader)+1) % len(cohort)]
        else:
            validation = data.reader_order[candidate]
        test = data.reader == reader
        val = data.reader == validation
        yield reader.replace('/', '_'), ~(test | val), val, test


def sentence_folds(data, groups, venue):
    indices = np.array([groups[s] for s in data.sentence])
    for fold in range(5):
        test = indices == fold
        val = indices == (fold+1) % 5
        fit = ~(test | val)
        for idx in (fit, val, test):
            if set(venue[idx]) != {'teco','zuco'} or set(data.reader[idx]) != set(data.reader_order):
                raise ValueError(f'Fold {fold} needs both datasets and every reader in all three partitions.')
        yield str(fold), fit, val, test


def prepare_run(dataset, mode, out, venue=None, mapping=None):
    out = Path(out)
    groups, shared = {}, []
    if venue is None:
        venue = np.repeat(dataset.name, len(dataset.reader))
    if mode == 'ablation':
        keep, representations = fixed_coverage(dataset.x)
        dataset = Dataset(dataset.name, representations['raw'], dataset.reader[keep],
                          dataset.sentence[keep], dataset.target[keep], dataset.lengths, dataset.reader_order)
        venue = venue[keep]
        targets = {'real': dataset.target}
        seeds = (45,) if dataset.name == 'pooled' else SEEDS
    elif mode in ('v4', 'v8') and dataset.name == 'pooled':
        representations = {'raw': dataset.x}
        groups, arbitrary, shared = pooled_groups(dataset, venue)
        targets = {'real': dataset.target, 'arbitrary': np.array([arbitrary[s] for s in dataset.sentence])}
        seeds = SEEDS
    else:
        raise ValueError(f'Unsupported experiment: {dataset.name}/{mode}')
    folds = list(sentence_folds(dataset, groups, venue) if mode=='v8' else reader_folds(dataset))
    for fold, fit, val, test in folds:
        if not np.all(fit.astype(int)+val+test == 1):
            raise ValueError(f'{fold}: overlapping or incomplete indices.')
        for target in targets.values():
            if any(set(target[part]) != {0,1} for part in (fit,val,test)):
                raise ValueError(f'{fold}: a partition lost one of its two classes.')
    source_files = ['followup_cue_cnn.py', 'followup_sentence_cues.py', 'followup_pooled.py',
                    'followup_zuco_data.py', 'followup_neutral.py', 'data.py', 'model.py',
                    'followup_common.py', 'v4_independent_audit.py']
    metadata = dict(dataset=dataset.name, mode=mode, settings=CONFIG, seeds=seeds, fixed_words=FIXED_WORDS,
                    word_policy='first four positions with nonzero values in every channel' if mode=='ablation' else 'keep all observed trials',
                    scales='fit-only median absolute nonzero amplitude per dataset' if dataset.name=='pooled' else 'raw feature scale',
                    projection=mapping, n=len(dataset.reader), shared_stimulus_ids=shared,
                    rows=list(zip(venue.tolist(),dataset.reader.tolist(),dataset.sentence.tolist(),dataset.target.tolist())),
                    sentence_groups={str(s):f for s,f in groups.items()},
                    targets={k:v.tolist() for k,v in targets.items()},
                    sources={n:hashlib.sha256((ROOT/'src'/n).read_bytes()).hexdigest() for n in source_files},
                    representation_hashes={k:hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast('B')).hexdigest()
                                           for k,x in representations.items()})
    fingerprint = digest(metadata)
    manifest = out/'definition.json'
    if manifest.is_file():
        if digest(json.loads(manifest.read_text())) != fingerprint:
            raise ValueError(f'Existing experiment uses different data, code or settings: {out}')
    else:
        atomic_json(manifest, metadata)
    jobs = [(fold, seed, target, representation)
            for fold, *_ in folds for seed in seeds for target in targets for representation in representations]
    print(f'{dataset.name}/{mode}: {len(dataset.reader)} available trials, {len(jobs)} planned fits. Output: {out}', flush=True)
    return dataset, venue, folds, targets, representations, jobs, fingerprint, out


def verified_scores(pack, fingerprint, job, ids, y):
    if (pack['fingerprint'] != fingerprint or tuple(pack['job']) != job
            or pack['rows'] != ids.tolist() or pack['truth'] != y.tolist()):
        raise ValueError(f'{job}: saved trial keys or definition differ.')
    if digest(pack['predictions']) != pack['prediction_digest']:
        raise ValueError(f'{job}: saved predictions fail their content check.')
    return {k:score(y,p) for k,p in pack['predictions'].items()}


def run(state, verify_only=False):
    dataset, venue, folds, targets, representations, jobs, fingerprint, out = state
    if not verify_only:
        import tensorflow as tf
        from model import build_cnn
        if not tf.config.list_physical_devices('GPU'):
            raise RuntimeError('Select a Colab GPU for CNN training.')
    groups = {key:(fit,val,test) for key,fit,val,test in folds}
    frames = []
    for number, job in enumerate(jobs, 1):
        fold, seed, target, representation = job
        fit, val, test = groups[fold]
        rows = np.flatnonzero(test)
        y = targets[target]
        path = out/'fits'/('_'.join(map(str,job))+'.json')
        if not path.is_file():
            if verify_only:
                raise FileNotFoundError(path)
            x = representations[representation]
            scales = {}
            if dataset.name == 'pooled':
                scales = fitting_scales(representations['raw'], venue, fit)
                x = x / np.array([scales[n] for n in venue],dtype=x.dtype)[:,None,None]
            tf.keras.backend.clear_session()
            set_seed(seed)
            model = build_cnn((*x.shape[1:],1),lr=CONFIG['learning_rate'])
            print(f'{number}/{len(jobs)} training {job}',flush=True)
            with heartbeat(str(job)):
                model, _, checkpoint = fit_network(model,x[fit,...,None],y[fit],x[val,...,None],y[val],CONFIG)
            predictions = {'retrained': model.predict(x[test,...,None],verbose=0).tolist()}
            if representation == 'raw' and len(representations)>1:
                for name, features in representations.items():
                    if name == 'raw':
                        continue
                    transformed = features[test]
                    if scales:
                        transformed = transformed / np.array([scales[n] for n in venue[test]],dtype=x.dtype)[:,None,None]
                    predictions[f'raw_model_on_{name}'] = model.predict(transformed[...,None],verbose=0).tolist()
            prior = {n:int(y[fit & (venue==n)].mean() > .5) for n in np.unique(venue)}
            predictions['fit_dataset_majority'] = np.eye(2)[[prior[n] for n in venue[test]]].tolist()
            atomic_json(path,dict(fingerprint=fingerprint,job=job,rows=rows.tolist(),truth=y[test].tolist(),
                                  predictions=predictions,prediction_digest=digest(predictions),checkpoint=checkpoint,
                                  scales=scales,tensorflow=tf.__version__,numpy=np.__version__))
        saved = json.loads(path.read_text())
        verified_scores(saved,fingerprint,job,rows,y[test])
        print(f'{number}/{len(jobs)} verified {job}',flush=True)
        for key, probabilities in saved['predictions'].items():
            if key=='fit_dataset_majority' and representation!='raw':
                continue
            label = representation if key=='retrained' else key
            p = np.asarray(probabilities)
            frames.append(pd.DataFrame(dict(dataset=venue[test],reader=dataset.reader[test],
                sentence_id=dataset.sentence[test],target=target,seed=seed,view=label,
                truth=y[test],negative=p[:,0],positive=p[:,1])))
    predictions = pd.concat(frames,ignore_index=True)
    if predictions.duplicated(['reader','sentence_id','seed','target','view']).any():
        raise ValueError('Duplicate evaluation example within a run.')
    results = []
    for (name,reader,seed,target,view), group in predictions.groupby(['dataset','reader','seed','target','view']):
        results.append(dict(dataset=name,reader=reader,seed=int(seed),target=target,view=view,
                            **score(group.truth,group[['negative','positive']])))
    per_reader = pd.DataFrame(results)
    all_data = per_reader.assign(dataset='all_readers') if dataset.name=='pooled' else per_reader.iloc[:0]
    summary = pd.concat([per_reader,all_data]).groupby(['dataset','target','view'],as_index=False).agg(
        macro_f1=('macro_f1','mean'),correct=('correct','sum'),n_test=('n_test','sum'),
        collapsed=('collapsed','sum'))
    summary['accuracy'] = summary.correct/summary.n_test
    per_reader.to_csv(out/'scores_by_reader.csv',index=False)
    summary.to_csv(out/'summary.csv',index=False)
    print(summary.round(3).to_string(index=False),flush=True)
    return summary
