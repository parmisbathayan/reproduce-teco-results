"""TeCo stimulus/measurement confound audit using the historical V4 and V8 splits."""
import argparse
import hashlib
import json
import subprocess
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from data import PARTICIPANTS, _norm, _read_subject, load_labels
from followup_common import atomic_csv, atomic_json
from followup_neutral import load_all
from v7_unseen_sentences import make_sentence_plan
from v8_sentence_cv import make_folds

ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = ROOT / 'configs/v8_seen_readers_unseen_sentences.json'
CV_CONFIG = ROOT / 'configs/v8_sentence_cv.json'


def text_descriptors(sentence):
    return dict(text_words=len(sentence.split()), text_characters=len(_norm(sentence)),
                punctuation=sum(unicodedata.category(c).startswith('P') for c in sentence))


def inventory(trt_dir, labels_csv):
    labels = load_labels(labels_csv)
    if labels.key.duplicated().any() or not labels.sentiment_label.isin([-1, 0, 1]).all():
        raise ValueError('Expected unique normalized stimulus text and three TeCo labels.')
    label_lookup = labels.set_index('key').sentiment_label
    control_lookup = labels.set_index('key').control
    reference = {}
    records = []
    for name, reader in PARTICIPANTS:
        trials = _read_subject(trt_dir, name)
        current = {int(t['sentenceId']): (_norm(t['persian_sentence']), text_descriptors(t['persian_sentence']))
                   for t in trials.values()}
        if len(trials) != len(current) or set(current) != set(range(1, 166)):
            raise ValueError(f'{reader}: missing or duplicate sentence ID.')
        if reference and current != reference:
            raise ValueError(f'{reader}: sentence text or descriptive lengths disagree across readers.')
        reference = current
        for trial in trials.values():
            sid = int(trial['sentenceId'])
            slots = list(trial['word'])
            if any(not isinstance(i, (int, np.integer)) or not 0 <= i < 49 for i in slots):
                raise ValueError(f'{reader}/{sid}: unexpected word-slot index.')
            fixes = [int(w['nFixations']) for w in trial['word'].values()]
            records.append(dict(participant=reader, sentence_id=sid, source_word_slots=len(slots),
                                block=int(trial['block']), block_index=int(trial['blockIndex']),
                                fixation_count=sum(fixes), fixated_entries=sum(n>0 for n in fixes)))
    texts = {sid: t for sid, (t, _) in reference.items()}
    sentences = pd.DataFrame([dict(sentence_id=sid, sentiment=int(label_lookup.loc[t]), control=int(pd.notna(control_lookup.loc[t])), **d)
                              for sid, (t, d) in sorted(reference.items())])
    return sentences, pd.DataFrame(records), texts


def measurement_features(x):
    observed = x != 0
    slot = observed.any(axis=-1)
    count = slot.sum(axis=-1)
    extent = (slot * np.arange(1, x.shape[-2] + 1)).max(axis=-1)
    coverage = observed.mean(axis=-2)
    channel_counts = observed.sum(axis=-2)
    signal = np.divide(x.sum(axis=-2), channel_counts, out=np.zeros_like(coverage), where=channel_counts != 0)
    scalar = np.column_stack([count == 0, count, extent, extent-count, observed.mean(axis=(-2, -1))])
    return scalar, np.column_stack([slot, coverage]), signal


def splits(readers, groups, ids):
    for i in range(len(readers)):
        k = len(ids)
        person = np.repeat(np.arange(len(readers)), k)
        validation = (i+1) % len(readers)
        yield 'V4', readers[i], (person != i) & (person != validation), person == validation, person == i
    group = np.tile(groups, len(readers))
    for i in range(5):
        validation = (i+1) % 5
        yield 'V8', str(i), (group != i) & (group != validation), group == validation, group == i


def ridge_predict(features, target, train, test):
    """Fixed ridge, squared loss, unpenalized intercept. No validation tuning."""
    mu = features[train].mean(axis=0)
    sd = features[train].std(axis=0)
    sd[sd < 1e-8] = 1
    z = (features[train]-mu)/sd
    mean = target[train].mean(axis=0)
    # Regularization multiplies the mean squared loss (independent of fit size).
    beta = np.linalg.solve(z.T@z + np.eye(z.shape[1])*len(z)*0.01, z.T@(target[train]-mean))
    return (features[test]-mu)/sd@beta + mean


def macro_f1(y, pred, weights=None):
    weights = np.ones(len(y)) if weights is None else np.asarray(weights)
    y, pred = np.asarray(y), np.asarray(pred)
    scores = []
    for cls in (0, 1):
        denom = weights[y == cls].sum() + weights[pred == cls].sum()
        scores.append(2*weights[(y == cls) & (pred == cls)].sum()/denom if denom else 0)
    return float(np.mean(scores))


def length_weights(sentences):
    """Equal total weight per label within each exact word length in common support."""
    counts = sentences.groupby(['text_words', 'sentiment']).size().unstack(fill_value=0)
    support = counts.min(axis=1)
    return {row.sentence_id: float(support[row.text_words]/counts.loc[row.text_words, row.sentiment])
            for row in sentences.itertuples()}


def associations(frame):
    """One row per sentence before every permutation, average measurements over readers."""
    properties = list(frame.columns.drop(['sentence_id', 'sentiment']))
    results = []
    for target_name, subset, positive in [('polarity', frame[frame.sentiment != 0], 1),
                                           ('neutral_vs_non_neutral', frame, 0)]:
        # Missing columns for the neutral task can arise when CNN properties are only
        # available for polarity trials. Report only completely observed properties.
        subset = subset.dropna(axis=1)
        props = [p for p in properties if p in subset]
        vals = subset[props].to_numpy(float)
        labels = subset.sentiment.to_numpy() == positive
        effect = vals[labels].mean(axis=0)-vals[~labels].mean(axis=0)
        rng = np.random.default_rng(20261204)
        extreme = np.zeros(len(props), int)
        for _ in range(1999):
            perm = rng.permutation(labels)
            diff = vals[perm].mean(axis=0)-vals[~perm].mean(axis=0)
            extreme += np.abs(diff) >= np.abs(effect)-1e-12
        p = (1+extreme)/2000
        order = np.argsort(p)
        holm = np.empty(len(p))
        holm[order] = np.minimum(1, np.maximum.accumulate(p[order]*np.arange(len(p), 0, -1)))
        for j, prop in enumerate(props):
            results.append(dict(target=target_name, property=prop, sentences=len(labels),
                                positive_group_mean=vals[labels, j].mean(), other_group_mean=vals[~labels, j].mean(),
                                difference=effect[j], permutation_p=p[j], holm_p_within_target=holm[j]))
    return pd.DataFrame(results)


def summarize(frame, strata_weights):
    rows = []
    keys = ['protocol','target','representation','seed','participant']
    for group, f in frame.groupby(keys):
        w = f.sentence_id.map(strata_weights).to_numpy()
        rows.append(dict(zip(keys,group), examples=len(f), macro_f1=macro_f1(f.true_label, f.predicted_label),
                         exact_length_balanced_macro_f1=macro_f1(f.true_label,f.predicted_label,w)
                         if np.any(w) and group[1]=='sentiment' else np.nan,
                         common_support_macro_f1=macro_f1(f.true_label[w>0], f.predicted_label[w>0]) if np.any(w) else np.nan,
                         common_support_examples=int((w>0).sum()), accuracy=(f.true_label==f.predicted_label).mean()))
    return pd.DataFrame(rows)


def historical_cnn(base, ids, readers, labels, plans):
    from v8_sentence_cv import score_v4_files
    output, missing = [], []
    v4 = base/'v4_low_lr_confirmation_45_62'
    v8 = base/'v8_sentence_cv_5fold_45_62'/'out_of_fold_predictions.csv'
    v4_predictions = [v4/'predictions'/f'subject_val_macro_f1_lr_0.0001_seed_{s}_{r}.csv'
                      for s in (45,62) for r in readers]
    missing_v4 = [str(path) for path in [v4/'fold_metrics.csv', *v4_predictions] if not path.is_file()]
    if not missing_v4:
        score_v4_files(v4, readers, plans[0])  # verifies all full110 files against saved metrics
        rows = [pd.read_csv(path) for path in v4_predictions]
        output.append(pd.concat(rows).assign(protocol='V4',target='sentiment'))
    else:
        missing.extend(missing_v4)
    if v8.is_file():
        data = pd.read_csv(v8)
        data = data[data.condition.eq('sentiment')].copy()
        groups = {r['sentence_id']:i for i,p in enumerate(plans) for r in p if r['partition']=='unseen_test'}
        if (len(data)!=len(ids)*len(readers)*2 or data.duplicated(['participant','seed','sentence_id']).any()
                or set(data.participant)!=set(readers) or set(data.seed)!={45,62}
                or not np.array_equal(data.true_label,data.sentence_id.map(dict(zip(ids,labels))))
                or not np.array_equal(data.sentence_fold,data.sentence_id.map(groups))):
            raise ValueError('V8 saved predictions do not cover matching sentences, readers, and folds.')
        probs=data[['probability_negative','probability_positive']].to_numpy()
        if (not np.isfinite(probs).all() or (probs<0).any() or (probs>1).any()
                or not np.allclose(probs.sum(axis=1),1,atol=1e-5) or not np.array_equal(data.predicted_label,probs.argmax(axis=1))):
            raise ValueError('V8 probability validation failed.')
        output.append(data.assign(protocol='V8',target='sentiment'))
    else:
        missing.append(str(v8))
    return [d.assign(representation='original_raw_CNN') for d in output], missing


def prep(args, include_neutral_measurements=False):
    all_sent, word_slots, texts = inventory(args.trt_dir, args.labels_csv)
    all_x, sentiment, all_ids = load_all(Path(args.trt_dir), Path(args.labels_csv))
    readers = [code for _, code in PARTICIPANTS]
    keep = sentiment != 0
    X, y, ids = all_x[:, keep], (sentiment[keep] == 1).astype(int), all_ids[keep]
    if X.shape != (12,110,49,126) or not np.isfinite(X).all() or list(np.bincount(y)) != [55,55]:
        raise ValueError('Unexpected TeCo input dimensions, values or binary labels.')
    s = all_sent.set_index('sentence_id').loc[ids].reset_index()
    if not np.array_equal(s.sentiment.to_numpy()==1, y):
        raise ValueError('Binary sentiment alignment differs.')
    config = json.loads(BASE_CONFIG.read_text())
    anchor = make_sentence_plan(y, ids, [texts[i] for i in ids], config)
    plans = make_folds(anchor, json.loads(CV_CONFIG.read_text()))
    groupmap = {r['sentence_id']:i for i,p in enumerate(plans) for r in p if r['partition']=='unseen_test'}
    groups = np.array([groupmap[i] for i in ids])
    sample_ids, features, sentences = (all_ids, all_x, all_sent) if include_neutral_measurements else (ids, X, s)
    meta = pd.DataFrame(dict(participant=np.repeat(readers,len(sample_ids)),sentence_id=np.tile(sample_ids,len(readers))))
    meta = meta.merge(sentences,on='sentence_id',validate='many_to_one',sort=False).merge(
        word_slots,on=['participant','sentence_id'],validate='one_to_one',sort=False)
    if not (np.array_equal(meta.sentence_id, np.tile(sample_ids, len(readers)))
            and np.array_equal(meta.participant, np.repeat(readers, len(sample_ids)))):
        raise ValueError('Trial descriptors do not align with the CNN inputs.')
    x = features.reshape(-1,49,126)
    scalar, mask, signal = measurement_features(x)
    names = ['all_zero','visible_word_slots','last_visible_slot','internal_empty_slots','nonzero_fraction']
    meta[names] = scalar
    return all_sent, s, meta, x, mask, signal, anchor, plans, list(splits(readers,groups,ids)), readers, ids, y


def cpu_audit(args, data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    all_sent, s, all_meta, _, all_mask, all_signal, anchor, plans, partitions, readers, ids, y = data
    out=args.out
    def save(df,name): atomic_csv(df,str(out/name))
    if args.raw_root:
        from followup_recording_duration import collect, summarize as duration_summary
        observations = collect(args.raw_root, args.trt_dir, args.labels_csv)
        durations = pd.DataFrame(observations, columns=['participant','sentence_id','label','words','reading_seconds','last_slot'])
        all_meta = all_meta.merge(durations[['participant','sentence_id','reading_seconds']],
                                  validate='one_to_one', on=['participant','sentence_id'], sort=False)
        if len(all_meta) != len(observations):
            raise ValueError('Incomplete join between raw duration and word features.')
        atomic_json(duration_summary(observations),str(out/'recording_duration_summary.json'))
    save(all_meta,'trial_properties.csv')
    cols=['block','block_index','fixation_count','fixated_entries','source_word_slots','all_zero','visible_word_slots','last_visible_slot','internal_empty_slots','nonzero_fraction']
    if args.raw_root:
        cols.append('reading_seconds')
    per_sentence = all_sent.merge(all_meta.groupby('sentence_id')[cols].mean(),on='sentence_id',how='left')
    save(per_sentence,'sentence_properties.csv')
    save(all_meta.groupby(['participant','sentiment'])[cols].mean().reset_index(),'reader_label_properties.csv')
    save(associations(per_sentence),'sentence_label_associations.csv')
    fig, axes = plt.subplots(1,2,figsize=(9,3.5))
    for value, label in [(-1,'negative'),(0,'neutral'),(1,'positive')]:
        for ax,col,title in zip(axes,['text_words','visible_word_slots'],['Text length (words)','Visible word slots (reader mean)']):
            values=per_sentence.loc[per_sentence.sentiment==value,col].dropna()
            if len(values):
                ax.hist(values,bins=np.arange(-0.5,51.5),histtype='step',label=label); ax.set_xlabel(title)
    for ax in axes:
        ax.set_ylabel('Unique sentences'); ax.legend()
    fig.tight_layout(); fig.savefig(out/'length_by_label.png',dpi=145); plt.close(fig)
    polarity = all_meta.sentiment.ne(0).to_numpy()
    meta = all_meta.loc[polarity].reset_index(drop=True)
    if not (np.array_equal(meta.sentence_id, np.tile(ids, len(readers)))
            and np.array_equal(meta.participant, np.repeat(readers, len(ids)))):
        raise ValueError('Polarity trial descriptors do not align with the historical split.')
    mask, signal = all_mask[polarity], all_signal[polarity]
    length = meta.text_words.to_numpy()
    text = meta[['text_words','text_characters','punctuation']].to_numpy()
    # A fixed six-bin basis detects a nonlinear association without fitting cut points on test data.
    bins = np.digitize(length,[5,10,15,20,25])
    properties={'training_majority':np.empty((len(meta),0)),
                'word_count_only':np.column_stack([length,np.eye(6)[bins]]),
                'text_length_and_punctuation':np.column_stack([text,np.eye(6)[bins]]),
                'block_position_and_control':meta[['block','block_index','control']].to_numpy(),
                'fixations_only':meta[['fixation_count','fixated_entries']].to_numpy(),
                'visible_extent_and_gaps':meta[['all_zero','visible_word_slots','last_visible_slot','internal_empty_slots','nonzero_fraction']].to_numpy(),
                'slot_and_channel_mask':mask,'nonzero_amplitude_means_and_mask':np.column_stack([signal,mask])}
    if args.raw_root:
        properties['raw_reading_duration_only'] = meta[['reading_seconds']].to_numpy()
    target=np.column_stack([np.tile(y,len(readers)),np.tile([r['shuffled_sentence_labels'] for r in anchor],len(readers))])
    pred, probes, identity = [], [], []
    for protocol, fold, train, _, test in partitions:
        if protocol == 'V4':
            # Each template comes only from the ten fit readers and one sentence.
            # Compare the held-out reader's mask with all 110 candidate templates.
            train_masks = mask[train].astype(float)
            train_ids = meta.loc[train,'sentence_id'].to_numpy()
            templates = np.stack([train_masks[train_ids==sid].mean(axis=0) for sid in ids])
            distances = np.square(mask[test,None,:]-templates[None,:,:]).sum(axis=-1)
            best = np.isclose(distances,distances.min(axis=1,keepdims=True),rtol=0,atol=1e-10)
            lookup = pd.Index(ids).get_indexer(meta.loc[test,'sentence_id'])
            credit = best[np.arange(len(lookup)),lookup]/best.sum(axis=1)
            identity.append(dict(reader=fold,candidates=len(ids),uniform_guess=1/len(ids),
                                 top1_fractional_tie_credit=credit.mean(),ties=int((best.sum(axis=1)>1).sum())))
        for name,features in properties.items():
            estimated = ridge_predict(features,target,train,test)
            for j,condition in enumerate(['sentiment','arbitrary_sentence']):
                pred.append(meta.loc[test,['participant','sentence_id']].assign(protocol=protocol,fold=fold,
                    target=condition,representation=name,seed=0,true_label=target[test,j],predicted_label=(estimated[:,j]>.5).astype(int)))
        for name,features in [('slot_and_channel_mask',mask),('nonzero_amplitude_means',signal)]:
            estimates = ridge_predict(features,length,train,test)
            probes.append(meta.loc[test,['participant','sentence_id']].assign(protocol=protocol,fold=fold,
                representation=name,true_words=length[test],estimated_words=estimates,train_mean_words=length[train].mean()))
    save(pd.DataFrame(identity),'mask_sentence_identity_retrieval.csv')
    historical, missing = historical_cnn(args.base,ids,readers,y,plans)
    pred = pd.concat(pred+historical,ignore_index=True)
    cols=['participant','sentence_id','protocol','fold','target','representation','seed','true_label','predicted_label']
    save(pred[cols],'model_predictions.csv')
    detail = summarize(pred,length_weights(s))
    save(detail,'scores_by_reader.csv')
    summary = detail.groupby(['protocol','target','representation'],as_index=False)[['macro_f1','common_support_macro_f1','exact_length_balanced_macro_f1','accuracy']].mean()
    save(summary,'scores.csv')
    probes=pd.concat(probes,ignore_index=True)
    save(probes,'length_probe_predictions.csv')
    measures=[]
    for (protocol,name),g in probes.groupby(['protocol','representation']):
        error=g.true_words-g.estimated_words
        baseline=g.true_words-g.train_mean_words
        measures.append(dict(protocol=protocol,representation=name,mean_absolute_error=abs(error).mean(),
            baseline_mean_absolute_error=abs(baseline).mean(),predictive_r2=1-(error**2).sum()/(baseline**2).sum()))
    save(pd.DataFrame(measures),'length_probe.csv')
    atomic_json(dict(complete=True,historical_cnn_sources_missing=missing,
                     retained_exact_length_support_sentences=sum(w>0 for w in length_weights(s).values()),
                     interpretation='Weights balance polarity within exact word counts on common support. A score change can also reflect stimulus selection. Mask and amplitude baselines assess information availability, not the actual cues used by the raw CNN.',
                     ridge_penalty_on_mean_loss=0.01, arbitrary_mapping_seed=908172, audit_seed=20261204,
                     git_commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()),
                str(out/'cpu_completion.json'))
    print(summary.to_string(index=False),flush=True)
    if missing:
        print(f'{len(missing)} historical prediction files unavailable. See cpu_completion.json.',flush=True)


def mask_cnn(args, data):
    import tensorflow as tf
    from followup_common import fit_network, set_seed
    from model import build_cnn
    from v4_independent_audit import heartbeat
    if not tf.config.list_physical_devices('GPU'):
        raise RuntimeError('Select a Colab GPU runtime for the mask-only CNN section.')
    _, sentences, meta, x, _, _, _, plans, partitions, readers, ids, y = data
    config = json.loads(BASE_CONFIG.read_text())
    root=args.out/'mask_cnn_seed45'
    root.mkdir(parents=True,exist_ok=True)
    mask = (x != 0).astype('float32')[...,None]
    target = np.tile(y,len(readers))
    sources = [ROOT/'src'/name for name in ('followup_confounds.py', 'followup_common.py', 'model.py')]
    definition = dict(mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
                      target_sha256=hashlib.sha256(target.tobytes()).hexdigest(),
                      plans_sha256=hashlib.sha256(json.dumps(plans,sort_keys=True).encode()).hexdigest(),
                      readers=readers,config=config,seed=45,tensorflow=tf.__version__,numpy=np.__version__,
                      source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    metadata = root/'definition.json'
    if metadata.exists() and json.loads(metadata.read_text())!=definition:
        raise ValueError('Existing mask-CNN runs have a different input, runtime or model definition.')
    atomic_json(definition,str(metadata))
    records=[]
    for index,(protocol,fold,train,val,test) in enumerate(partitions,1):
        path=root/f'{protocol}_{fold}.json'
        ids_expected=meta.loc[test,'sentence_id'].tolist()
        readers_expected=meta.loc[test,'participant'].tolist()
        if not path.is_file():
            print(f'Fitting {index}/17: {protocol} {fold}',flush=True)
            tf.keras.backend.clear_session()
            set_seed(45)
            model=build_cnn(mask.shape[1:],lr=config['learning_rate'])
            with heartbeat(f'{protocol} {fold}'):
                model, _, checkpoint=fit_network(model,mask[train],target[train],mask[val],target[val],config)
            prob=model.predict(mask[test],verbose=0)
            payload=dict(protocol=protocol,fold=fold,checkpoint=checkpoint,sentence_id=ids_expected,
                         participant=readers_expected,true_label=target[test].tolist(),probability_positive=prob[:,1].tolist(),
                         predicted_label=prob.argmax(axis=1).tolist())
            atomic_json(payload,str(path))
        saved=json.loads(path.read_text())
        p=np.array(saved['probability_positive'])
        if (saved['protocol']!=protocol or saved['fold']!=fold or saved['sentence_id']!=ids_expected
                or saved['participant']!=readers_expected or saved['true_label']!=target[test].tolist()
                or len(p)!=len(ids_expected) or not np.isfinite(p).all() or (p<0).any() or (p>1).any()
                or not np.isin(saved['predicted_label'],[0,1]).all()
                or np.any((np.abs(p-0.5)>1e-6)&((p>0.5)!=saved['predicted_label']))):
            raise ValueError(f'Saved mask-CNN result failed verification: {path}')
        records.append(pd.DataFrame({k:saved[k] for k in ('participant','sentence_id','true_label','predicted_label')}).assign(
            protocol=protocol,target='sentiment',seed=45,representation='mask_only_CNN'))
        print(f'Verified {index}/17: {protocol} {fold}', flush=True)
    historical, missing=historical_cnn(args.base,ids,readers,y,plans)
    detail=summarize(pd.concat(records+[d[d.seed==45] for d in historical],ignore_index=True),length_weights(sentences))
    atomic_csv(detail,str(root/'scores_by_reader.csv'))
    summary=detail.groupby(['protocol','representation'],as_index=False)[['macro_f1','accuracy','exact_length_balanced_macro_f1']].mean()
    atomic_csv(summary,str(root/'scores.csv'))
    atomic_json(dict(complete=True,verified_fits=len(records),historical_cnn_sources_missing=missing,
                     sensitivity='Real polarity only; single seed 45. Compares masks against raw CNN with all zero trials retained.'),
                str(root/'completion.json'))
    print(summary.to_string(index=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trt-dir',required=True)
    parser.add_argument('--labels-csv',required=True)
    parser.add_argument('--base',required=True,type=Path,help='Previous eegonly results directory')
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--stage',choices=['cpu','mask-cnn'],required=True)
    parser.add_argument('--raw-root',type=Path,help='Optional Task 1 .mat reader directories for the CPU duration audit')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    data=prep(args, include_neutral_measurements=args.stage=='cpu')
    print('Verified 12 readers, 110 polarity sentences, 49 × 126 input, and five sentence folds.',flush=True)
    if args.stage=='cpu':
        cpu_audit(args,data)
    else:
        mask_cnn(args,data)


if __name__=='__main__':
    main()
