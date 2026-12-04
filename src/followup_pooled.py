"""Common scalp sites and stimulus-group splits for pooled TeCo and ZuCo."""
from pathlib import Path

import numpy as np
import pandas as pd

from followup_sentence_cues import Dataset
from followup_zuco_data import sentence_key

SITES = tuple('FP1 FPz FP2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 PO7 PO3 POz PO4 PO8 Oz'.split())


def check_stimulus_ids(teco_labels, zuco_labels):
    teco = pd.read_csv(teco_labels).set_index('sentence_id', verify_integrity=True)
    zuco = pd.read_csv(zuco_labels).set_index('sentence_id', verify_integrity=True)
    if not set(teco.index) <= set(zuco.index):
        raise ValueError('A TeCo translation lacks its corresponding ZuCo source ID.')
    for sid, row in teco.iterrows():
        expected = sentence_key(row.sentence_en)
        found = sentence_key(zuco.loc[sid, 'sentence'])
        # Versioned text discrepancy in the corrected ZuCo label table.
        if sid == 43 and found == expected + ' 1':
            found = expected
        if expected != found or row.sentiment_label != zuco.loc[sid, 'sentiment_label']:
            raise ValueError(f'Different source text or label for stimulus {sid}.')


def unit_coordinates(coords):
    coords = np.asarray(coords, dtype=np.float64)
    norms = np.linalg.norm(coords, axis=1, keepdims=True)
    if coords.ndim != 2 or coords.shape[1] != 3 or not np.isfinite(coords).all() or np.any(norms == 0):
        raise ValueError('Invalid scalp coordinates.')
    return coords/norms


def projection(sites, coords):
    similarity = np.einsum('ij,kj->ik', unit_coordinates(sites), unit_coordinates(coords))
    angles = np.rad2deg(np.arccos(np.clip(similarity, -1, 1)))
    neighbors = np.argsort(angles, axis=1, kind='stable')[:, :3]
    degree = np.take_along_axis(angles, neighbors, axis=1)
    if degree.max() > 30:
        raise ValueError('A common scalp site lacks three nearby native electrodes.')
    weights = np.exp(-0.5*np.square(degree/12))
    return neighbors, weights, degree


def project(x, neighbors, weights):
    values = x[:, :, neighbors]
    support = ((values != 0)*weights).sum(axis=-1)
    weighted = (values*weights).sum(axis=-1)
    return np.divide(weighted, support, where=support>0, out=np.zeros_like(weighted)).astype(np.float32)


def pooled(teco, zuco, teco_montage, zuco_montage):
    teco_map = pd.read_csv(teco_montage, sep=r'\s+', header=None,
                           names=['index', 'x', 'y', 'z', 'channel'])
    if teco_map['index'].tolist() != list(range(1,127)) or teco_map.channel.duplicated().any():
        raise ValueError('Expected ordered TeCo 126-channel montage.')
    zuco_montage = Path(zuco_montage)
    with np.load(zuco_montage, allow_pickle=False) as native:
        zuco_coords, zuco_names = native['coords'], native['labels']
    if zuco_coords.shape != (105,3) or len(set(zuco_names)) != 105:
        raise ValueError('Expected ordered ZuCo 105-channel montage.')
    # TeCo axes are right/anterior/superior. The ZuCo montage uses anterior/left/superior.
    zuco_coords = zuco_coords[:, [1,0,2]] * [-1,1,1]
    teco_coords = teco_map[['x','y','z']].to_numpy()
    sites = teco_map.set_index('channel').loc[list(SITES), ['x','y','z']].to_numpy()
    blocks, venue, readers, mapping = [], [], [], {}
    for dataset, coords, names in ((teco, teco_coords, teco_map.channel.to_numpy()),
                                    (zuco, zuco_coords, zuco_names)):
        idx, weights, degrees = projection(sites, coords)
        blocks.append(project(dataset.x, idx, weights))
        venue.extend([dataset.name]*len(dataset.x))
        readers.extend(f'{dataset.name}/{r}' for r in dataset.reader_order)
        mapping[dataset.name] = [dict(site=name, channels=names[i].tolist(), degrees=a.tolist(),
                                      weights=(w/w.sum()).tolist())
                                 for name,i,a,w in zip(SITES,idx,degrees,weights)]
    return Dataset('pooled', np.concatenate(blocks),
                   np.concatenate([[f'{d.name}/{r}' for r in d.reader] for d in (teco,zuco)]),
                   np.concatenate([teco.sentence,zuco.sentence]), np.concatenate([teco.target,zuco.target]),
                   {}, tuple(readers)), np.asarray(venue), mapping


def pooled_groups(data, venue):
    ids = np.unique(data.sentence)
    targets = {}
    for sid in ids:
        outcomes = np.unique(data.target[data.sentence == sid])
        if len(outcomes) != 1:
            raise ValueError(f'Conflicting polarity labels for shared stimulus {sid}.')
        targets[int(sid)] = int(outcomes[0])
    shared = set(data.sentence[venue=='teco']) & set(data.sentence[venue=='zuco'])
    exclusive = set(ids) - shared
    split_rng = np.random.default_rng(20261205)
    shuffle_rng = np.random.default_rng(20261206)
    group, arbitrary = {}, {}
    for appropriate in (shared, exclusive):
        strata = [split_rng.permutation(sorted(s for s in appropriate if targets[s]==y))
                  for y in (0,1)]
        for fold, (negative, positive) in enumerate(zip(*(np.array_split(s,5) for s in strata))):
            members = np.concatenate([negative, positive]).astype(int).tolist()
            group.update({s:fold for s in members})
            shuffled = shuffle_rng.permutation([targets[s] for s in members]).tolist()
            arbitrary.update(zip(members, shuffled))
    return group, arbitrary, sorted(map(int, shared))


def fitting_scales(x, dataset, fit):
    scales = {}
    for name in np.unique(dataset):
        rows = dataset == name
        train = np.abs(x[rows & fit])
        nonzero = train[train != 0]
        if not len(nonzero):
            raise ValueError(f'No nonzero fitting inputs for {name}.')
        scales[name] = float(np.median(nonzero))
    return scales
