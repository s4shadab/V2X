"""Message-level comparison with the published CaTch baseline of the dataset paper.

Hermann et al., "VeReMi NextGen: A Dataset for Evaluating Misbehavior Detection Systems in
VANETs", 2026 IEEE Vehicular Networking Conference, Table II, reports accuracy, precision,
recall and F1 per attack for the CaTch detector on the same test partitions. This script
computes the same four message-level metrics for the three scorers of this study.

Run from the repository root after run_study.py:

    python work/baseline_comparison.py

Thresholds
  message, block : the calibrated operating points of the study (nominal alpha = 0.01).
  train_f1       : one threshold per scorer that maximises message-level F1 on the highway
                   training partitions of the four attack variants used for fitting. This
                   mirrors the published baseline, whose thresholds were optimised for F1 on
                   the training set. No test data are used to choose any threshold.
Urban rows apply the highway scorers and highway thresholds (transfer); the published
baseline was optimised on urban training data.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import csv
from pathlib import Path
import numpy as np
from run_study import ROOT, KNOWN, RELEASED, extract, blocks, threshold
from extended_analyses import fit_scorers

OUT = Path('results_released' if RELEASED else 'results'); OUT.mkdir(parents=True, exist_ok=True)
# (accuracy, precision, recall, F1) from Table II of the dataset paper.
CATCH = {
    'InTAS_highway_2': {
        'timeDelayAttack': (.73, .17, .10, .13), 'constantPositionOffset': (.85, .60, .70, .65),
        'randomPositionOffset': (.90, .67, .97, .79), 'positionMirroring': (.72, .25, .15, .19),
        'constantSpeedOffset': (.82, .54, .55, .55), 'randomSpeedOffset': (.86, .61, .73, .67),
        'zeroSpeedReport': (.90, .66, .93, .77), 'suddenStop': (.82, .15, .22, .18),
        'suddenConstantSpeed': (.86, .18, .81, .30), 'reversedHeading': (.82, .51, .51, .51),
        'feignedBraking': (.82, .06, .08, .07), 'accelerationMultiplication': (.81, .10, .13, .12),
        'dosAttack': (.68, .69, .39, .50), 'trafficCongestionSybil': (.59, .66, .25, .37),
        'dataReplay': (.75, .32, .25, .28)},
    'InTAS_urban_2': {
        'constantPositionOffset': (.94, .89, .80, .85), 'randomSpeedOffset': (.93, .89, .74, .81)},
}


def prf(y, hit):
    tp = int((hit & (y == 1)).sum()); fp = int((hit & (y == 0)).sum()); fn = int((~hit & (y == 1)).sum()); tn = int((~hit & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {'accuracy': (tp + tn) / len(y), 'precision': prec, 'recall': rec, 'f1': f1, 'messages': int(len(y)), 'malicious': int((y == 1).sum())}


def best_f1_threshold(s, y):
    """Threshold maximising F1 for the rule score > threshold."""
    order = np.argsort(-s, kind='stable'); s = s[order]; y = y[order]
    tp = np.cumsum(y == 1); fp = np.cumsum(y == 0); pos = int((y == 1).sum())
    f1 = 2 * tp / (2 * tp + fp + (pos - tp))
    last = np.r_[s[1:] != s[:-1], True]            # only cut between distinct scores
    k = int(np.flatnonzero(last)[np.argmax(f1[last])])
    return float((s[k] + s[k + 1]) / 2) if k + 1 < len(s) else float(s[k] - 1e-12), float(f1[k])


def main():
    scorers = fit_scorers()
    hw, ur = 'InTAS_highway_2', 'InTAS_urban_2'
    cal = extract(hw, '', 'Validation')
    train = [extract(hw, a, 'Train') for a in KNOWN]
    Xtr = np.concatenate([d['X'] for d in train]); ytr = np.concatenate([d['y'] for d in train])
    thr = {}
    for name, scorer in scorers.items():
        cs = scorer(cal['X']); _, _, cm = blocks(cal, cs)
        q, f = best_f1_threshold(scorer(Xtr), ytr)
        thr[name] = {'message': threshold(cs, .01), 'block': threshold(cm, .01), 'train_f1': q}
        print('THRESHOLDS', name, thr[name], 'training F1', round(f, 4), flush=True)
    rows = []
    for scenario in [hw, ur]:
        for attack in sorted(p.stem[len(scenario) + 1:] for p in ROOT.glob(scenario + '_*.zip')):
            d = extract(scenario, attack, 'Test')
            pub = CATCH.get(scenario, {}).get(attack)
            if pub:
                rows.append({'scenario': scenario, 'attack': attack, 'detector': 'CaTch (published)', 'policy': 'training-optimised',
                             'threshold': '', 'accuracy': pub[0], 'precision': pub[1], 'recall': pub[2], 'f1': pub[3], 'messages': '', 'malicious': ''})
            for name, scorer in scorers.items():
                s = scorer(d['X'])
                for policy in ['message', 'block', 'train_f1']:
                    r = {'scenario': scenario, 'attack': attack, 'detector': name, 'policy': policy, 'threshold': thr[name][policy]}
                    r.update(prf(d['y'], s > thr[name][policy])); rows.append(r)
            print('COMPARED', scenario, attack, flush=True)
    with open(OUT / 'baseline_comparison.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[1].keys())); w.writeheader(); w.writerows(rows)
    print('WROTE', OUT / 'baseline_comparison.csv', len(rows))
    print('BASELINE COMPARISON COMPLETE', flush=True)


if __name__ == '__main__':
    main()
