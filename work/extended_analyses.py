"""Extended analyses: reporting rule, threshold sweep, message-level warning analysis, block statistics, and join audit.

Run from the repository root after run_study.py and target_recalibration.py:

    python work/extended_analyses.py

The script is resumable: per-archive extractions are cached in work/cache/.
It writes CSV tables and Figures 1 and 2 to results/.

Analyses
  1. Sender-level reporting rule: one report per (receiver, sender alias, 10 s block).
  2. Threshold sweep: benign block alarm rate against episode recall for every scorer.
  3. Warning analysis at message level: flags on the warning-flipping message itself,
     induced against suppressed warnings, timing of the first flag relative to the
     first flip, and sensitivity to the warning horizon and distance threshold.
  4. Block statistics: block-maximum and messages-per-block distributions for the
     urban validation and test partitions, with source and target thresholds.
  5. Join audit: duplicate (messageID, sender_id) keys and time agreement of each match.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collections, csv, json, math
from pathlib import Path
import numpy as np
from run_study import ROOT, CACHE, MODE, KNOWN, RELEASED, stem, vec, velocity, inner, extract, blocks, threshold, fpr, episode_metrics

RCACHE = Path('work/cache') / MODE / 'extended'; RCACHE.mkdir(parents=True, exist_ok=True)
OUT = Path('results_released' if RELEASED else 'results'); OUT.mkdir(parents=True, exist_ok=True)
HORIZONS = (3.0, 5.0, 7.0)
DISTANCES = (2.0, 3.0, 5.0)
GRID = [(H, d0) for H in HORIZONS for d0 in DISTANCES]
DEFAULT = GRID.index((5.0, 3.0))
SWEEP_ALPHAS = (0.30, 0.20, 0.10, 0.05, 0.02, 0.01, 0.005, 0.002)
SEED = 20261110


def closest_distance(sp, ss, sh, rp, rs, rh, H):
    """Closest-approach distance of the point-mass constant-velocity warning proxy."""
    r = sp - rp
    u = velocity(ss, sh) - velocity(rs, rh)
    a = float(u @ u)
    tau = max(0.0, min(H, -float(r @ u) / a)) if a > 1e-10 else 0.0
    return float(np.linalg.norm(r + u * tau))


def warnings_grid(sp, ss, sh, rp, rs, rh):
    out = []
    for H in HORIZONS:
        dist = closest_distance(sp, ss, sh, rp, rs, rh, H)
        out.extend(dist < d0 for d0 in DISTANCES)
    return out


def extract_extended(scenario, attack, split):
    """Same message order and features as run_study.extract, with extra per-message fields."""
    tag = scenario + ('_' + attack if attack else '')
    file = RCACHE / f'{tag}_{split}.npz'
    if file.exists():
        d = dict(np.load(file, allow_pickle=False)); d['distorted'] = d['last_rule_flip']
        return d
    q = inner(tag + '.zip', split)
    nominal = inner(scenario + '.zip', split) if attack else None
    nominal_names = {stem(n): n for n in nominal.namelist() if n.endswith('.json')} if nominal else {}
    X = []; ys = []; rxs = []; ts = []; eps = []; aliases = []; matched = []
    w_att = []; w_nom = []; last_rule_flip = []; n_candidates = []; d_rcv = []; d_send = []; d_rxpos = []; fixed = []
    nominal_dup_keys = 0; attack_dup_keys = 0; missing_logs = 0
    for fn in sorted(n for n in q.namelist() if n.endswith('.json')):
        rx = stem(fn)
        messages = json.loads(q.read(fn))
        messages.sort(key=lambda m: float(m['rcvTime']))
        if not messages:
            continue
        baseline = collections.defaultdict(list)
        if nominal:
            basefn = nominal_names.get(rx)
            if basefn is None:
                missing_logs += 1
            else:
                for a in json.loads(nominal.read(basefn)):
                    baseline[(str(a['messageID']), str(a['sender_id']))].append(a)
                nominal_dup_keys += sum(1 for v in baseline.values() if len(v) > 1)
        seen = collections.Counter((str(m['messageID']), str(m['sender_id'])) for m in messages)
        attack_dup_keys += sum(1 for v in seen.values() if v > 1)
        prev = {}; epstate = {}; epcount = collections.Counter()
        for m in messages:
            t = float(m['rcvTime']) * 1e-9; st = float(m['sendTime']) * 1e-9
            s = m['sender']; r = m['receiver']
            alias = str(m['sender_alias']); sid = str(m['sender_id']); y = int(m.get('attacker', 0))
            p = vec(s['pos']); v = float(s['spd']); a = float(s['acl']); h = float(s['hed']); rp = vec(r['pos'])
            rs = float(r['spd']); rh = float(r['hed'])
            cands = baseline.get((str(m['messageID']), sid), [])
            nm = min(cands, key=lambda c: abs(float(c['rcvTime']) * 1e-9 - t)) if cands else None
            released_shift = float(np.linalg.norm(rp - vec(cands[-1]['receiver']['pos']))) if cands else np.nan
            corrected = False
            if cands and not RELEASED:
                # The receiver's own position comes from the unmodified log of the same receiver.
                corrected = released_shift > 1e-6
                rp = vec(cands[-1]['receiver']['pos'])
            old = prev.get(alias); dt = t - old[0] if old else 0; valid = old is not None and 1e-6 < dt <= 2
            if valid:
                _, op, ov, oa, oh = old; delta = p - op; norm = np.linalg.norm(delta)
                ep = float(np.linalg.norm(delta - velocity(ov, oh) * dt)); ev = abs(v - ov - oa * dt)
                eh = math.acos(float(np.clip(delta @ velocity(1, h) / norm, -1, 1))) if norm > 0.5 and v > 1 else 0
                hr = abs((h - oh + 180) % 360 - 180) / dt
            else:
                ep = ev = eh = hr = 0
            row = [ep, ev, eh, hr, abs(a), max(0, -v), max(0, t - st), max(0, st - t), float(np.linalg.norm(p - rp)), int(not valid), dt if valid else 0]
            if not np.isfinite(row).all():
                raise ValueError('Nonfinite features')
            prev[alias] = (t, p, v, a, h)
            last = epstate.get(sid)
            if y and (last is None or not last[1] or t - last[0] > 2):
                epcount[sid] += 1
            eid = rx + '|' + sid + '|' + str(epcount[sid]) if y else ''
            epstate[sid] = (t, y)
            wa = warnings_grid(p, v, h, rp, rs, rh)
            if cands:
                # Time-aligned match: nominal row with the nearest reception time.
                ns = nm['sender']
                wn = warnings_grid(vec(ns['pos']), float(ns['spd']), float(ns['hed']), rp, rs, rh)
                # Rule used by run_study.extract: the last nominal row for a repeated key.
                ls = cands[-1]['sender']
                wl = closest_distance(vec(ls['pos']), float(ls['spd']), float(ls['hed']), rp, rs, rh, 5.0) < 3.0
                last_rule_flip.append(wa[DEFAULT] != wl)
                d_rcv.append(t - float(nm['rcvTime']) * 1e-9); d_send.append(st - float(nm['sendTime']) * 1e-9)
                d_rxpos.append(released_shift)
            else:
                wn = [False] * len(GRID); last_rule_flip.append(False)
                d_rcv.append(np.nan); d_send.append(np.nan); d_rxpos.append(np.nan)
            X.append(row); ys.append(y); rxs.append(rx); ts.append(t); eps.append(eid); aliases.append(alias)
            matched.append(bool(cands)); n_candidates.append(len(cands)); w_att.append(wa); w_nom.append(wn); fixed.append(corrected)
    d = {'X': np.asarray(X), 'y': np.asarray(ys, dtype=np.uint8), 'rx': np.asarray(rxs), 't': np.asarray(ts),
         'episode': np.asarray(eps), 'alias': np.asarray(aliases), 'matched': np.asarray(matched),
         'n_candidates': np.asarray(n_candidates, dtype=np.int32), 'W_att': np.asarray(w_att, dtype=bool).reshape(-1, len(GRID)),
         'W_nom': np.asarray(w_nom, dtype=bool).reshape(-1, len(GRID)), 'last_rule_flip': np.asarray(last_rule_flip, dtype=bool),
         'd_rcv': np.asarray(d_rcv), 'd_send': np.asarray(d_send), 'd_rxpos': np.asarray(d_rxpos), 'rx_corrected': np.asarray(fixed, dtype=bool),
         'counts': np.asarray([nominal_dup_keys, attack_dup_keys, missing_logs], dtype=np.int64)}
    np.savez_compressed(file, **d)
    print('EXTRACTED-EXTENDED', tag, split, len(ys), int(sum(ys)), flush=True)
    d['distorted'] = d['last_rule_flip']  # key expected by run_study.episode_metrics
    return d


def check_against_base(d, scenario, attack, split):
    """The extended extraction must reproduce the features and warning changes of run_study.py."""
    tag = scenario + ('_' + attack if attack else '')
    base = CACHE / f'{tag}_{split}.npz'
    if not base.exists():
        return None
    b = np.load(base, allow_pickle=False)
    same_x = b['X'].shape == d['X'].shape and bool(np.allclose(b['X'], d['X']))
    same_flip = bool(np.array_equal(b['distorted'], d['last_rule_flip'])) if same_x else False
    return same_x and same_flip


def fit_scorers():
    from sklearn.ensemble import IsolationForest, HistGradientBoostingClassifier
    train = extract('InTAS_highway_2', '', 'Train')
    scale = np.maximum(np.quantile(train['X'], .95, axis=0), [.1, .1, .05, 1, .1, .1, .001, .001, 10, 1, .1])
    def physical(X):
        return np.sort((X / scale)[:, :8], axis=1)[:, -2:].mean(axis=1)
    model = IsolationForest(n_estimators=200, max_samples=256, random_state=SEED, n_jobs=1).fit(np.log1p(train['X'] / scale))
    trained = [extract('InTAS_highway_2', a, 'Train') for a in KNOWN]
    X = np.concatenate([train['X']] + [a['X'] for a in trained]); y = np.concatenate([train['y']] + [a['y'] for a in trained])
    clf = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, l2_regularization=1, random_state=SEED).fit(np.log1p(X / scale), y)
    return {'Physical': physical,
            'IsolationForest': lambda X: -model.score_samples(np.log1p(X / scale)),
            'SupervisedTrees': lambda X: clf.predict_proba(np.log1p(X / scale))[:, 1]}


def reporting_metrics(d, s, q, B=10):
    """One report per (receiver, sender alias, block) containing any flagged message."""
    blk = np.floor(d['t'] / B).astype('int64').astype(str)
    rb = np.char.add(np.char.add(d['rx'], '|'), blk)
    sb = np.char.add(np.char.add(rb, '|'), d['alias'])
    hit = s > q
    rb_ids, rb_idx = np.unique(rb, return_inverse=True)
    sb_ids, sb_idx = np.unique(sb, return_inverse=True)
    sb_flag = np.zeros(len(sb_ids), dtype=bool); np.logical_or.at(sb_flag, sb_idx, hit)
    # receiver block of every sender-block
    first = np.zeros(len(sb_ids), dtype=np.int64); first[sb_idx] = rb_idx
    reports_per_block = np.bincount(first, weights=sb_flag.astype(float), minlength=len(rb_ids))
    senders_per_block = np.bincount(first, minlength=len(rb_ids))
    alarmed = reports_per_block > 0
    hours = len(rb_ids) * B / 3600.0
    return {'receiver_blocks': int(len(rb_ids)), 'alarmed_blocks': int(alarmed.sum()), 'block_alarm_rate': float(alarmed.mean()),
            'sender_blocks': int(len(sb_ids)), 'reports': int(sb_flag.sum()), 'sender_block_report_rate': float(sb_flag.mean()),
            'reports_per_alarmed_block': float(reports_per_block[alarmed].mean()) if alarmed.any() else None,
            'alarmed_blocks_with_multiple_senders': float((reports_per_block[alarmed] > 1).mean()) if alarmed.any() else None,
            'reports_per_receiver_hour': float(sb_flag.sum() / hours),
            'median_senders_per_block': float(np.median(senders_per_block))}


def warning_metrics(d, s, q, g=DEFAULT):
    mal = d['y'] == 1
    flip = mal & d['matched'] & (d['W_att'][:, g] != d['W_nom'][:, g])
    induced = flip & d['W_att'][:, g]
    suppressed = flip & ~d['W_att'][:, g]
    hit = s > q
    out = {'flip_messages': int(flip.sum()), 'flip_messages_flagged': float(hit[flip].mean()) if flip.any() else None,
           'induced_messages': int(induced.sum()), 'induced_messages_flagged': float(hit[induced].mean()) if induced.any() else None,
           'suppressed_messages': int(suppressed.sum()), 'suppressed_messages_flagged': float(hit[suppressed].mean()) if suppressed.any() else None}
    ix = np.flatnonzero(mal)
    groups = collections.defaultdict(list)
    for i in ix:
        groups[d['episode'][i]].append(i)
    n = 0; onset_1s = 0; by_flip = 0; flip_1s = 0; ever = 0; leads = []; first_induced = 0
    for indices in groups.values():
        z = np.array(indices); zf = z[flip[z]]
        if not len(zf):
            continue
        n += 1
        t_on = d['t'][z[0]]; t_f = d['t'][zf[0]]; hits = d['t'][z[hit[z]]]
        first_induced += int(induced[zf[0]])
        if len(hits):
            ever += 1; leads.append(float(hits[0] - t_f))
            onset_1s += int(hits[0] <= t_on + 1); by_flip += int(hits[0] <= t_f); flip_1s += int(hits[0] <= t_f + 1)
    frac = lambda k: float(k / n) if n else None
    out.update({'flip_episodes': n, 'first_flip_induced': frac(first_induced), 'episodes_flagged_within_1s_of_onset': frac(onset_1s),
                'episodes_flagged_by_first_flip': frac(by_flip), 'episodes_flagged_within_1s_of_first_flip': frac(flip_1s),
                'episodes_ever_flagged': frac(ever),
                'median_first_flag_minus_first_flip_s': float(np.median(leads)) if leads else None})
    return out


def write_csv(name, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(OUT / name, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print('WROTE', OUT / name, len(rows), flush=True)


def attacks_for(scenario):
    return sorted(p.stem[len(scenario) + 1:] for p in ROOT.glob(scenario + '_*.zip'))


def main():
    scorers = fit_scorers()
    hw, ur = 'InTAS_highway_2', 'InTAS_urban_2'
    cal = extract_extended(hw, '', 'Validation'); test = extract_extended(hw, '', 'Test')
    ucal = extract_extended(ur, '', 'Validation'); utest = extract_extended(ur, '', 'Test')
    summary = {'receiver_position_source': 'released field' if RELEASED else 'unmodified log of the same receiver', 'grid': GRID, 'default_grid_index': DEFAULT, 'base_cache_agreement': {}, 'threshold_agreement': {}}
    for d, (sc, sp) in [(cal, (hw, 'Validation')), (test, (hw, 'Test')), (ucal, (ur, 'Validation')), (utest, (ur, 'Test'))]:
        summary['base_cache_agreement'][f'{sc}_{sp}'] = check_against_base(d, sc, '', sp)

    # ---- thresholds (must reproduce the published operating points)
    thr = {}; cal_scores = {}; ucal_scores = {}
    for name, scorer in scorers.items():
        cs = scorer(cal['X']); cal_scores[name] = cs; _, _, cm = blocks(cal, cs)
        us = scorer(ucal['X']); ucal_scores[name] = us; _, _, um = blocks(ucal, us)
        thr[name] = {'message': threshold(cs, .01), 'block': threshold(cm, .01), 'target_block': threshold(um, .01)}
    reference = OUT / 'results.json'
    if reference.exists():
        for c in json.loads(reference.read_text())['calibration']:
            if c['alpha'] == .01 and c['policy'] in thr[c['model']]:
                mine = thr[c['model']][c['policy']]
                ok = bool(math.isclose(mine, c['threshold'], rel_tol=1e-6, abs_tol=1e-9))
                summary['threshold_agreement'][f"{c['model']}_{c['policy']}"] = {'run_study': c['threshold'], 'recomputed': mine, 'match': ok}
                if not ok:
                    print('WARNING: threshold differs from run_study.py', c['model'], c['policy'], c['threshold'], mine, flush=True)

    # ---- 1. sender-level reporting rule on benign traffic
    rows = []
    for scenario, bd in [(hw, test), (ur, utest)]:
        for name, scorer in scorers.items():
            s = scorer(bd['X'])
            for policy in ['message', 'block'] + (['target_block'] if scenario == ur else []):
                r = {'scenario': scenario, 'model': name, 'policy': policy, 'threshold': thr[name][policy]}
                r.update(reporting_metrics(bd, s, thr[name][policy])); rows.append(r)
    write_csv('reporting.csv', rows)

    # ---- 4. transfer diagnostics
    rows = []
    qs = [.5, .9, .95, .99, .995, .999]
    for label, d in [('highway_validation', cal), ('highway_test', test), ('urban_validation', ucal), ('urban_test', utest)]:
        ids, idx, _ = blocks(d, np.zeros(len(d['y'])))
        counts = np.bincount(idx, minlength=len(ids))
        base = {'partition': label, 'blocks': int(len(ids)), 'messages': int(len(d['y']))}
        r = dict(base, quantity='messages_per_block', model='')
        r.update({f'q{int(q * 1000):04d}': float(np.quantile(counts, q)) for q in qs}); r['mean'] = float(counts.mean()); rows.append(r)
        for name, scorer in scorers.items():
            _, _, m = blocks(d, scorer(d['X']))
            r = dict(base, quantity='block_maximum', model=name)
            r.update({f'q{int(q * 1000):04d}': float(np.quantile(m, q)) for q in qs}); r['mean'] = float(m.mean())
            for policy in ['block', 'target_block']:
                r[f'threshold_{policy}'] = thr[name][policy]; r[f'blocks_above_{policy}'] = float(np.mean(m > thr[name][policy]))
            rows.append(r)
    write_csv('block_statistics.csv', rows)

    # ---- 2. threshold sweep, 3. warning analysis, 5. join audit
    sweep = []; warn = []; sens = []; audit = []
    benign_scores = {hw: {n: f(test['X']) for n, f in scorers.items()}, ur: {n: f(utest['X']) for n, f in scorers.items()}}
    benign_sets = {hw: test, ur: utest}
    grids = {}
    for name in scorers:
        _, _, cm = blocks(cal, cal_scores[name])
        grids[name] = [('block', a, threshold(cm, a)) for a in SWEEP_ALPHAS] + [('message', .01, thr[name]['message'])]
    for scenario in [hw, ur]:
        for attack in attacks_for(scenario):
            d = extract_extended(scenario, attack, 'Test')
            summary['base_cache_agreement'][f'{scenario}_{attack}_Test'] = check_against_base(d, scenario, attack, 'Test')
            mal = d['y'] == 1; mm = mal & d['matched']
            nominal_dup, attack_dup, missing = [int(v) for v in d['counts']]
            near_flip = mm & (d['W_att'][:, DEFAULT] != d['W_nom'][:, DEFAULT])
            audit.append({'scenario': scenario, 'attack': attack, 'messages': int(len(d['y'])), 'malicious': int(mal.sum()),
                          'matched_malicious': int(mm.sum()), 'matching_fraction': float(mm.sum() / mal.sum()) if mal.any() else None,
                          'nominal_logs_missing': missing, 'nominal_duplicate_keys': nominal_dup, 'attack_duplicate_keys': attack_dup,
                          'matched_malicious_with_multiple_candidates': int((d['n_candidates'][mm] > 1).sum()),
                          'reception_time_equal': float(np.mean(np.abs(d['d_rcv'][mm]) < 1e-6)) if mm.any() else None,
                          'reception_time_within_0p1s': float(np.mean(np.abs(d['d_rcv'][mm]) <= .1)) if mm.any() else None,
                          'max_abs_reception_time_difference_s': float(np.max(np.abs(d['d_rcv'][mm]))) if mm.any() else None,
                          'generation_time_equal': float(np.mean(np.abs(d['d_send'][mm]) < 1e-6)) if mm.any() else None,
                          'released_receiver_position_equals_unmodified_log': float(np.mean(d['d_rxpos'][mm] < 1e-6)) if mm.any() else None,
                          'malicious_with_shifted_released_receiver_position': int((d['d_rxpos'][mm] > 1e-6).sum()),
                          'median_shift_m': float(np.median(d['d_rxpos'][mm][d['d_rxpos'][mm] > 1e-6])) if (d['d_rxpos'][mm] > 1e-6).any() else 0.0,
                          'benign_with_shifted_released_receiver_position': int((d['d_rxpos'][(d['y'] == 0) & d['matched']] > 1e-6).sum()),
                          'receiver_position_source': 'released field' if RELEASED else 'unmodified log',
                          'flip_messages_nearest_time_rule': int(near_flip.sum()), 'flip_messages_last_row_rule': int((mal & d['last_rule_flip']).sum()),
                          'flip_messages_rules_disagree': int((near_flip != (mal & d['matched'] & d['last_rule_flip'])).sum())})
            for name, scorer in scorers.items():
                s = scorer(d['X'])
                for policy, alpha, q in grids[name]:
                    rate, n, events = fpr(benign_sets[scenario], benign_scores[scenario][name], q)
                    em = episode_metrics(d, s, q)
                    sweep.append({'scenario': scenario, 'attack': attack, 'model': name, 'policy': policy, 'nominal_alpha': alpha, 'threshold': q,
                                  'benign_block_alarm_rate': rate, 'benign_blocks': n, 'episodes': em['episodes'],
                                  'recall_1s': em['recall_1s'], 'recall_any': em['recall_any'], 'median_delay_detected_s': em['median_delay_detected_s']})
                for policy in ['message', 'block'] + (['target_block'] if scenario == ur else []):
                    r = {'scenario': scenario, 'attack': attack, 'model': name, 'policy': policy, 'threshold': thr[name][policy]}
                    r.update(warning_metrics(d, s, thr[name][policy])); warn.append(r)
                for g, (H, d0) in enumerate(GRID):
                    r = {'scenario': scenario, 'attack': attack, 'model': name, 'policy': 'block', 'horizon_s': H, 'distance_m': d0}
                    r.update(warning_metrics(d, s, thr[name]['block'], g)); sens.append(r)
            print('EVALUATED-EXTENDED', scenario, attack, flush=True)
    write_csv('threshold_sweep.csv', sweep); write_csv('warning_messages.csv', warn)
    write_csv('warning_sensitivity.csv', sens); write_csv('join_audit.csv', audit)
    (OUT / 'consistency_checks.json').write_text(json.dumps(summary, indent=2))
    figures(sweep, scorers, ucal, utest, thr)
    print('EXTENDED ANALYSES COMPLETE', flush=True)


def figures(sweep, scorers, ucal, utest, thr):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'], 'font.size': 9,
                         'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'axes.linewidth': 0.6,
                         'lines.linewidth': 0.9, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300})
    labels = {'Physical': 'Physical', 'IsolationForest': 'Isolation Forest', 'SupervisedTrees': 'Supervised trees'}
    families = ['randomPositionOffset', 'reversedHeading', 'constantSpeedOffset', 'constantPositionOffset', 'positionMirroring', 'dataReplay']
    colors = ['#1b4965', '#2f7f5f', '#e08e12', '#b23a48', '#6a4c93', '#5c5c5c']
    fig, axs = plt.subplots(1, 3, figsize=(5.7, 2.6), sharey=True)
    for k, (ax, name) in enumerate(zip(axs, labels)):
        for fam, col in zip(families, colors):
            rows = [r for r in sweep if r['scenario'] == 'InTAS_highway_2' and r['model'] == name and r['attack'] == fam]
            blk = sorted((r for r in rows if r['policy'] == 'block'), key=lambda r: r['benign_block_alarm_rate'])
            if not blk:
                continue
            ax.plot([100 * r['benign_block_alarm_rate'] for r in blk], [100 * r['recall_1s'] for r in blk], color=col, label=fam if k == 0 else None)
            for r in rows:
                if r['nominal_alpha'] == .01:
                    ax.plot(100 * r['benign_block_alarm_rate'], 100 * r['recall_1s'], marker='o' if r['policy'] == 'block' else 's', ms=3.2, color=col, mfc='white' if r['policy'] == 'message' else col, ls='none')
        ax.set_xscale('log'); ax.set_title(labels[name]); ax.set_xlabel('Benign blocks flagged (%)'); ax.grid(alpha=.15, lw=.4)
        ax.text(-0.04, 1.06, 'abc'[k], transform=ax.transAxes, ha='right', va='bottom', fontsize=10)
    axs[0].set_ylabel('Episodes flagged within 1 s (%)')
    fig.legend(loc='lower center', ncol=3, fontsize=7.5, frameon=False); fig.tight_layout(rect=(0, .14, 1, 1))
    fig.savefig(OUT / 'figure1_threshold_sweep.png'); plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(5.7, 2.4))
    for k, (ax, name) in enumerate(zip(axs, labels)):
        for d, lab, col in [(ucal, 'Urban validation', '#6c91ad'), (utest, 'Urban test', '#1b3f5f')]:
            _, _, m = blocks(d, scorers[name](d['X'])); m = np.sort(m)
            ax.plot(m, 100 * (1 - np.arange(1, len(m) + 1) / len(m)), color=col, label=lab if k == 0 else None)
        ax.axvline(thr[name]['block'], color='#b23a48', ls='--', lw=.8, label='Source threshold' if k == 0 else None)
        ax.axvline(thr[name]['target_block'], color='#2f7f5f', ls=':', lw=1.0, label='Target threshold' if k == 0 else None)
        ax.set_yscale('log'); ax.set_ylim(.01, 100); ax.set_title(labels[name]); ax.set_xlabel('Block maximum score'); ax.grid(alpha=.15, lw=.4)
        ax.text(-0.04, 1.06, 'abc'[k], transform=ax.transAxes, ha='right', va='bottom', fontsize=10)
    axs[0].set_ylabel('Blocks above score (%)')
    fig.legend(loc='lower center', ncol=4, fontsize=7.5, frameon=False); fig.tight_layout(rect=(0, .1, 1, 1))
    fig.savefig(OUT / 'figure2_urban_block_maxima.png'); plt.close(fig)


if __name__ == '__main__':
    main()
