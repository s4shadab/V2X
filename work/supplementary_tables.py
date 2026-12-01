"""Writes Supplementary Tables S1-S6 of the manuscript as CSV files in results/supplementary/.

Run from the repository root after summarize_results.py and extended_analyses.py:

    python work/supplementary_tables.py
"""
import csv, os
from pathlib import Path

RELEASED = os.environ.get('V2X_RELEASED_RECEIVER') == '1'  # see run_study.py
R = Path('results_released' if RELEASED else 'results'); O = R / 'supplementary'; O.mkdir(parents=True, exist_ok=True)
SCORER = {'Physical': 'Physical residuals', 'IsolationForest': 'Isolation Forest', 'SupervisedTrees': 'Supervised trees'}
POLICY = {'message': 'Message', 'block': 'Block (source)', 'target_block': 'Block (target)'}


def load(name):
    with open(R / name, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def pct(x, digits=2):
    return f'{100 * float(x):.{digits}f}' if x not in ('', None) else ''


def num(x, digits):
    return f'{float(x):.{digits}f}' if x not in ('', None) else ''


def seconds(x):
    if x in ('', None):
        return ''
    x = float(x)
    return f'{x:.2f}' if x == 0 or x >= 0.01 else f'{x:.2e}'


def area(scenario):
    return 'Highway' if 'highway' in scenario else 'Urban'


def write(name, header, rows):
    with open(O / name, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    print('WROTE', O / name, len(rows), flush=True)


# Table S1. Join between attack-archive records and the unmodified receiver log.
rows = []
for r in load('join_audit.csv'):
    m = float(r['matching_fraction']) > 0
    rows.append([area(r['scenario']), r['attack'], r['messages'], r['malicious'], pct(r['matching_fraction']), r['nominal_duplicate_keys'],
                 r['matched_malicious_with_multiple_candidates'], pct(r['reception_time_equal']) if m else '',
                 seconds(r['max_abs_reception_time_difference_s']) if m else '', pct(r['generation_time_equal']) if m else '',
                 r['flip_messages_nearest_time_rule'], r['flip_messages_last_row_rule']])
write('table_S1_join_audit.csv', ['Scenario', 'Attack archive', 'Messages', 'Malicious', 'Matched (%)', 'Duplicate keys in unmodified log',
      'Matched records with several candidates', 'Reception time equal (%)', 'Largest reception-time difference (s)',
      'Generation time equal (%)', 'Warning-changing messages, nearest-time rule', 'Warning-changing messages, last-row rule'], rows)

# Table S2. Sender-level reporting on benign test traffic.
rows = [[area(r['scenario']), SCORER[r['model']], POLICY[r['policy']], r['receiver_blocks'], r['alarmed_blocks'], pct(r['block_alarm_rate']),
         r['reports'], num(r['reports_per_alarmed_block'], 2), pct(r['alarmed_blocks_with_multiple_senders']),
         num(r['reports_per_receiver_hour'], 1)] for r in load('reporting.csv')]
write('table_S2_reporting.csv', ['Scenario', 'Scorer', 'Threshold', 'Receiver blocks', 'Flagged blocks', 'Flagged blocks (%)', 'Reports',
      'Reports per flagged block', 'Flagged blocks with several senders (%)', 'Reports per receiver-hour'], rows)

# Table S3. Message load per block and share of blocks above the source and target block thresholds.
X = load('block_statistics.csv')
PART = {'highway_validation': 'Highway validation', 'highway_test': 'Highway test', 'urban_validation': 'Urban validation', 'urban_test': 'Urban test'}
rows = []
for p, label in PART.items():
    a = next(r for r in X if r['partition'] == p and r['quantity'] == 'messages_per_block')
    row = [label, a['blocks'], a['messages'], num(a['q0500'], 0), num(a['q0990'], 0), num(a['mean'], 1)]
    for m in SCORER:
        b = next(r for r in X if r['partition'] == p and r['quantity'] == 'block_maximum' and r['model'] == m)
        row += [pct(b['blocks_above_block']), pct(b['blocks_above_target_block'])]
    rows.append(row)
header = ['Partition', 'Blocks', 'Messages', 'Median messages per block', '99th percentile', 'Mean']
for m in SCORER.values():
    header += [m + ', source (%)', m + ', target (%)']
write('table_S3_block_statistics.csv', header, rows)

# Table S4. Warning-proxy sensitivity grid (supervised trees, block threshold, highway test partition).
W = [r for r in load('warning_sensitivity.csv') if r['model'] == 'SupervisedTrees' and 'highway' in r['scenario']]
ATTACKS = [('constantPositionOffset', 'Constant position offset'), ('positionMirroring', 'Position mirroring'), ('dataReplay', 'Replay'),
           ('randomPositionOffset', 'Random position offset'), ('reversedHeading', 'Reversed heading')]
rows = []
for h in sorted({float(r['horizon_s']) for r in W}):
    for dist in sorted({float(r['distance_m']) for r in W}):
        row = [f'{h:g}', f'{dist:g}']
        for attack, _ in ATTACKS:
            r = next(x for x in W if x['attack'] == attack and float(x['horizon_s']) == h and float(x['distance_m']) == dist)
            row += [r['flip_messages'], pct(r['flip_messages_flagged'])]
        rows.append(row)
header = ['Horizon (s)', 'Distance (m)']
for _, label in ATTACKS:
    header += [label + ', messages', label + ', flagged (%)']
write('table_S4_warning_sensitivity.csv', header, rows)

# Table S5. Highway benign block alarm rate by block duration.
S = load('sensitivity.csv')
rows = []
for dur in sorted({int(r['block_seconds']) for r in S}):
    g = {r['model']: r for r in S if int(r['block_seconds']) == dur}
    rows.append([dur, g['Physical']['calibration_blocks'], g['Physical']['test_blocks']] + [pct(g[m]['block_fpr']) for m in SCORER])
write('table_S5_block_duration.csv', ['Block duration (s)', 'Calibration blocks', 'Test blocks'] + [v + ' (%)' for v in SCORER.values()], rows)

# Table S6. Batch scoring time.
rows = [[SCORER[r['model']], r['messages'], num(r['batch_scoring_seconds'], 4), num(r['microseconds_per_message'], 2)] for r in load('runtime.csv')]
write('table_S6_scoring_time.csv', ['Scorer', 'Feature rows', 'Batch scoring time (s)', 'Microseconds per row'], rows)
print('SUPPLEMENTARY TABLES COMPLETE', flush=True)
