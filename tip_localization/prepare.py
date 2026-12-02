"""Create grouped tip splits from the existing audit; no image dependencies."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path


def make_split(audit, rows, fold, seed=42):
    if audit.get('manifest_hash_mismatches'):
        raise ValueError('Resolve audit image hash mismatches first')
    record = next(r for r in audit['folds'] if r['fold'] == fold)
    allowed = set(record['eligible_tip_candidates'])
    groups = audit['auxiliary_group_ids']['tip']
    lookup = {r['case']: r for r in rows}
    if len(lookup) != len(rows) or not allowed <= lookup.keys():
        raise ValueError('Duplicate labels or audit cases missing from labels.csv')
    by_group = {}
    for case in sorted(allowed):
        if case not in groups:
            raise ValueError('Missing group mapping: ' + case)
        row = lookup[case]
        x, y = float(row['tip_x']), float(row['tip_y'])
        if not (0 <= x < 1065 and 0 <= y < 1050):
            raise ValueError('Invalid native tip coordinates: ' + case)
        by_group.setdefault(groups[case], []).append(case)
    keys = sorted(by_group)
    if len(keys) < 2 or len(allowed) < 4:
        raise ValueError(f'Fold {fold}: only {len(allowed)} images in {len(keys)} groups; '
                         'need at least 4 images and 2 groups. Add eligible annotations; do not relax exclusions.')
    random.Random(seed).shuffle(keys)
    nval = max(1, round(len(keys) * 0.2))
    validation = sorted(c for k in keys[:nval] for c in by_group[k])
    train = sorted(allowed - set(validation))
    if len(train) < 2:
        raise ValueError('Grouped split leaves fewer than two training examples')
    return dict(fold=fold, seed=seed, train=train, validation=validation,
                groups={c: groups[c] for c in sorted(allowed)},
                uncertainty=audit.get('uncertainty'),
                purpose='Fold-specific auxiliary training; validation is not an unbiased test set')


def make_standalone_split(audit, rows, heldout, seed=42):
    """All labeled development cases; shared anatomy groups stay together internally."""
    cases = [r['case'] for r in rows]
    episode = lambda case: Path(case).stem.rsplit('_f', 1)[0]
    if set(cases) & set(heldout) or {episode(c) for c in cases} & {episode(c) for c in heldout}:
        raise ValueError('Development and held-out cases/recordings overlap')
    standalone_audit = dict(audit)
    standalone_audit['folds'] = [dict(fold=None, eligible_tip_candidates=cases)]
    result = make_split(standalone_audit, rows, None, seed)
    result['mode'] = 'standalone'
    result['purpose'] = ('Standalone long-horizon tip development; no short-horizon fold exclusions. '
                         'Not eligible for leakage-controlled short-horizon evaluation by default.')
    result['heldout_cases'] = sorted(heldout)
    result['heldout_anatomy_overlap'] = 'Not excluded; benchmark is recording-separated, not necessarily anatomy-separated.'
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--fold', type=int)
    mode.add_argument('--standalone', action='store_true')
    a = p.parse_args()
    with (a.data_root / 'labels.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    audit = json.loads(a.audit.read_text())
    if a.standalone:
        heldout = [line.strip() for line in (a.data_root / 'heldout-cases.txt').read_text().splitlines()
                   if line.strip() and not line.lstrip().startswith('#')]
        result = make_standalone_split(audit, rows, heldout)
    else:
        result = make_split(audit, rows, a.fold)
        result['mode'] = 'action_fold'
    result['audit_sha256'] = hashlib.sha256(a.audit.read_bytes()).hexdigest()
    result['labels_sha256'] = hashlib.sha256((a.data_root / 'labels.csv').read_bytes()).hexdigest()
    result['image_sha256'] = {c: hashlib.sha256((a.data_root / 'frames' / (c+'.png')).read_bytes()).hexdigest()
                              for c in result['train'] + result['validation']}
    with a.output.open('x') as f:
        json.dump(result, f, indent=2)
    print('Fold', a.fold, 'train:', len(result['train']), 'validation:', len(result['validation']),
          'groups:', len(set(result['groups'].values())))


if __name__ == '__main__':
    main()
