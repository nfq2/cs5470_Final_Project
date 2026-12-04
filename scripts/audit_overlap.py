"""Read-only cross-package audit. Keep its identifying JSON output on Perlmutter.

Conservative connected groups use every known member episode and anatomy ID.
Unknown mappings remain explicitly uncertain. Does not open held-out labels.
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.data import load_all_folds


def episode(case):
    return Path(case).stem.rsplit('_f', 1)[0]


def audit(short, long, extra):
    cases, folds = load_all_folds(short)
    samples = json.loads((extra / 'manifest.json').read_text())['samples']
    held = {episode(line.strip()) for line in (long / 'heldout-cases.txt').read_text().splitlines()
            if line.strip() and not line.lstrip().startswith('#')}
    with (long / 'labels.csv').open(newline='') as handle:
        labels = list(csv.DictReader(handle))
    parent = {}

    def root(key):
        parent.setdefault(key, key)
        if parent[key] != key:
            parent[key] = root(parent[key])
        return parent[key]

    def union(keys):
        keys = list(keys)
        for key in keys[1:]:
            parent[root(key)] = root(keys[0])

    mapped = set()
    for sample in samples:
        members = set(sample.get('member_episodes', [])) | {sample['source_episode']}
        mapped.update(members)
        union(['episode:' + e for e in members] + ['anatomy:' + sample['anatomy']])

    # Compute hashes from actual files rather than trusting manifest hashes.
    hashes = defaultdict(list)
    by_episode = defaultdict(set)
    def add(path, ep, identity):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hashes[digest].append(identity)
        by_episode[digest].add(ep)
        return digest

    seen = set()
    for case in cases:
        for relative in set(case['clean_paths'] + case['paths']):
            key = (relative, case['episode'])
            if key not in seen:
                add(short / relative, case['episode'], 'short:' + relative)
                seen.add(key)
    for path in sorted((long / 'frames').glob('*.png')):
        add(path, episode(path.stem), 'long:' + path.name)
    mismatches = []
    for sample in samples:
        digest = add(extra / sample['image_path'], sample['source_episode'], 'extra:' + sample['case'])
        if sample.get('image_sha256') and digest != sample['image_sha256']:
            mismatches.append(sample['case'])
    for episodes in by_episode.values():
        union(['episode:' + e for e in episodes])

    def group(ep):
        return root('episode:' + ep)

    held_groups = {group(e) for e in held}
    output = {'manifest_hash_mismatches': mismatches,
              'duplicate_image_groups': [v for v in hashes.values() if len(v) > 1],
              'uncertainty': 'No known overlap is not proof of independent anatomy; mappings are incomplete.',
              'short_episodes_without_anatomy_mapping': sorted({c['episode'] for c in cases} - mapped),
              'long_dev_episodes_without_anatomy_mapping': sorted({episode(r['case']) for r in labels} - mapped),
              'folds': []}
    for fold in folds:
        protected = {cases[i]['episode'] for part in ('validation', 'test') for i in fold[part]}
        protected_groups = {group(e) for e in protected}
        forbidden = held_groups | protected_groups
        eligible_maps, excluded_maps, eligible_tips, excluded_tips = [], [], [], []
        for sample in samples:
            (excluded_maps if group(sample['source_episode']) in forbidden else eligible_maps).append(sample['case'])
        for row in labels:
            (excluded_tips if group(episode(row['case'])) in forbidden else eligible_tips).append(row['case'])
        group_sets = {part: {group(cases[i]['episode']) for i in fold[part]}
                      for part in ('train', 'validation', 'test')}
        output['folds'].append({'fold': fold['fold'],
            'eligible_vessel_candidates': eligible_maps, 'excluded_vessels': excluded_maps,
            'eligible_tip_candidates': eligible_tips, 'excluded_tips': excluded_tips,
            'short_train_validation_shared_groups': len(group_sets['train'] & group_sets['validation']),
            'short_train_test_shared_groups': len(group_sets['train'] & group_sets['test'])})
    output['auxiliary_group_ids'] = {
        'vessel': {s['case']: group(s['source_episode']) for s in samples},
        'tip': {r['case']: group(episode(r['case'])) for r in labels}}
    output['globally_excluded_vessels'] = [s['case'] for s in samples if group(s['source_episode']) in held_groups]
    output['review_required_before_auxiliary_training'] = True
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--short-root', type=Path, required=True)
    parser.add_argument('--long-root', type=Path, required=True, help='Long-horizon dataset/ directory')
    parser.add_argument('--extra-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a new file')
    result = audit(args.short_root, args.long_root, args.extra_root)
    with args.output.open('x') as handle:
        json.dump(result, handle, indent=2)
    print('Audit saved. Globally excluded vessel maps:', len(result['globally_excluded_vessels']))
    for fold in result['folds']:
        print('Fold', fold['fold'], 'vessel candidates', len(fold['eligible_vessel_candidates']),
              'tip candidates', len(fold['eligible_tip_candidates']))
    if result['manifest_hash_mismatches']:
        raise SystemExit('Image hash mismatches detected; investigate before training')
