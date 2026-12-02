import json
import tempfile
import unittest
from pathlib import Path
from scripts.audit_overlap import audit


class AuditTest(unittest.TestCase):
    def test_transitive_anatomy_and_duplicate_exclusion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            short, long, extra = [root / name for name in ('short', 'long', 'extra')]
            for path in (short, long / 'frames', extra):
                path.mkdir(parents=True)
            cases = []
            for i in range(3):
                (short / f'{i}.png').write_bytes(f'pixels{i}'.encode())
                cases.append(dict(case_id=str(i), episode=f'e{i}', label=i % 2,
                    paths=[f'{i}.png'] * 7, clean_paths=[f'{i}.png'] * 7,
                    depth_relative_mm=[0]*6, history_offsets_s=[0]*6))
            (short / 'cases.jsonl').write_text('\n'.join(map(json.dumps, cases)))
            (short / 'splits.json').write_text(json.dumps([
                dict(fold=i, train=[(i+1)%3], validation=[(i+2)%3], test=[i]) for i in range(3)]))
            (long / 'labels.csv').write_text('case,tip_x,tip_y\ndev_f1,1,2\n')
            (long / 'frames/dev_f1.png').write_bytes(b'pixels0')
            (long / 'heldout-cases.txt').write_text('held_f1\n')
            samples = []
            for name, ep, anatomy, members in [('a','extra1','A',['held']),
                    ('b','extra2','A',[]), ('c','extra3','C',['e0'])]:
                (extra / f'{name}.png').write_bytes(name.encode())
                samples.append(dict(case=name, source_episode=ep, anatomy=anatomy,
                                    member_episodes=members, image_path=f'{name}.png'))
            (extra / 'manifest.json').write_text(json.dumps(dict(samples=samples)))
            result = audit(short, long, extra)
            self.assertEqual(set(result['globally_excluded_vessels']), {'a','b'})
            self.assertEqual(result['folds'][0]['eligible_vessel_candidates'], [])
            self.assertEqual(result['folds'][0]['eligible_tip_candidates'], [])
            self.assertEqual(result['folds'][2]['eligible_vessel_candidates'], ['c'])
            self.assertEqual(result['folds'][2]['eligible_tip_candidates'], ['dev_f1'])
            self.assertTrue(result['review_required_before_auxiliary_training'])


if __name__ == '__main__':
    unittest.main()
