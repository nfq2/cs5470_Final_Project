import unittest
from tip_localization.prepare import make_split


class SplitTests(unittest.TestCase):
    def fixture(self,n=10):
        rows=[dict(case=str(i),tip_x='123',tip_y='456') for i in range(n)]
        audit=dict(folds=[dict(fold=0,eligible_tip_candidates=[str(i) for i in range(n)])],
                   auxiliary_group_ids=dict(tip={str(i):str(i//2) for i in range(n)}))
        return audit,rows

    def test_grouped_and_reproducible(self):
        audit,rows=self.fixture()
        split=make_split(audit,rows,0)
        self.assertEqual(split,make_split(audit,rows,0))
        self.assertFalse({split['groups'][c] for c in split['train']} &
                         {split['groups'][c] for c in split['validation']})
        self.assertEqual(set(split['train']+split['validation']),{r['case'] for r in rows})

    def test_two_images_blocked(self):
        with self.assertRaises(ValueError):
            make_split(*self.fixture(2),0)

    def test_no_extra_labels_enter_split(self):
        audit,rows=self.fixture()
        rows.append(dict(case='excluded',tip_x='1',tip_y='1'))
        split=make_split(audit,rows,0)
        self.assertNotIn('excluded',split['train']+split['validation'])

    def test_bad_hash_audit_blocks(self):
        audit,rows=self.fixture()
        audit['manifest_hash_mismatches']=['x']
        with self.assertRaises(ValueError):
            make_split(audit,rows,0)


class StandaloneTests(unittest.TestCase):
    def test_all_development_cases_included(self):
        from tip_localization.prepare import make_standalone_split
        audit, rows = SplitTests().fixture()
        audit['folds'][0]['eligible_tip_candidates'] = ['0', '1']
        result = make_standalone_split(audit, rows, ['held_f1'])
        self.assertEqual(set(result['train']+result['validation']), {r['case'] for r in rows})
        self.assertEqual(result['mode'], 'standalone')
        self.assertIsNone(result['fold'])
        self.assertFalse({result['groups'][c] for c in result['train']} &
                         {result['groups'][c] for c in result['validation']})

    def test_heldout_overlap_rejected(self):
        from tip_localization.prepare import make_standalone_split
        audit, rows = SplitTests().fixture()
        with self.assertRaises(ValueError):
            make_standalone_split(audit, rows, ['0_f2'])
