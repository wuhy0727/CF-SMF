import tempfile
import unittest
from pathlib import Path
from contextlib import redirect_stderr
from io import StringIO
import numpy as np
import pandas as pd
import analyse as a
from synthetic import generate


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / 'toy_run.npz'

    def test_invalid_inputs(self):
        for key, value in [('id_t','v0$_$0'), ('id_v','v0$_$1'), ('y_t',1),
                           ('class_v',4), ('sft_v',[.3,.3]), ('mmim_t',np.nan),
                           ('mult_logits_v',[100,-100])]:
            with self.subTest(key=key):
                d = generate()
                d[key][0] = value
                np.savez(self.file, **d)
                with self.assertRaises(ValueError):
                    a.load(self.file)
        d = generate()
        del d['bert_t']
        np.savez(self.file, **d)
        with self.assertRaisesRegex(ValueError, 'bert_t'):
            a.load(self.file)

    def test_ties_and_rejection(self):
        p = np.array([.9, .9, .6])
        y = np.array([1, 0, 0])
        for rule in ['emp','cp','bonf','sequence']:
            tau, _, _ = a.threshold(p, y, .1, rule)
            self.assertTrue(np.isinf(tau))
            self.assertTrue(np.isnan(a.evaluate(p,y,tau)['risk']))
        self.assertEqual(a.evaluate(p,y,.9)['accepted'], 2)

    def test_grid(self):
        w = a.weights('Tri')
        self.assertEqual(w.shape, (66,4))
        self.assertTrue((w >= 0).all())
        np.testing.assert_allclose(w.sum(1),1)

    def test_cli(self):
        np.savez(self.file, **generate())
        out = self.root/'run'
        args = ['--inputs',str(self.root),'--variant','synthetic','--out',str(out)]
        a.main(args+['--check'])
        self.assertFalse(out.exists())
        a.main(args)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            a.main(args)
        table = pd.read_csv(out/'toy_run.csv')
        self.assertEqual(set(table.method),set(a.METHODS))
        self.assertEqual(set(table.rule),{'emp','cp','bonf','sgr','sequence'})
        self.assertTrue((table.errors <= table.accepted).all())
        with np.load(out/'predictions'/self.file.name,allow_pickle=False) as z:
            for name in a.METHODS:
                rows = table[(table.method==name)&(table.K==5)&(table.seed==0)&(table.alpha==.1)&(table.unit=='video')&(table.steps==10)]
                self.assertEqual(len(rows),4)
                np.testing.assert_allclose(rows.full, ((z['p_'+name]>.5)==z['y']).mean())
                for phase, key in [('same','insample_'),('oof','accept_')]:
                    row = rows[(rows.phase==phase)&(rows.rule=='cp')].iloc[0]
                    np.testing.assert_array_equal(z[key+name], a.score(z['p_'+name])>=row.tau)
                    self.assertEqual(row.accepted,z[key+name].sum())


if __name__ == '__main__':
    unittest.main()
