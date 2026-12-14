import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from final.xai import explain, metrics

ROOT = Path(__file__).resolve().parents[1]

class TestSavedResults(unittest.TestCase):
    def test_stacking_predictions(self):
        for h, expected in [(30, 1.1138), (96, 1.8113)]:
            folder = ROOT / f'results/final/full/ETTm_h{h}'
            w = json.loads((folder / 'selection.json').read_text())['weights']
            self.assertAlmostEqual(sum(w.values()), 1.0, places=8)
            with np.load(folder / 'forecasts.npz') as z:
                p = np.stack([z[n] for n in w], axis=-1).astype('float64')
                pred = p @ np.asarray(list(w.values()))
                np.testing.assert_allclose(pred, z['stacked'], rtol=1e-6, atol=1e-5)
                self.assertAlmostEqual(metrics(z['actual'], pred)['MAE'], expected, places=4)

    def test_shapley_and_pruning(self):
        for h, keep in [(30, 2), (96, 4)]:
            importance, scores, _ = explain(h, repeats=2)
            self.assertEqual(int(importance.kept.sum()), keep)
            self.assertLess(abs(scores.MAE.iloc[0] - scores.MAE.iloc[1]), 1e-10)
            self.assertTrue(np.isfinite(importance.PFI_mean).all())

    def test_history_saved(self):
        file = ROOT / 'results/slide_demo/history.csv'
        self.assertTrue(file.exists())
        h = pd.read_csv(file)
        self.assertEqual(h.history.astype(str).tolist(), ['512', 'full'])
        self.assertAlmostEqual(float(h.MAE.iloc[0]), 1.4533, places=4)
        self.assertAlmostEqual(float(h.MAE.iloc[1]), 1.1138, places=4)

if __name__ == '__main__':
    unittest.main()
