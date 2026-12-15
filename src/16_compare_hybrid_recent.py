"""Measure the end-to-end system against the Recent baseline without fitting anything."""
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from utils_eval import paired_within_user_test

ROOT = Path(__file__).resolve().parents[1] / 'outputs'
RES = ROOT / 'results'
TRAD = RES / 'traditional'


def main():
    nmae_diff = importlib.import_module('10_significance_and_robustness').nmae_diff_cluster
    test = pd.read_parquet(ROOT/'data/dataset_tabular.parquet', columns=[
        'uid', 'date', 'split', 'vid_seq_idx', 'y_engage', 'y_deep10', 'y_rel_ratio'
    ]).query("split == 'test'").reset_index(drop=True)
    preds = pd.read_parquet(RES/'mmoe_test_preds_and_gates.parquet')
    for field in ('uid','date'):
        np.testing.assert_array_equal(preds[field], test[field])
    with np.load(TRAD/'lgb_Recent.npz') as z:
        np.testing.assert_array_equal(z['uid'], test.uid)
        np.testing.assert_array_equal(z['idx'], test.vid_seq_idx)
        recent = z['pred']
    with np.load(TRAD/'lgb_Full.npz') as z:
        np.testing.assert_array_equal(z['idx'], test.vid_seq_idx)
        for j, t in enumerate(['eng','deep','rel']):
            np.testing.assert_allclose((z['pred'][j]+preds[f'p_{t}_mmoe'])/2, preds[f'p_{t}_hybrid'], atol=1e-6)
    model = json.loads((RES/'robustness_audit.json').read_text('utf8'))['refit_comparison_metrics']['hybrid']
    baseline = json.loads((TRAD/'metrics.json').read_text('utf8'))['models']['lgb_Recent']
    stats = {}
    for j, (tag, col, metric) in enumerate([('eng','y_engage','eng_within_user_auc'),('deep','y_deep10','deep_within_user_auc'),('rel','y_rel_ratio','rel_nmae')]):
        args = (test.uid.to_numpy(), test[col].to_numpy(), preds[f'p_{tag}_hybrid'].to_numpy(dtype=float), recent[j])
        d = paired_within_user_test(*args, n_boot=2000,seed=0) if j<2 else nmae_diff(*args,n_boot=1000,seed=3)
        np.testing.assert_allclose(d['diff'],model[metric]-baseline[metric],atol=1e-7)
        stats[metric] = d
    stats['relative_error_reduction'] = 1-model['rel_nmae']/baseline['rel_nmae']
    stats['definition']='Hybrid minus LightGBM-Recent, 2025-11-03 to 2025-11-30, exploratory user bootstrap, unadjusted'
    payload = json.dumps(stats, indent=2,allow_nan=False)
    (TRAD/'hybrid_vs_recent.json').write_text(payload+'\n',encoding='utf8')
    print(payload)


if __name__ == '__main__':
    main()
