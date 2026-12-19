"""Recompute all 43 paper contrasts from numeric differences and counts."""
import argparse
import csv
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

LABELS = ['Fixed positions', 'No anchors', '2% prefix', 'Symmetric', 'TokenTune', 'TokenSeek', 'Full LoRA']
TASKS = ['r2egym_sft', 'codescout_pro', 'swenext']
PAIRS = [64, 128, 56]
RANDOMIZATIONS, BOOTSTRAPS = 100_000, 10_000


LONG_TASKS = ['qasper','scimrc_answerable','pira2_en_mrc','scientificqa_saikh2022','arxiv']
LONG_LABELS = ['Full LoRA','TokenTune','TokenSeek','TokenTune, matched positions','CoSelTune, ranked prefix']


def holm(p):
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def randomize(weighted, seed):
    """Swap labels under the paired null. Each row is one exchangeable unit."""
    rng = np.random.default_rng(seed)
    observed = np.abs(weighted.sum(0))
    hits = np.zeros(len(observed),dtype=int)
    for off in range(0, RANDOMIZATIONS, 1000):
        sign = 2*rng.integers(0,2,size=(min(1000, RANDOMIZATIONS-off),len(weighted)),dtype=np.int8)-1
        hits += (np.abs(sign @ weighted) >= observed-1e-12).sum(0)
    return (hits+1)/(RANDOMIZATIONS+1)


def intervals(arrays, seed, weights=None):
    """Paired bootstrap within each task. A CE replicate reweights whole replies."""
    rng = np.random.default_rng(seed)
    draws = np.zeros((BOOTSTRAPS, arrays[0].shape[1]))
    for a in arrays:
        for off in range(0,BOOTSTRAPS,500):
            indices = rng.integers(0,len(a),size=(min(500,BOOTSTRAPS-off),len(a)))
            if weights is None:
                reps = a[indices].mean(1)
            else:
                assert len(arrays)==1
                reps = (weights[:,None]*a)[indices].sum(1)/weights[indices].sum(1)[:,None]
            draws[off:off+len(reps)] += reps/len(arrays)
    return np.percentile(draws,[2.5,97.5],axis=0).T


def tests(d):
    rows = []
    def family(name, labels, arrays, seed, weights=None):
        if weights is None:
            units = np.vstack([a/(len(arrays)*len(a)) for a in arrays])
        else:
            units = arrays[0]*weights[:,None]/weights.sum()
        ci = intervals(arrays,seed,weights)
        count = len(units)
        p = randomize(units,seed+100)
        for label,delta,(lo,hi),raw,adj in zip(labels,units.sum(0),ci,p,holm(p),strict=True):
            rows.append(dict(family=name, comparison=label, examples=count, swap_units=len(units),
                             difference=delta, ci_low=lo, ci_high=hi, p=raw, p_holm=adj))
    panels = [d[k] for k in TASKS]
    assert [len(v) for v in panels] == PAIRS
    family('Macro F1, individual pairs', LABELS, panels, 20261216)
    family('Validation CE reduction',LABELS[:3],[d['val_loss_reduction']],20261212,weights=d['val_n'])
    family('CodeScout-Pro LCS F1',['Given 1 token','Given 32 tokens','Gap reduction'],[d['lcs']],614159)
    family('Opening accuracy, percentage points', ['Query source','Key/value source','Update direction','Update norm'],
           [d['opening_effects']], 614160)
    family('LongAlpaca, reference seed', LONG_LABELS, [d[k] for k in LONG_TASKS], 20261219)
    for i,(k,panel) in enumerate(zip(TASKS,panels,strict=True)):
        family(k+' token F1',LABELS,[panel],20261220+i)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).parent / "data"
    parser.add_argument("--out", type=Path, help="Write a fresh CSV to this path")
    args = parser.parse_args()
    with np.load(root / "paired_input.npz", allow_pickle=False) as archive:
        rows = tests(dict(archive))
    with (root / "paired_tests.csv").open(encoding="utf-8", newline="") as stream:
        for row, expected in zip(rows, csv.DictReader(stream), strict=True):
            for key, value in row.items():
                if isinstance(value, str):
                    if value != expected[key]:
                        raise ValueError(f"Mismatch in {key}: {value} vs {expected[key]}")
                else:
                    np.testing.assert_allclose(value, float(expected[key]), rtol=0, atol=1e-10)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"Verified {len(rows)} paired contrasts with {RANDOMIZATIONS:,} swaps "
          f"and {BOOTSTRAPS:,} bootstrap samples per family.")


if __name__ == "__main__":
    main()
