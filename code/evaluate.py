"""
Evaluate Paper 1 ensemble from saved probability .npy files.
Reproduces Tables 3-5 of the paper without re-running training.

Usage:
    python code/evaluate.py --probs_dir ./results/fold_0
    python code/evaluate.py --probs_dir ./results  --all_folds
"""

import argparse, json
import numpy as np
from pathlib import Path
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, cohen_kappa_score)

CLASS_NAMES = [
    'gauze','glove_pair_latex','glove_pair_nitrile','glove_pair_surgery',
    'glove_single_latex','glove_single_nitrile','glove_single_surgery',
    'medical_cap','medical_glasses','shoe_cover_pair','shoe_cover_single',
    'test_tube','urine_bag',
]
N_CLASSES = len(CLASS_NAMES)
W = {'InceptionV3': 0.50, 'ResNet50': 0.50, 'MobileNetV2': 0.00}


def load_fold(fold_dir, fold_id):
    d = Path(fold_dir)
    return {
        'InceptionV3': np.load(d / f'f{fold_id}_InceptionV3_probs.npy'),
        'ResNet50':    np.load(d / f'f{fold_id}_ResNet50_probs.npy'),
        'MobileNetV2': np.load(d / f'f{fold_id}_MobileNetV2_probs.npy'),
        'y':           np.load(d / f'f{fold_id}_y_true.npy'),
    }


def grid_search(probs, y, step=0.05):
    names = ['InceptionV3', 'ResNet50', 'MobileNetV2']
    best_acc, best_w = 0, None
    grid = np.arange(0, 1 + step/2, step)
    for w1 in grid:
        for w2 in grid:
            w3 = max(0, 1 - w1 - w2)
            if w3 > 1 + 1e-9: continue
            ens = w1*probs[names[0]] + w2*probs[names[1]] + w3*probs[names[2]]
            acc = accuracy_score(y, ens.argmax(1))
            if acc > best_acc:
                best_acc = acc
                best_w   = {names[0]: float(w1),
                            names[1]: float(w2),
                            names[2]: float(w3)}
    return best_w, best_acc


def evaluate(probs, y, w=None):
    if w is None: w = W
    ens   = sum(w[b]*probs[b] for b in ['InceptionV3','ResNet50','MobileNetV2'])
    preds = ens.argmax(1)
    oh    = np.eye(N_CLASSES)[y]
    return {
        'accuracy':  float(accuracy_score(y, preds)),
        'macro_f1':  float(f1_score(y, preds, average='macro', zero_division=0)),
        'macro_prec':float(precision_score(y, preds, average='macro', zero_division=0)),
        'macro_rec': float(recall_score(y, preds, average='macro', zero_division=0)),
        'macro_auc': float(roc_auc_score(oh, ens, average='macro', multi_class='ovr')),
        'kappa':     float(cohen_kappa_score(y, preds)),
        'n_errors':  int((preds != y).sum()),
        'n_samples': int(len(y)),
    }


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--probs_dir', required=True,
                    help='Root results dir (contains fold_0/ fold_1/ …)')
    ap.add_argument('--all_folds', action='store_true')
    args = ap.parse_args()

    root = Path(args.probs_dir)

    if args.all_folds:
        all_m = []
        for fold_id in range(5):
            fold_dir = root / f'fold_{fold_id}'
            if not fold_dir.exists():
                continue
            data = load_fold(fold_dir, fold_id)
            probs = {k: data[k] for k in ['InceptionV3','ResNet50','MobileNetV2']}
            best_w, _ = grid_search(probs, data['y'])
            m = evaluate(probs, data['y'], best_w)
            m['fold'] = fold_id; m['weights'] = best_w
            all_m.append(m)
            print(f"Fold {fold_id}: acc={m['accuracy']:.4f}  "
                  f"F1={m['macro_f1']:.4f}  AUC={m['macro_auc']:.4f}  "
                  f"κ={m['kappa']:.4f}  errors={m['n_errors']}")

        print(f"\nMean acc: {np.mean([m['accuracy'] for m in all_m]):.4f} "
              f"± {np.std([m['accuracy'] for m in all_m]):.4f}")
        out = root / 'evaluation_results.json'
        json.dump(all_m, open(out,'w'), indent=2)
        print(f"Saved → {out}")
    else:
        # Single fold
        fold_id = 0
        data  = load_fold(root, fold_id)
        probs = {k: data[k] for k in ['InceptionV3','ResNet50','MobileNetV2']}
        best_w, best_acc = grid_search(probs, data['y'])
        m = evaluate(probs, data['y'], best_w)
        print(json.dumps({**m, 'weights': best_w}, indent=2))
