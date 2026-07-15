"""
Explainable Hybrid Ensemble Deep Learning Framework
for Biomedical Waste Classification — Training Script

Dataset : Medical Waste Dataset 4.0 (Bruno et al., 2023)
          https://zenodo.org/record/7709001
Backbones: InceptionV3, ResNet50, MobileNetV2 (two-phase transfer learning)
CV       : Group-aware 5-fold StratifiedGroupKFold (stereo-triplet safe)
Fusion   : Weighted average — optimal weights via grid search on 3-simplex

Usage:
    python code/train_ensemble.py \
        --data_dir  ./data/MedicalWaste4 \
        --output_dir ./results \
        --gpu 0
"""

import os, argparse, json
import numpy as np
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers, callbacks
from tensorflow.keras.applications import InceptionV3, ResNet50, MobileNetV2
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, f1_score,
                             roc_auc_score, cohen_kappa_score)

# ── constants ────────────────────────────────────────────────────────────────
CLASS_NAMES = [
    'gauze','glove_pair_latex','glove_pair_nitrile','glove_pair_surgery',
    'glove_single_latex','glove_single_nitrile','glove_single_surgery',
    'medical_cap','medical_glasses','shoe_cover_pair','shoe_cover_single',
    'test_tube','urine_bag',
]
N_CLASSES   = len(CLASS_NAMES)   # 13
IMG_SIZE    = 224
BATCH_SIZE  = 32
N_FOLDS     = 5


# ── data pipeline ────────────────────────────────────────────────────────────
def load_image(path, label, is_training=True):
    img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    if is_training:
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_brightness(img, 0.2)
        img = tf.image.random_contrast(img, 0.8, 1.2)
    return img, label


def make_dataset(paths, labels, is_training=True):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(lambda p, l: load_image(p, l, is_training),
                num_parallel_calls=tf.data.AUTOTUNE)
    if is_training:
        ds = ds.shuffle(1000)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def normalise(img, name):
    """Per-architecture normalisation (applied inside model)."""
    dispatch = {
        'InceptionV3':  tf.keras.applications.inception_v3.preprocess_input,
        'ResNet50':     tf.keras.applications.resnet50.preprocess_input,
        'MobileNetV2':  tf.keras.applications.mobilenet_v2.preprocess_input,
    }
    return dispatch[name](img)


# ── model builder ─────────────────────────────────────────────────────────────
def build_model(name):
    base_cls = {'InceptionV3': InceptionV3,
                'ResNet50':    ResNet50,
                'MobileNetV2': MobileNetV2}[name]
    inp  = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    norm = layers.Lambda(lambda x: normalise(x, name))(inp)
    base = base_cls(include_top=False, weights='imagenet', input_tensor=norm)
    x    = layers.GlobalAveragePooling2D()(base.output)
    x    = layers.BatchNormalization()(x)
    x    = layers.Dropout(0.5)(x)
    x    = layers.Dense(512, activation='relu')(x)
    x    = layers.Dropout(0.3)(x)
    out  = layers.Dense(N_CLASSES, activation='softmax', name='softmax')(x)
    return Model(inp, out, name=name)


def compile_and_fit(model, tr_ds, val_ds, out_dir, lr, epochs, frozen=False):
    for layer in model.layers:
        if hasattr(layer, 'trainable'):
            layer.trainable = not frozen
    model.compile(optimizer=optimizers.Adam(lr),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    ckpt = str(out_dir / f'{model.name}.h5')
    cbs  = [
        callbacks.ModelCheckpoint(ckpt, save_best_only=True,
                                  monitor='val_accuracy'),
        callbacks.EarlyStopping(patience=8, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(patience=3, factor=0.5, min_lr=1e-7),
    ]
    model.fit(tr_ds, validation_data=val_ds,
              epochs=epochs, callbacks=cbs, verbose=1)
    return model


# ── grid-search fusion ───────────────────────────────────────────────────────
def grid_search(probs, y_true, step=0.05):
    names = list(probs.keys())
    best_acc, best_w = 0.0, None
    grid = np.arange(0, 1 + step/2, step)
    for w1 in grid:
        for w2 in grid:
            w3 = max(0.0, 1.0 - w1 - w2)
            if w3 > 1 + 1e-9: continue
            ens = w1*probs[names[0]] + w2*probs[names[1]] + w3*probs[names[2]]
            acc = accuracy_score(y_true, ens.argmax(1))
            if acc > best_acc:
                best_acc = acc
                best_w   = {names[0]: float(w1),
                            names[1]: float(w2),
                            names[2]: float(w3)}
    return best_w, best_acc


# ── evaluation ───────────────────────────────────────────────────────────────
def metrics(probs, y_true, weights):
    ens   = sum(weights[b]*probs[b] for b in probs)
    preds = ens.argmax(1)
    oh    = np.eye(N_CLASSES)[y_true]
    return {
        'accuracy'  : float(accuracy_score(y_true, preds)),
        'macro_f1'  : float(f1_score(y_true, preds, average='macro', zero_division=0)),
        'macro_auc' : float(roc_auc_score(oh, ens, average='macro', multi_class='ovr')),
        'kappa'     : float(cohen_kappa_score(y_true, preds)),
        'n_errors'  : int((preds != y_true).sum()),
    }


# ── cross-validation ─────────────────────────────────────────────────────────
def run_cv(img_paths, labels, groups, out_dir):
    skf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    results = []

    for fold, (tr_idx, val_idx) in enumerate(
            skf.split(img_paths, labels, groups)):
        print(f"\n{'='*60}\nFold {fold+1}/{N_FOLDS}\n{'='*60}")
        fold_dir = out_dir / f'fold_{fold}'
        fold_dir.mkdir(parents=True, exist_ok=True)

        x_tr, x_val = img_paths[tr_idx], img_paths[val_idx]
        y_tr, y_val = labels[tr_idx],    labels[val_idx]
        tr_ds  = make_dataset(x_tr, y_tr, is_training=True)
        val_ds = make_dataset(x_val, y_val, is_training=False)

        probs = {}
        for name in ['InceptionV3', 'ResNet50', 'MobileNetV2']:
            print(f"\n── {name} ──")
            m = build_model(name)
            # Phase 1 — head only
            for l in m.layers: l.trainable = False
            m.layers[-1].trainable = True
            m = compile_and_fit(m, tr_ds, val_ds, fold_dir,
                                lr=1e-3, epochs=30, frozen=True)
            # Phase 2 — fine-tune all
            for l in m.layers: l.trainable = True
            m = compile_and_fit(m, tr_ds, val_ds, fold_dir,
                                lr=1e-5, epochs=20)
            probs[name] = m.predict(val_ds, verbose=0)
            np.save(fold_dir / f'f{fold}_{name}_probs.npy', probs[name])

        np.save(fold_dir / f'f{fold}_y_true.npy', y_val)

        best_w, _ = grid_search(probs, y_val)
        m_dict = metrics(probs, y_val, best_w)
        m_dict.update({'fold': fold, 'weights': best_w})
        results.append(m_dict)
        print(f"Fold {fold}: acc={m_dict['accuracy']:.4f}  "
              f"F1={m_dict['macro_f1']:.4f}  AUC={m_dict['macro_auc']:.4f}")

    json.dump(results, open(out_dir/'results_summary.json','w'), indent=2)
    return results


# ── main ─────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir',   required=True)
    ap.add_argument('--output_dir', default='./results')
    ap.add_argument('--gpu',        type=int, default=0)
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img_paths, labels, groups = [], [], []
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        for img in sorted(Path(args.data_dir, cls_name).glob('*.jpg')):
            img_paths.append(str(img))
            labels.append(cls_idx)
            groups.append(img.stem.split('_')[0])   # stereo-triplet ID

    img_paths = np.array(img_paths)
    labels    = np.array(labels)
    groups    = np.array(groups)
    print(f"Dataset: {len(img_paths)} images across {N_CLASSES} classes")

    results = run_cv(img_paths, labels, groups, out_dir)
    mean_acc = np.mean([r['accuracy'] for r in results])
    std_acc  = np.std([r['accuracy']  for r in results])
    print(f"\nFinal ensemble accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
