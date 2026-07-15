# Explainable Hybrid Ensemble Deep Learning for Biomedical Waste Classification

[![IEEE Access](https://img.shields.io/badge/IEEE%20Access-2026-blue)]()
[![Python](https://img.shields.io/badge/Python-3.10+-green)]()
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18-orange)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)]()

**Paper:** Explainable Hybrid Ensemble Deep Learning Framework for Transparent Biomedical Waste Classification in Smart Healthcare Environments  
**Journal:** IEEE Access, 2026  
**DOI:** *(update after acceptance)*

---

## Key Results

| Metric | Value |
|---|---|
| Accuracy | **97.52% ± 0.14%** |
| Macro F1 | **97.59%** |
| Macro AUC | **0.9996** |
| Cohen's Kappa | **97.31%** |
| Inference latency | **17.54 ms** (NVIDIA H100 80 GB) |

---

## Repository Structure

```
├── latex/
│   ├── paper1_ieee_access_v8.tex   ← Full IEEE Access LaTeX source
│   ├── paper1_ieee_access_v8.pdf   ← Final compiled PDF (18 pages)
│   ├── ieeeaccess.cls
│   └── IEEEtran.cls
├── figures/
│   ├── fig1_samples.png            ← 13-class sample images
│   ├── fig2_preprocessing.png      ← 6-stage preprocessing pipeline
│   ├── fig4_final.png              ← System architecture (6-layer)
│   ├── fig6_training_curves.png    ← Training curves per backbone
│   ├── fig7_confusion_matrix.png   ← 13×13 confusion matrix
│   ├── fig8_roc_auc.png            ← Multi-class ROC curves
│   ├── fig9_precision_recall.png   ← PR curves
│   ├── fig10_shap_attribution.png  ← SHAP attribution maps
│   ├── fig11_shap_summary.png      ← SHAP feature importance
│   ├── fig12_gradcam_inception.png ← Grad-CAM (InceptionV3)
│   ├── fig13_gradcam_comparison.png← Grad-CAM cross-model
│   ├── fig14_sota_comparison.png   ← SOTA bar chart
│   └── fig15_misclassifications.png← 12 hardest errors
├── code/
│   ├── train_ensemble.py           ← Two-phase transfer learning + 5-fold CV
│   └── evaluate.py                 ← Metrics from saved .npy probability files
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Dataset

**Medical Waste Dataset 4.0** — Bruno et al., Zenodo 2023  
Download: https://zenodo.org/record/7709001

```
MedicalWaste4/
├── gauze/  glove_pair_latex/  glove_pair_nitrile/  glove_pair_surgery/
├── glove_single_latex/  glove_single_nitrile/  glove_single_surgery/
├── medical_cap/  medical_glasses/  shoe_cover_pair/  shoe_cover_single/
├── test_tube/  urine_bag/
```

13 classes · 5,520 images · OAK-D stereo camera · 1920×1080 RGB

---

## Setup

```bash
git clone https://github.com/rajamesoft-nbraja/biomedical-waste-ensemble-xai.git
cd biomedical-waste-ensemble-xai
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

---

## Training

```bash
python code/train_ensemble.py \
    --data_dir  ./data/MedicalWaste4 \
    --output_dir ./results \
    --gpu 0
```

Runs group-aware 5-fold cross-validation with two-phase transfer learning on each of InceptionV3, ResNet50 and MobileNetV2.  
Estimated runtime: ~4 h on NVIDIA H100 80 GB.

---

## Evaluation (from saved probability files)

```bash
# Single fold
python code/evaluate.py --probs_dir ./results/fold_0

# All 5 folds
python code/evaluate.py --probs_dir ./results --all_folds
```

---

## Compiling the LaTeX

```bash
cd latex
pdflatex paper1_ieee_access_v8.tex
pdflatex paper1_ieee_access_v8.tex
pdflatex paper1_ieee_access_v8.tex
```

---

## Citation

```bibtex
@article{arumugam2026ensemble,
  title   = {Explainable Hybrid Ensemble Deep Learning Framework for
             Transparent Biomedical Waste Classification in Smart Healthcare Environments},
  author  = {[Authors]},
  journal = {IEEE Access},
  year    = {2026},
  doi     = {}
}
```

---

## License

Code: MIT · Paper: © IEEE Access
