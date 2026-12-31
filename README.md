# MedGen: generative deep learning on medical images

[![CI](https://github.com/Areejtiss/medgen/actions/workflows/ci.yml/badge.svg)](https://github.com/Areejtiss/medgen/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Three generative models, written in **Keras 3 with a PyTorch backend**, on two public medical image sets:

| Model | Data | Task |
| --- | --- | --- |
| Convolutional autoencoder and VAE | Chest X-rays | Learn healthy lungs only, then flag pneumonia as an anomaly |
| Conditional DCGAN | Blood cells, 8 types | Generate a cell of the requested type |
| VAE | Blood cells | Sample new cells and interpolate between real ones |

This is a learning project on 28x28 images, not a medical device.

## Finding pneumonia without ever seeing it

The models train on 1,214 healthy X-rays. At test time, an image they cannot rebuild well is suspicious.

![X-rays, reconstructions and errors](results/figures/xray_errors.png)

![AUROC of each method](results/figures/xray_auroc.png)

- **The textbook scores fail** (AUROC 0.54 to 0.56, where 0.5 is chance). Pneumonia makes lungs hazy, and hazy, low-contrast images are easy to rebuild.
- **Dividing the error by the image's own variance fixes this** (0.82 for both models).
- **The deep models do not beat a simple baseline.** Low contrast alone reaches 0.83, and the intervals overlap.

The corrected score was chosen on validation images, including sick ones, after the textbook scores had failed on the test set. The 0.82 is therefore not a fully blind result.

## Blood cells with a VAE

![VAE interpolation and samples](results/figures/blood_vae.png)

## Blood cells with a conditional DCGAN

![Real and generated blood cells](results/figures/blood_gan.png)

Scores on the 3,421 test cells:

| Samples | Fréchet distance ↓ | Precision ↑ | Recall ↑ | Sharpness (real = 1) |
| --- | --- | --- | --- | --- |
| Real training cells (reference) | 0.20 | 0.79 | 0.81 | 0.99 |
| **Conditional DCGAN** | 3.29 | 0.56 | 0.51 | **0.81** |
| VAE, z ~ N(0, I) | 9.79 | 0.63 | 0.20 | 0.23 |
| Autoencoder, Gaussian fitted to its codes | **0.90** | 0.49 | **0.63** | 0.30 |

No model wins everywhere. The GAN is the only one with sharp images and the only one that takes a cell type as input. The autoencoder's low Fréchet distance is partly an artefact: the metric lives in a PCA space that barely sees blur, which is why sharpness is listed beside it.

**Does the GAN draw the requested type?** The nearest real training cells agree with the requested label for 57% of generated cells, against 75% for real test cells (chance is about 12%). Platelets are the easiest (100%), immature granulocytes the hardest (36%).

### Fixing mode collapse

The first GAN drew almost the same image every time for four of the eight cell types, and its Fréchet distance barely showed it. Two changes followed: a per-class variety metric that exposes the problem, and a mode-seeking loss (Mao et al., 2019) that rewards different images for different noise.

| Test set | Fréchet ↓ | Recall ↑ | Precision ↑ | Label agreement ↑ |
| --- | --- | --- | --- | --- |
| Without mode-seeking loss | 5.76 | 0.16 | **0.85** | **0.68** |
| With mode-seeking loss | **3.29** | **0.51** | 0.56 | 0.57 |

Every class now has 0.88 to 1.14 times the variety of real cells. The price is lower precision and label agreement: some samples have bluish patches or a missing cell.

![GAN samples during training](results/figures/gan_training.gif)

![Training curves](results/figures/training_curves.png)

All numbers are in [`results/metrics.json`](results/metrics.json).

## Quick start

```bash
git clone https://github.com/Areejtiss/medgen.git
cd medgen
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,app]"

# The trained weights are included, so the demo and `sample` work right away.
medgen download                       # 40 MB
medgen train all                      # or one of: xray-ae xray-vae blood-ae blood-vae blood-gan
medgen evaluate                       # writes results/metrics.json
medgen figures                        # writes results/figures/
medgen sample neutrophil -n 16        # draws 16 neutrophils
python -m streamlit run app/streamlit_app.py    # demo
pytest
```

The demo draws cells, morphs one into another, scores X-rays with an adjustable alarm, plays "real or fake", and explains every step of the project.

No GPU is needed. On a laptop CPU (Intel i7-8650U), the autoencoders train in minutes and the GAN in about an hour.

## How it works

| File | Contents |
| --- | --- |
| [`data.py`](src/medgen/data.py) | Resumable, checksum-verified download; official train/val/test splits |
| [`models.py`](src/medgen/models.py) | Autoencoder, VAE (reparameterization, KL warm-up), conditional DCGAN with a custom PyTorch training step |
| [`train.py`](src/medgen/train.py) | Settings and training of the five models |
| [`metrics.py`](src/medgen/metrics.py) | Fréchet distance, precision/recall, per-class variety, AUROC with bootstrap intervals |
| [`evaluate.py`](src/medgen/evaluate.py) | Test-set evaluation and baselines |

- The autoencoder and VAE share one architecture (strided convolutions, batch normalization, transposed convolutions), so their differences come from the objective.
- GAN samples come from a running average of the generator's weights, which is steadier than the raw generator.

## Limitations

- 28x28 pixels removes most clinical detail.
- Sample quality is measured in a PCA space of the pixels, not with a pretrained network, so the Fréchet distances cannot be compared with published FID scores.
- One training run per model: the intervals cover the choice of test images, not the random seed.

## Data

[MedMNIST v2](https://medmnist.com/) (Yang et al., *Scientific Data*, 2023), CC BY 4.0: PneumoniaMNIST and BloodMNIST. The data is downloaded, not stored here.
