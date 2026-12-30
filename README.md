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

The first version suffered from mode collapse: for four of the eight cell types it drew almost the same image every time. The current version adds a mode-seeking loss and is being retrained; its weights and scores will be added here.

## Quick start

```bash
git clone https://github.com/Areejtiss/medgen.git
cd medgen
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,app]"

medgen download                       # 40 MB
medgen train all                      # or one of: xray-ae xray-vae blood-ae blood-vae blood-gan
medgen evaluate                       # writes results/metrics.json
medgen figures                        # writes results/figures/
medgen sample neutrophil -n 16        # needs the trained GAN
streamlit run app/streamlit_app.py    # demo
pytest
```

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
