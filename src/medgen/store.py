"""Save and load trained models: weights plus the JSON needed to rebuild the network."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .models import SIZE, VAE, Autoencoder, ConditionalDCGAN


def build_model(config: dict):
    """Build an untrained model from `kind`, `channels` and its size settings."""
    channels = config["channels"]
    if config["kind"] == "gan":
        return ConditionalDCGAN(len(config["classes"]), config["noise_dim"], channels)
    model = {"ae": Autoencoder, "vae": VAE}[config["kind"]](config["latent_dim"], channels)
    model(np.zeros((1, SIZE, SIZE, channels), dtype="float32"))  # creates the weights
    return model


def _weights_owner(config: dict, model):
    # Sampling only needs the averaged generator, so that is all the GAN stores.
    return model.ema_generator if config["kind"] == "gan" else model


def save_model(name: str, model, config: dict, history: dict, root: Path | str) -> None:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    # A trained model also saves its optimizer, which triples the file. A fresh copy has none.
    fresh = build_model(config)
    _weights_owner(config, fresh).set_weights(_weights_owner(config, model).get_weights())
    _weights_owner(config, fresh).save_weights(root / f"{name}.weights.h5")
    text = json.dumps({"config": config, "history": history}, indent=1)
    (root / f"{name}.json").write_text(text + "\n", encoding="utf-8")


def load_record(name: str, root: Path | str = "models") -> dict:
    """Return the saved `{"config": ..., "history": ...}` of a model."""
    path = Path(root) / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Train it with: medgen train {name}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_model(name: str, root: Path | str = "models"):
    config = load_record(name, root)["config"]
    model = build_model(config)
    _weights_owner(config, model).load_weights(Path(root) / f"{name}.weights.h5")
    return model
