"""Cached models, data and image helpers shared by the demo pages."""

import medgen  # noqa: F401, I001  (selects the Keras backend before anything imports keras)

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from medgen.data import SOURCES, XRAY_NORMAL, load
from medgen.evaluate import unexplained_variance
from medgen.figures import tile
from medgen.store import load_model, load_record

ROOT = Path(__file__).resolve().parents[1]
MODELS = os.environ.get("MEDGEN_MODELS", str(ROOT / "models"))
DATA = os.environ.get("MEDGEN_DATA", str(ROOT / "data"))


@st.cache_resource(show_spinner="Loading the model...")
def model(name: str):
    return load_model(name, MODELS)


@st.cache_resource(show_spinner="Loading the images (downloaded on first use)...")
def dataset(name: str):
    return load(name, DATA)


@st.cache_data
def metrics() -> dict:
    return json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))


@st.cache_data
def history(name: str) -> dict:
    return load_record(name, MODELS)["history"]


@st.cache_data
def snapshots() -> np.ndarray:
    """Samples drawn from fixed noise after each GAN epoch: (epochs, images, 28, 28, 3)."""
    return np.load(Path(MODELS) / "blood-gan-snapshots.npz")["images"]


def cell_types() -> tuple[str, ...]:
    return SOURCES["blood"].classes[: model("blood-gan").num_classes]


def draw_cells(cell: str, count: int, seed: int) -> np.ndarray:
    """Generate `count` cells of one type; the same seed gives the same cells."""
    gan = model("blood-gan")
    noise = np.random.default_rng(seed).standard_normal((count, gan.noise_dim))
    return gan.generate(np.full(count, cell_types().index(cell)), noise)


def real_cells(cell: str, count: int, seed: int) -> np.ndarray:
    """Pick `count` real test cells of one type."""
    images = dataset("blood").test.only(cell_types().index(cell)).images
    picks = np.random.default_rng(seed).choice(len(images), count, replace=len(images) < count)
    return images[picks]


def rebuild(images: np.ndarray) -> np.ndarray:
    autoencoder = model("xray-ae")
    return autoencoder.decode(autoencoder.encode(images))


@st.cache_data(show_spinner="Scoring the X-rays...")
def xray_scores() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (healthy validation scores, test scores, test labels)."""
    data = dataset("xray")
    healthy, test = data.val.only(XRAY_NORMAL).images, data.test.images
    return (
        unexplained_variance(rebuild(healthy), healthy),
        unexplained_variance(rebuild(test), test),
        data.test.labels,
    )


def sheet(images: np.ndarray, columns: int, scale: int = 6) -> Image.Image:
    """Tile images and enlarge them without smoothing, so the real pixels stay visible."""
    picture = Image.fromarray(tile(images, columns))
    return picture.resize((picture.width * scale, picture.height * scale), Image.NEAREST)


def next_seed(key: str) -> None:
    """Button callback: move a seed kept in the session to its next value."""
    st.session_state[key] = st.session_state.get(key, 0) + 1


def curves(title: str, series: dict[str, list[float]], alt: str, *, log: bool = False) -> None:
    """Draw one value per epoch for each named series."""
    # Runs may differ in length, so the shorter one is padded with gaps.
    frame = pd.DataFrame({name: pd.Series(values) for name, values in series.items()})
    frame.insert(0, "epoch", [str(i + 1) for i in range(len(frame))])
    lines = [
        {
            "type": "line",
            "name": name,
            "showSymbol": False,
            "encode": {"x": "epoch", "y": name, "tooltip": [name]},
        }
        for name in series
    ]
    st.echarts_chart(
        {
            "title": {"text": title, "left": 0},
            "legend": {"show": len(series) > 1, "top": 28, "left": 0},
            "tooltip": {"trigger": "axis"},
            "grid": {"top": 75},
            "dataset": {"source": frame},
            "xAxis": {"type": "category", "name": "Epoch", "nameLocation": "middle", "nameGap": 28},
            "yAxis": {"type": "log"} if log else {"min": 0},
            "series": lines,
        },
        height=310,
        key=f"curve_{title}",
        alt=alt,
    )
