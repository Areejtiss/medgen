"""Demo: synthetic blood cells and chest X-ray anomaly maps."""

import medgen  # noqa: F401, I001  (selects the Keras backend before anything imports keras)

import os

import numpy as np
import streamlit as st
from PIL import Image

from medgen.data import XRAY_NORMAL, load
from medgen.evaluate import ALARM_QUANTILE, unexplained_variance
from medgen.figures import error_colors, error_map, interpolate, tile
from medgen.store import load_model

MODELS = os.environ.get("MEDGEN_MODELS", "models")
DATA = os.environ.get("MEDGEN_DATA", "data")

st.set_page_config(page_title="MedGen", page_icon=":material/biotech:")


@st.cache_resource
def model(name: str):
    return load_model(name, MODELS)


@st.cache_resource(show_spinner="Loading X-rays...")
def xrays():
    data = load("xray", DATA)
    healthy = data.val.only(XRAY_NORMAL).images
    rebuilt, _ = error_map(model("xray-ae"), healthy)
    threshold = np.quantile(unexplained_variance(rebuilt, healthy), ALARM_QUANTILE)
    return data, float(threshold)


def enlarge(images: np.ndarray, columns: int, scale: int = 4) -> Image.Image:
    sheet = Image.fromarray(tile(images, columns))
    return sheet.resize((sheet.width * scale, sheet.height * scale), Image.NEAREST)


st.title("MedGen")
st.caption("A learning project on 28x28 images. Not a medical device.")
view = st.segmented_control(
    "Mode",
    ["Generate cells", "Morph cells", "Check an X-ray"],
    default="Generate cells",
    required=True,
    key="view",
)

if view == "Check an X-ray":
    data, threshold = xrays()
    kind = st.segmented_control(
        "Test images", data.classes, default=data.classes[0], required=True, key="kind"
    )
    images = data.test.only(data.classes.index(kind)).images
    index = st.slider("Image", 0, len(images) - 1, 0, key="index")
    image = images[index : index + 1]
    rebuilt, errors = error_map(model("xray-ae"), image)
    score = float(unexplained_variance(rebuilt, image)[0])
    panels = [("X-ray", image), ("Rebuilt", rebuilt), ("Error", error_colors(errors))]
    for column, (caption, panel) in zip(st.columns(3), panels, strict=True):
        column.image(enlarge(panel, 1, 8), caption, alt=f"{caption} panel", width="stretch")
    verdict = "above" if score > threshold else "below"
    st.markdown(f"Anomaly score **{score:.1%}**, {verdict} the alarm threshold of {threshold:.1%}.")
    st.caption(
        "The score is the share of the image the autoencoder cannot explain. It has only seen "
        "healthy lungs. The threshold is the score that 95% of "
        "healthy validation images stay under."
    )
else:
    gan = model("blood-gan")
    classes = medgen.data.SOURCES["blood"].classes[: gan.num_classes]
    seed = st.number_input("Seed", 0, 1_000_000, 0, key="seed", help="Changes the drawn cells.")

    def draw(cell: str, count: int, offset: int = 0) -> np.ndarray:
        noise = np.random.default_rng(seed + offset).standard_normal((count, gan.noise_dim))
        return gan.generate(np.full(count, classes.index(cell)), noise)

    if view == "Generate cells":
        cell = st.selectbox("Cell type", classes, key="cell")
        st.image(enlarge(draw(cell, 24), 8), alt=f"24 synthetic {cell} images", width="stretch")
    else:
        left, right = st.columns(2)
        start = left.selectbox("From", classes, key="start")
        end = right.selectbox("To", classes, index=1, key="end")
        steps = interpolate(model("blood-vae"), draw(start, 1)[0], draw(end, 1, 1)[0], 16)
        st.image(enlarge(steps, 8), alt=f"16 steps from {start} to {end}", width="stretch")
        st.caption("The GAN draws both endpoints; the VAE encodes them and walks between them.")
