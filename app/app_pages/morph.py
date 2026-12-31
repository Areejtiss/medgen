import numpy as np
import streamlit as st
from demo_lib import cell_types, draw_cells, model, next_seed, real_cells, sheet

from medgen.figures import interpolate

STEPS = 11

st.title("Morph one cell into another")
st.markdown(
    "The VAE sums up each cell in **64 numbers** and keeps similar cells close together, like "
    "books in a tidy library. Walking from one cell to another shows what lies in between."
)

types = cell_types()
with st.container(horizontal=True, vertical_alignment="bottom"):
    start = st.selectbox("From", types, key="start", width=220)
    end = st.selectbox("To", types, index=len(types) - 1, key="end", width=220)
    source = st.segmented_control(
        "Endpoints", ["Real cells", "GAN cells"], default="Real cells", required=True, key="source"
    )
    st.button(
        "Other cells",
        icon=":material/refresh:",
        key="reshuffle",
        on_click=next_seed,
        args=("morph_seed",),
    )

seed = st.session_state.get("morph_seed", 0)
pick = real_cells if source == "Real cells" else draw_cells
first, last = pick(start, 1, 2 * seed)[0], pick(end, 1, 2 * seed + 1)[0]
latent = interpolate(model("blood-vae"), first, last, STEPS)
weights = np.linspace(0, 1, STEPS)[:, None, None, None]
fade = (1 - weights) * first + weights * last

st.subheader("Through the VAE's latent space")
st.image(sheet(latent, STEPS), width="stretch", alt=f"VAE steps from {start} to {end}")
st.subheader("Plain cross-fade of the pixels")
st.image(sheet(fade, STEPS), width="stretch", alt=f"Pixel cross-fade from {start} to {end}")
st.markdown(
    "Look at the middle. The cross-fade shows **two ghosts on top of each other**. The VAE tends "
    "to show **one cell** that changes shape, because its decoder has only learned to draw cells."
)

st.header("Look closely")
position = st.slider("Position between the two cells", 0, 100, 50, 10, "%d%%", key="position")
step = position * (STEPS - 1) // 100
for column, (caption, image) in zip(
    st.columns(4),
    [
        ("Start", first),
        (f"VAE at {position}%", latent[step]),
        (f"Cross-fade at {position}%", fade[step]),
        ("End", last),
    ],
    strict=True,
):
    column.image(sheet(image[None], 1, 10), caption, width="stretch", alt=f"{caption} cell")
st.caption(
    "The VAE's version is blurry even at 0% and 100%: it rebuilds the cell from 64 numbers, and "
    "its squared-error loss prefers a safe average over sharp detail."
)
