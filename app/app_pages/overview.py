import numpy as np
import streamlit as st
from demo_lib import cell_types, draw_cells, metrics, sheet

types = cell_types()
scores = metrics()
methods, samples = scores["xray"]["methods"], scores["blood"]["samples"]

text, picture = st.columns([1, 1.15], gap="large", vertical_alignment="center")
with text:
    st.title("MedGen: generative AI on medical images")
    st.markdown(
        "Can a computer **draw** realistic blood cells? Can it **spot** a sick lung after seeing "
        "only healthy ones? This project tries both."
    )
    with st.container(horizontal=True):
        st.page_link("app_pages/generate.py", label="Start the demo", icon=":material/play_arrow:")
        st.page_link("app_pages/explained.py", label="How it works", icon=":material/school:")
with picture:
    mosaic = np.stack([draw_cells(cell, 4, seed) for seed, cell in enumerate(types)], axis=1)
    st.image(
        sheet(mosaic.reshape(-1, *mosaic.shape[2:]), len(types)),
        "None of these cells exist. The network drew them, one column per cell type.",
        width="stretch",
        alt="Synthetic blood cells drawn by the GAN, one column per cell type",
    )

st.header("Three networks, three ideas")
with st.grid(3):
    with st.card("Autoencoder: the artist", icon=":material/radiology:"):
        st.markdown(
            "Looks at an image, keeps a short summary, then **redraws it from memory**. Trained on "
            "healthy lungs, it struggles with sick ones."
        )
        st.page_link("app_pages/xray.py", label="Check an X-ray", icon=":material/arrow_forward:")
    with st.card("VAE: the tidy library", icon=":material/swap_horiz:"):
        st.markdown(
            "Also redraws from a summary, but keeps **similar images close together**, so you can "
            "walk from one cell to another."
        )
        st.page_link("app_pages/morph.py", label="Morph two cells", icon=":material/arrow_forward:")
    with st.card("GAN: the forger", icon=":material/bloodtype:"):
        st.markdown(
            "A **forger** draws fake cells, a **detective** tries to catch them. Each makes the "
            "other better."
        )
        st.page_link(
            "app_pages/generate.py", label="Draw new cells", icon=":material/arrow_forward:"
        )

st.header("What we found")
found_cells, found_lungs = st.columns(2, border=True)
with found_cells:
    st.subheader("The GAN draws convincing cells")
    st.markdown("Sharpness of the images, where a real cell scores 1:")
    with st.container(horizontal=True):
        st.metric("GAN", f"{samples['gan']['sharpness_vs_real']:.2f}")
        st.metric("VAE", f"{samples['vae_prior']['sharpness_vs_real']:.2f}")
with found_lungs:
    st.subheader("Finding sick lungs is harder")
    st.markdown("Score from 0.5 (a coin flip) to 1 (perfect):")
    with st.container(horizontal=True):
        st.metric("Autoencoder", f"{methods['ae']['auroc']:.2f}")
        st.metric("Contrast alone, no network", f"{methods['low_contrast']['auroc']:.2f}")
st.page_link("app_pages/results.py", label="See all results", icon=":material/bar_chart:")
