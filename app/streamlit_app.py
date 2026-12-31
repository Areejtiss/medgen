"""MedGen demo: entry point and navigation."""

import streamlit as st

st.set_page_config(layout="wide")

page = st.navigation(
    [
        st.Page(
            "app_pages/overview.py",
            title="Overview",
            icon=":material/home:",
            default=True,
            help="What the project does, its main results and where to start.",
        ),
        st.Page(
            "app_pages/generate.py",
            title="Generate cells",
            icon=":material/bloodtype:",
            help="Draw synthetic blood cells of a chosen type, then spot the real ones.",
        ),
        st.Page(
            "app_pages/morph.py",
            title="Morph cells",
            icon=":material/swap_horiz:",
            help="Walk through the VAE's latent space from one blood cell to another.",
        ),
        st.Page(
            "app_pages/xray.py",
            title="Check an X-ray",
            icon=":material/radiology:",
            help="See how an autoencoder trained on healthy lungs scores test X-rays.",
        ),
        st.Page(
            "app_pages/results.py",
            title="Results",
            icon=":material/bar_chart:",
            help="Test-set scores of every model, baselines and the training replay.",
        ),
        st.Page(
            "app_pages/explained.py",
            title="How it works",
            icon=":material/school:",
            help="Every step of the project in plain words, and the reason behind each choice.",
        ),
    ],
    position="top",
)
# A fixed reading width keeps the images at a sensible size on large screens.
with st.container(horizontal_alignment="center"), st.container(width=1120):
    page.run()
    st.caption("MedGen is a learning project on 28x28 pixel images. It is not a medical device.")
