import streamlit as st

st.title("How it works")
st.markdown("The project step by step, in plain words, with the reason behind each choice.")


def choices(items: dict[str, str]) -> None:
    """Show each technical choice as a small tile: what was done, then why."""
    with st.grid(3, border=True):
        for name, why in items.items():
            st.markdown(f"**{name}**\n\n{why}")


idea, data, autoencoders, gan, evaluation = st.tabs(
    ["1. The idea", "2. Data", "3. Autoencoder and VAE", "4. GAN", "5. Evaluation"]
)

with idea:
    st.info(
        "Most networks put a label on an image. These ones learn what images look like, so they "
        "can create new ones and notice strange ones.",
        title="In short",
    )
    st.mermaid_chart(
        """
flowchart LR
    A[Download and check] --> B[Scale the pixels]
    B --> C[Healthy X-rays only]
    B --> D[Blood cells, 8 types]
    C --> E[Autoencoder and VAE]
    D --> F[Autoencoder, VAE and GAN]
    E --> G[Spot sick lungs]
    F --> H[Draw new cells]
""",
        alt="Images are checked and scaled, then train models that spot sick lungs or draw cells",
    )
    st.subheader("Three models, three strengths")
    with st.grid(3):
        with st.card("Autoencoder"):
            st.markdown("**Good at:** accurate copies\n\n**Weak at:** inventing new images")
        with st.card("VAE"):
            st.markdown("**Good at:** smooth paths between images\n\n**Weak at:** sharp detail")
        with st.card("GAN"):
            st.markdown("**Good at:** sharp new images\n\n**Weak at:** stable training")

with data:
    st.info(
        "Public images, checked, scaled, and split into three groups: one to learn, one to tune, "
        "one for the final exam.",
        title="In short",
    )
    with st.grid(3):
        st.metric("Blood cells to learn from", "11,959", border=True)
        st.metric("Healthy X-rays to learn from", "1,214", border=True)
        st.metric("Image size", "28 x 28 pixels", border=True)
    st.subheader("Why it was done this way")
    choices(
        {
            "MedMNIST images": "Public, small and already split, so anyone can repeat the work.",
            "Checksum on download": "A damaged file cannot silently change the results.",
            "Pixels between 0 and 1": "Networks learn better with small numbers. The GAN uses -1 to 1.",
            "Official splits": "The test images are never used for training.",
            "Healthy X-rays only": "The network must learn what normal looks like.",
            "Tiny images": "All five models train on a laptop. The cost is lost medical detail.",
        }
    )

with autoencoders:
    st.info("An artist who sums up an image, then redraws it from memory.", title="Autoencoder")
    st.mermaid_chart(
        """
flowchart LR
    A[Image, 28x28] --> B[14x14] --> C[7x7] --> D[Summary: 32 or 64 numbers]
    D --> E[7x7] --> F[14x14] --> G[Redrawn, 28x28]
""",
        alt="The image shrinks to a short summary, then grows back to full size",
    )
    choices(
        {
            "Convolutions": "Small magnifying glasses that look for edges and spots, with few weights.",
            "Stride of 2": "The network learns by itself how to shrink the image.",
            "Small summary": "With too much room, the network could simply copy the image.",
            "Batch normalization": "Keeps values in a steady range, which makes training more stable.",
            "Kernel size 4": "Divides evenly by the stride, which limits checkerboard patterns.",
            "Shrinking learning rate": "Big steps first, fine adjustments at the end (Adam, cosine decay).",
        }
    )
    st.space("small")
    st.info(
        "The same artist, but with a tidy library: similar images are stored close together, so a "
        "random spot still gives a sensible image.",
        title="Variational autoencoder (VAE)",
    )
    st.latex(
        r"\text{loss} = \underbrace{\frac{\lVert x-\hat{x}\rVert^2}{2\sigma^2}}_{\text{redraw well}}"
        r" + \beta\,\underbrace{\tfrac12\sum_j\left(\mu_j^2+s_j^2-\log s_j^2-1\right)}"
        r"_{\text{keep the library tidy (KL)}}\qquad z=\mu+s\,\varepsilon"
    )
    choices(
        {
            "Reparameterization": "Networks cannot learn through a random draw. Keeping the "
            "randomness (ε) apart solves it.",
            "KL warm-up": "First learn to redraw, then to tidy. Otherwise the summary may be ignored.",
            "Same design as the autoencoder": "Differences then come mainly from the loss.",
        }
    )

with gan:
    st.info(
        "A forger draws fake cells and a detective tries to catch them. Each makes the other "
        "better.",
        title="In short",
    )
    st.mermaid_chart(
        """
flowchart LR
    N[Random noise] --> G[Forger: generator]
    L[Cell type] --> G
    G --> F[Fake cell]
    F --> D[Detective: discriminator]
    R[Real cell] --> D
    L --> D
    D --> V{Real or fake?}
""",
        alt="The forger and the detective both receive the cell type",
    )
    st.subheader("Keeping the game balanced")
    choices(
        {
            "Type given to both": "If the detective did not know it, the forger could ignore it.",
            "Target of 0.9, not 1": "Keeps the detective from becoming too sure of itself.",
            "Less momentum": "Adam with beta1 = 0.5, as in the DCGAN paper, to limit oscillations.",
            "Random flips": "A cell has no top or bottom, so this adds variety for free.",
            "Averaged forger": "Its average over time is steadier than its latest version.",
            "Mode-seeking loss": "Without it, four of eight types were nearly always the same picture.",
        }
    )
    st.subheader("The rule that fixed the repetition")
    st.markdown("Two different noises must give two different images. If not, the penalty grows:")
    st.latex(
        r"\text{forger loss} = \text{fool the detective} + \lambda\,"
        r"\frac{\text{distance between the noises}}{\text{distance between the images}}"
    )

with evaluation:
    st.info(
        "One number is never enough, and a network must always be compared with something simple.",
        title="In short",
    )
    st.subheader("X-rays: is this lung strange?")
    st.latex(r"\text{anomaly score} = \frac{\text{redrawing error}}{\text{variance of the image}}")
    choices(
        {
            "Divide by the variance": "Sick lungs look foggy, and fog is easy to redraw. This corrects it.",
            "AUROC": "Chance that a sick X-ray scores above a healthy one. It needs no threshold.",
            "Simple baselines": "Contrast and PCA show whether the network is worth its cost.",
        }
    )
    st.subheader("Cells: are the drawings good?")
    choices(
        {
            "Fréchet distance": "How far the fake images are, as a group, from the real ones.",
            "Precision and recall": "Two questions: are they realistic, and are they varied?",
            "Sharpness": "Catches blur, which the other scores barely see.",
            "Variety per type": "Reveals a type that is always drawn the same way.",
            "Label agreement": "Do the most similar real cells have the requested type?",
            "PCA, not standard FID": "The usual FID network learned from large photos, not tiny cells.",
        }
    )
