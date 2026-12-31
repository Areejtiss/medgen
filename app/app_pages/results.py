import pandas as pd
import streamlit as st
from demo_lib import cell_types, curves, history, metrics, sheet, snapshots

from medgen.figures import METHOD_NAMES

# Scores of the first GAN, before the mode-seeking loss (from the README).
BEFORE = {"frechet": 5.76, "recall": 0.16, "precision": 0.85, "agreement": 0.68}

scores = metrics()
blood = scores["blood"]

st.title("Results on the test sets")

st.markdown("Every score below comes from images the models had never seen.")

pneumonia, cells, collapse, training = st.tabs(
    ["Finding pneumonia", "Drawing blood cells", "Fixing mode collapse", "Training"]
)

with pneumonia:
    st.info("Contrast alone does as well as the neural networks.", title="In short")
    rows = pd.DataFrame(
        [
            {
                "method": METHOD_NAMES[name].removesuffix(" (baseline)"),
                "Baseline" if "baseline" in METHOD_NAMES[name] else "Neural network": m["auroc"],
                "95% from": m["auroc_95ci"][0],
                "95% to": m["auroc_95ci"][1],
                "AUROC": m["auroc"],
            }
            for name, m in scores["xray"]["methods"].items()
        ]
    ).sort_values("AUROC")
    bars = [
        {
            "type": "bar",
            "name": kind,
            "stack": "method",  # each method has one value, so this only shares the row
            "encode": {"x": kind, "y": "method", "tooltip": ["AUROC", "95% from", "95% to"]},
            "label": {"show": True, "position": "insideRight", "formatter": f"{{@{kind}}}"},
        }
        for kind in ("Neural network", "Baseline")
    ]
    bars[0]["markLine"] = {
        "symbol": "none",
        "data": [{"xAxis": 0.5, "label": {"formatter": "chance"}}],
    }
    st.echarts_chart(
        {
            "legend": {"top": 0, "right": 0},
            "tooltip": {},
            "grid": {"top": 50},
            "dataset": {"source": rows},
            "xAxis": {"min": 0, "max": 1, "name": "AUROC", "nameLocation": "middle", "nameGap": 30},
            "yAxis": {"type": "category"},
            "series": bars,
        },
        height=360,
        key="auroc_chart",
        alt="Contrast alone scores 0.83, as good as both deep models; textbook scores are near chance",
    )
    st.markdown(
        "- **Textbook scores are close to chance.** Pneumonia makes lungs hazy, and hazy images are "
        "easy to rebuild.\n"
        "- **Dividing by the image's variance lifts both networks to 0.82.**\n"
        "- **Contrast alone does as well.** Hover over a bar for its 95% interval: they overlap.\n"
        "- The corrected score was chosen after the first ones failed on the test set, so 0.82 is not "
        "a fully blind result."
    )

with cells:
    st.info(
        "The GAN draws by far the sharpest cells, but no model wins on every score.",
        title="In short",
    )
    labels = {
        "real_train_images": "Real training cells (reference)",
        "gan": "Conditional GAN",
        "vae_prior": "VAE",
        "ae_fitted_gaussian": "Autoencoder + fitted Gaussian",
    }
    st.table(
        pd.DataFrame(
            [
                {
                    "Images": labels[name],
                    "Fréchet distance (lower is better)": f"{s['frechet']:.2f}",
                    "Precision: realistic?": f"{s['precision']:.2f}",
                    "Recall: varied?": f"{s['recall']:.2f}",
                    "Sharpness (real = 1)": f"{s['sharpness_vs_real'] + 1e-9:.2f}",
                }
                for name, s in blood["samples"].items()
            ]
        ),
        hide_index=True,
        alt="The GAN is the only sharp model; the autoencoder has the lowest Fréchet distance",
    )
    st.markdown(
        "No model wins everywhere. The autoencoder's low Fréchet distance is partly an artefact: the "
        "metric barely sees blur, which is why sharpness has its own column."
    )

with collapse:
    st.info("One extra rule tripled the variety, at the cost of some realism.", title="In short")
    st.markdown(
        "The first GAN drew almost the same picture for four of the eight types. A **mode-seeking "
        "loss** now rewards different images for different noise. Arrows show the change it made."
    )
    gan = blood["samples"]["gan"]
    after = {
        "frechet": ("Fréchet distance", gan["frechet"], "inverse"),
        "recall": ("Recall (variety)", gan["recall"], "normal"),
        "precision": ("Precision (realism)", gan["precision"], "normal"),
        "agreement": ("Right cell type", blood["label_agreement_knn"]["gan"]["overall"], "normal"),
    }
    with st.grid(4):
        for key, (label, value, color) in after.items():
            st.metric(
                label,
                f"{value:.2f}",
                f"{value - BEFORE[key]:+.2f}",
                delta_color=color,
                delta_description=f"from {BEFORE[key]:.2f}",
                border=True,
            )
    st.markdown("The trade is deliberate: some realism was given up for three times the variety.")

with training:
    st.info("All models learned, then levelled off.", title="In short")
    errors = {
        name: {
            "Autoencoder": history(f"{name}-ae")["val_reconstruction"],
            "VAE": history(f"{name}-vae")["val_reconstruction"],
        }
        for name in ("xray", "blood")
    }
    gan_history = history("blood-gan")
    left, right = st.columns(2)
    with left:
        curves(
            "1. X-ray redrawing error (lower is better)",
            errors["xray"],
            "Both errors fall and level off; the autoencoder ends lower than the VAE",
            log=True,
        )
    with right:
        curves(
            "2. Blood cell redrawing error (lower is better)",
            errors["blood"],
            "Both errors fall and level off; the autoencoder ends lower than the VAE",
            log=True,
        )
    st.markdown(
        "Validation images, logarithmic scale. The VAE makes slightly more errors because it must "
        "also keep its codes tidy."
    )
    losses, distance, variety = st.columns(3)
    with losses:
        curves(
            "3. GAN losses",
            {"Detective": gan_history["d_loss"], "Forger": gan_history["g_loss"]},
            "The forger's loss rises slowly after epoch 9 while the detective's falls",
        )
    with distance:
        curves(
            "4. Distance to real cells",
            {"Distance": gan_history["val_frechet"]},
            "The distance falls steeply in the first five epochs, then slowly levels off",
        )
    with variety:
        curves(
            "5. Variety, worst type",
            {"Variety": gan_history["val_min_variety"]},
            "The least varied type ends at 0.9 of the variety of real cells",
        )
    st.markdown(
        "- **3:** a rising forger loss is not a failure. Its opponent is getting stronger.\n"
        "- **4:** Fréchet distance between real and generated cells. Lower is better.\n"
        "- **5:** 1 is the variety of real cells, 0 is always the same picture."
    )

    st.subheader("Watch the forger learn")
    frames = snapshots()
    types = cell_types()
    epoch = st.slider("Epoch", 1, len(frames), len(frames), key="epoch") if len(frames) > 1 else 1
    per_type = frames.shape[1] // len(types)
    order = [t * per_type + i for i in range(per_type) for t in range(len(types))]
    st.image(
        sheet(frames[epoch - 1][order] / 255.0, len(types)),
        "One column per type: " + ", ".join(types) + ". The starting noise never changes.",
        width=760,
        alt=f"GAN samples after epoch {epoch}",
    )
