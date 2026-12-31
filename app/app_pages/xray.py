import numpy as np
import pandas as pd
import streamlit as st
from demo_lib import dataset, rebuild, sheet, xray_scores

from medgen.data import XRAY_NORMAL
from medgen.figures import error_colors

TOP, BIN = 0.5, 0.025  # histogram range and bin width; higher scores go in the last bin

st.title("Check an X-ray")
st.markdown(
    "This network is like an artist who has only ever seen **healthy lungs**. It redraws each "
    "X-ray from memory. **Many mistakes mean the lung may be sick.**"
)

data = dataset("xray")
healthy_scores, scores, labels = xray_scores()


# Test images that show each outcome at the default threshold.
EXAMPLES = {"Healthy, cleared": 4, "Pneumonia, caught": 6, "Pneumonia, missed": 12}


def surprise():
    st.session_state.index = int(np.random.default_rng().integers(1, len(labels) + 1))


def open_example():
    if st.session_state.example:
        st.session_state.index = EXAMPLES[st.session_state.example]
        st.session_state.reveal = True
        st.session_state.false_alarms = 5
        st.session_state.example = None  # the pills act as buttons


st.pills("Start with an example", list(EXAMPLES), key="example", on_change=open_example)


with st.container(horizontal=True, vertical_alignment="bottom"):
    number = st.number_input("Test X-ray", 1, len(labels), 1, key="index", width=200)
    st.button("Pick one at random", icon=":material/casino:", key="surprise", on_click=surprise)
    reveal = st.toggle("Show the diagnosis", key="reveal")

image = data.test.images[number - 1 : number]
rebuilt = rebuild(image)
score = float(scores[number - 1])
false_alarms = st.session_state.get("false_alarms", 5)
threshold = float(np.quantile(healthy_scores, 1 - false_alarms / 100))
alarm = score > threshold

st.space("small")
panels = [
    ("X-ray", image),
    ("Redrawn by the network", rebuilt),
    ("Mistakes (darker = worse)", error_colors(np.abs(image - rebuilt).mean(axis=-1))),
]
*pictures, verdict = st.columns([1, 1, 1, 1.1])
for column, (caption, panel) in zip(pictures, panels, strict=True):
    column.image(sheet(panel, 1, 10), caption, width="stretch", alt=caption)
with verdict:
    st.metric(
        "Anomaly score",
        f"{score:.1%}",
        help="Squared error as a share of the image's own variance.",
    )
    if alarm:
        st.warning(f"Above the threshold of {threshold:.1%}.", title="Alarm")
    else:
        st.info(f"Below the threshold of {threshold:.1%}.", title="No alarm")
    if reveal:
        sick = labels[number - 1] != XRAY_NORMAL
        st.markdown(f"Real diagnosis: **{data.classes[labels[number - 1]]}**")
        if sick == alarm:
            st.badge("The network is right", icon=":material/check_circle:", color="green")
        else:
            st.badge("The network is wrong", icon=":material/cancel:", color="red")

st.header("Set the alarm yourself")
st.markdown(
    "Like a smoke detector: too sensitive and it rings for toast, not enough and it misses a fire."
)
st.slider(
    "False alarms accepted on healthy validation X-rays",
    1,
    50,
    5,
    format="%d%%",
    key="false_alarms",
    help="The threshold is the score that the remaining healthy validation images stay under.",
)
sick = labels != XRAY_NORMAL
caught, cleared = scores[sick] > threshold, scores[~sick] <= threshold
with st.grid(3):
    st.metric(
        "Pneumonia caught",
        f"{caught.mean():.0%}",
        border=True,
        help=f"{caught.sum()} of {len(caught)} sick test X-rays",
    )
    st.metric(
        "Healthy X-rays cleared",
        f"{cleared.mean():.0%}",
        border=True,
        help=f"{cleared.sum()} of {len(cleared)} healthy test X-rays",
    )
    st.metric("Threshold", f"{threshold:.1%}", border=True)

edges = np.arange(0, TOP + BIN / 2, BIN)


def share(values: np.ndarray) -> np.ndarray:
    counts = np.histogram(np.clip(values, 0, TOP - 1e-9), edges)[0] / len(values)
    return np.append(counts, 0.0)  # closes the last step at the right edge


def marker(value: float, name: str, height: int) -> dict:
    return {"xAxis": min(value, TOP), "label": {"formatter": name, "distance": height}}


frame = pd.DataFrame(
    {"score": edges, "Healthy": share(scores[~sick]), "Pneumonia": share(scores[sick])}
)


def steps(group: str) -> dict:
    return {
        "type": "line",
        "name": group,
        "step": "end",
        "showSymbol": False,
        "areaStyle": {"opacity": 0.25},
        "encode": {"x": "score", "y": group, "tooltip": [group]},
    }


st.echarts_chart(
    {
        "legend": {"top": 0, "right": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
        "grid": {"top": 70},
        "dataset": {"source": frame},
        "xAxis": {
            "type": "value",
            "max": TOP,
            "name": "Anomaly score (higher ones are counted in the last step)",
            "nameLocation": "middle",
            "nameGap": 32,
            "axisLabel": {"formatter": "percent"},
        },
        "yAxis": {"axisLabel": {"formatter": "percent"}},
        "series": [
            {
                **steps("Healthy"),
                "markLine": {
                    "symbol": "none",
                    "data": [
                        marker(threshold, "threshold", 5),
                        marker(score, f"X-ray {number}", 22),
                    ],
                },
            },
            steps("Pneumonia"),
        ],
    },
    height=360,
    key="score_chart",
    alt="Pneumonia X-rays tend to score higher than healthy ones, but the groups overlap widely",
)
st.caption("Share of each group of test X-rays, per 2.5-point step of the score.")
st.markdown(
    "The two groups overlap, so **no threshold is perfect**. Accepting 5% false alarms on "
    "validation images gives about 20% on test images: the threshold does not transfer well."
)
