import numpy as np
import streamlit as st
from demo_lib import cell_types, draw_cells, metrics, next_seed, real_cells, sheet

st.title("Generate blood cells")
st.markdown(
    "A **forger** draws fake cells and a **detective** tries to spot them. By playing against "
    "each other, both improve. Choose a type and see what the forger learned to draw."
)

types = cell_types()
with st.container(horizontal=True, vertical_alignment="bottom"):
    cell = st.pills("Cell type", types, default=types[0], required=True, key="cell")
    st.button(
        "Draw new cells",
        icon=":material/refresh:",
        type="primary",
        key="redraw",
        on_click=next_seed,
        args=("cell_seed",),
    )
seed = st.session_state.get("cell_seed", 0)

fake_side, real_side = st.columns(2)
with fake_side:
    st.subheader("Drawn by the GAN")
    st.image(
        sheet(draw_cells(cell, 24, seed), 6), width="stretch", alt=f"24 synthetic {cell} images"
    )
with real_side:
    st.subheader("Real test cells")
    st.image(sheet(real_cells(cell, 24, seed), 6), width="stretch", alt=f"24 real {cell} images")

agreement = metrics()["blood"]["label_agreement_knn"]
st.markdown(
    f"**Is it the right type?** The most similar real training cells are labelled *{cell}* for "
    f"**{agreement['gan']['per_class'][cell]:.0%}** of the GAN's cells, and for "
    f"**{agreement['real_test_images']['per_class'][cell]:.0%}** of real ones."
)


@st.fragment
def quiz():
    """One real and one generated cell of the same type; the visitor picks the real one."""
    state = st.session_state
    state.setdefault("quiz_seed", int(np.random.default_rng().integers(1_000_000)))
    state.setdefault("quiz_tally", [0, 0])
    state.setdefault("quiz_pick", None)

    rng = np.random.default_rng(state.quiz_seed)
    kind, real_position = types[rng.integers(len(types))], int(rng.integers(2))
    pair = [draw_cells(kind, 1, state.quiz_seed), real_cells(kind, 1, state.quiz_seed)]
    if real_position == 0:
        pair.reverse()

    def choose(position: int):
        state.quiz_pick = position
        right, total = state.quiz_tally
        state.quiz_tally = [right + (position == real_position), total + 1]

    def advance():
        state.quiz_pick = None
        state.quiz_seed += 1

    st.header("Real or fake?")
    st.markdown(
        f"Now you are the detective. Both show the type *{kind}*, but **only one is real**."
    )
    left, right, side = st.columns([1, 1, 1.6], border=True)
    for position, column in enumerate((left, right)):
        name = "AB"[position]
        column.image(sheet(pair[position], 1, 10), width="stretch", alt=f"Cell {name}")
        column.button(
            f"{name} is real",
            key=f"pick_{name}",
            on_click=choose,
            args=(position,),
            disabled=state.quiz_pick is not None,
            width="stretch",
        )
    with side:
        if state.quiz_pick is None:
            st.markdown(
                "**Which cell is real?**\n\n"
                "Hint: look at the background. It is cleaner in real images."
            )
        else:
            answer = "AB"[real_position]
            if state.quiz_pick == real_position:
                st.success(f"{answer} is the real cell.", title="Correct")
            else:
                st.error(f"{answer} is the real cell.", title="The GAN fooled you")
            st.button("Next pair", key="quiz_next", type="primary", on_click=advance)
        won, total = state.quiz_tally
        if total:
            st.metric("Your score", f"{won} of {total}")


quiz()
