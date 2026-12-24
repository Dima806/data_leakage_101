"""Data Leakage 101 — interactive arena.

Toggle leaks, move the signal dial, and watch the reported score pull away from the planted
honest ceiling. Every number here is computed live from ``src`` — the same code the notebooks
and tests use.

Run with:  make run   (or:  uv run streamlit run app/streamlit_app.py)
"""

from __future__ import annotations

import streamlit as st

from src.config import ArenaConfig, load_config
from src.evaluation import comparison
from src.evaluation.detect import DetectionResult
from src.evaluation.gap import LeakMeasurement
from src.visualisation import (
    detector_audit,
    gap_bars,
    grouped_leaky_honest,
    leaky_vs_honest,
    signal_dial,
)

st.set_page_config(page_title="Data Leakage 101", page_icon="🕳️", layout="wide")


def _config(
    seed: int, ceiling: float, n_categories: int, duplicate_rate: float, future_noise: float
) -> ArenaConfig:
    base = load_config()
    data = base.data.model_copy(
        update={
            "honest_ceiling": ceiling,
            "n_categories": n_categories,
            "duplicate_rate": duplicate_rate,
            "future_noise": future_noise,
        }
    )
    return base.model_copy(update={"seed": seed, "data": data})


@st.cache_data(show_spinner="Measuring leaks…")
def _measure(
    seed: int, ceiling: float, n_categories: int, duplicate_rate: float, future_noise: float
) -> dict:
    cfg = _config(seed, ceiling, n_categories, duplicate_rate, future_noise)
    leaks = comparison.run_all_leaks(cfg)
    show = comparison.showpiece(cfg)
    audit = comparison.audit(cfg)
    return {
        "leaks": [m.to_dict() for m in leaks],
        "show": show.to_dict(),
        "audit": [(d.leak, d.fired, d.reason, d.evidence) for d in audit],
        "ceiling": ceiling,
    }


@st.cache_data(show_spinner="Sweeping the signal dial…")
def _signal_sweep(seed: int, n_categories: int, duplicate_rate: float, future_noise: float):
    import pandas as pd

    rows = []
    for ceiling in (0.60, 0.66, 0.72, 0.78, 0.84):
        cfg = _config(seed, ceiling, n_categories, duplicate_rate, future_noise)
        show = comparison.showpiece(cfg)
        rows.append({"ceiling": ceiling, "leaky": show.leaky, "honest": show.honest})
    return pd.DataFrame(rows)


# --- sidebar ---------------------------------------------------------------
st.sidebar.title("🕳️ Data Leakage 101")
st.sidebar.caption("Your 99% accuracy is a bug, not a breakthrough.")
seed = st.sidebar.number_input("random seed", 0, 9999, 42, step=1)
ceiling = st.sidebar.slider(
    "planted honest ceiling",
    0.55,
    0.88,
    0.72,
    0.02,
    help="The true, achievable accuracy. Anything above it is leakage.",
)
st.sidebar.markdown("**Leak strength**")
n_categories = st.sidebar.select_slider(
    "categorical cardinality (target encoding)", [250, 600, 1200, 2500, 3500], value=2500
)
duplicate_rate = st.sidebar.slider("duplicate rate", 0.0, 0.6, 0.4, 0.05)
future_noise = st.sidebar.slider(
    "future-feature noise (temporal)",
    0.05,
    1.0,
    0.2,
    0.05,
    help="Lower = closer to a perfect future leak.",
)

# --- main ------------------------------------------------------------------
st.title("The 99% illusion")
st.markdown(
    "Plant a modest, **known** honest ceiling. Write the pipeline the obvious way and it "
    "reports a brilliant score. Split first and fit every step in-fold, and the score falls "
    "back to the truth. **The gap is the size of the lie.**"
)

result = _measure(seed, ceiling, n_categories, duplicate_rate, future_noise)
show = result["show"]

c1, c2, c3 = st.columns(3)
c1.metric("Leaky (reported)", f"{show['leaky']:.1%}")
c2.metric("Honest (leak-free)", f"{show['honest']:.1%}")
c3.metric("The gap (the lie)", f"+{show['gap_points']:.1f} pts")

left, right = st.columns(2)
with left:
    st.subheader("The headline")
    st.pyplot(
        leaky_vs_honest(
            LeakMeasurement(
                **{k: show[k] for k in ("name", "leaky", "honest", "ceiling", "model", "note")}
            ),
            title="All leaks stacked",
        )
    )
with right:
    st.subheader("Real signal vs leaked signal")
    st.pyplot(signal_dial(_signal_sweep(seed, n_categories, duplicate_rate, future_noise)))

st.subheader("Every leak, measured")
measurements = [
    LeakMeasurement(**{k: m[k] for k in ("name", "leaky", "honest", "ceiling", "model", "note")})
    for m in result["leaks"]
]
g1, g2 = st.columns(2)
with g1:
    st.pyplot(gap_bars(measurements))
with g2:
    st.pyplot(grouped_leaky_honest(measurements, result["ceiling"]))

st.subheader("The audit — which detectors fire")
audit_results = [
    DetectionResult(leak=leak, fired=fired, reason=reason, evidence=ev)
    for leak, fired, reason, ev in result["audit"]
]
st.pyplot(detector_audit(audit_results))
st.caption(
    "The planted ceiling is real and achievable — the lesson is to measure and close "
    "the gap, not to distrust every good model."
)
