"""Interactive stress-test dashboard.  Run from the repository root:

    uv run streamlit run app/streamlit_app.py

All scenarios are illustrative and self-built; they are not Federal Reserve scenarios.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from stress_testing_model.losses import Assumptions
from stress_testing_model.pipeline import Engine
from stress_testing_model.plots import fan_chart
from stress_testing_model.scenarios import Shock, future_index

PANEL = Path("data/processed/panel.csv")

st.set_page_config(page_title="Credit-card stress test", layout="wide")
st.title("Credit-card portfolio stress test")
st.caption(
    "Illustrative macro scenarios (not the Federal Reserve's) feed a delinquency model "
    "built on public FRED data. Portfolio size and LGD are assumptions, not observations."
)

if not PANEL.exists():
    st.error(
        "Data not found. Add a free FRED key to `.env`, then run "
        "`uv run python scripts/download_data.py` and "
        "`uv run python scripts/stationarity_report.py` from the repository root."
    )
    st.stop()


@st.cache_resource(show_spinner="Fitting model...")
def get_engine(lgd_base: float, ead_bn: float) -> Engine:
    panel = pd.read_csv(PANEL, index_col=0, parse_dates=True)
    return Engine(panel, assumptions=Assumptions(ead=ead_bn * 1e9, lgd_base=lgd_base))


with st.sidebar:
    st.header("Assumptions")
    lgd_base = st.slider("Base LGD", 0.50, 1.00, 0.80, 0.01)
    ead_bn = st.slider("Exposure at default ($bn, held flat)", 1.0, 100.0, 10.0, 1.0)
    eng = get_engine(lgd_base, ead_bn)
    sev = eng.scenarios["severely_adverse"]
    st.header("Scenario")
    preset = st.selectbox("Start from", ["Severely adverse", "Adverse", "Baseline"])
    scale = {"Severely adverse": 1.0, "Adverse": 0.5, "Baseline": 0.0}[preset]
    unrate = st.slider(
        "Unemployment peak rise (pp)", 0.0, 8.0, round(sev.unrate_rise * scale, 1), 0.1, key=f"u{preset}"
    )
    gdp = st.slider(
        "GDP below baseline at trough (%)", 0.0, 8.0, round(sev.gdp_decline * scale, 1), 0.1, key=f"g{preset}"
    )
    hpi = st.slider(
        "House prices below baseline at trough (%)", 0.0, 50.0, round(sev.hpi_decline * scale, 1), 0.5, key=f"h{preset}"
    )
    cut = st.slider(
        "Policy-rate cut (pp)", 0.0, 4.0, round(min(sev.fedfunds_cut, 3.5) * scale, 1), 0.1, key=f"f{preset}"
    )
    addon = st.slider(
        "LGD add-on (recoveries fall)",
        0.0,
        0.20,
        round(eng.assumptions.lgd_addon_severe * scale, 2),
        0.01,
        key=f"a{preset}",
    )

shock = Shock(unrate, gdp, hpi, cut, sev.peak_q, sev.hpi_q)
mine = eng.run(shock, addon, n_sims=1000, seed=1)
base = eng.run(eng.scenarios["baseline"], 0.0, n_sims=1000, seed=1)
s, b = mine["summary"], base["summary"]
ead = eng.assumptions.ead

c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "Peak delinquency (median)",
    f"{s['peak_delinq_median']:.2f}%",
    f"{s['peak_delinq_median'] - b['peak_delinq_median']:+.2f} pp vs baseline",
)
c2.metric("Peak annualised charge-off", f"{s['peak_nco_median']:.2f}%")
c3.metric(
    "9-quarter loss",
    f"${s['cum_loss_median'] / 1e9:.2f}bn",
    f"{s['cum_loss_pct_ead_median']:.1f}% of EAD",
    delta_color="off",
)
c4.metric(
    "Extra loss vs baseline",
    f"${(s['cum_loss_median'] - b['cum_loss_median']) / 1e9:.2f}bn",
    f"{100 * (s['cum_loss_median'] - b['cum_loss_median']) / ead:+.1f}% of EAD",
    delta_color="off",
)
st.caption(
    f"5-95% range of 9-quarter loss: ${s['cum_loss_p05'] / 1e9:.2f}bn to "
    f"${s['cum_loss_p95'] / 1e9:.2f}bn (coefficient and shock uncertainty only; "
    "not model-specification uncertainty)."
)

drivers = eng.drivers(shock)
hist = eng.frame[list(drivers.columns)]
outside = [c for c in drivers.columns if drivers[c].min() < hist[c].min() or drivers[c].max() > hist[c].max()]
if outside:
    st.warning(
        "This scenario moves " + ", ".join(outside) + " beyond the range seen in the "
        "estimation sample, so the model is extrapolating. Treat the result with extra caution."
    )

idx = future_index(eng.panel)
st.pyplot(fan_chart(eng.panel, idx, {"baseline": base, "custom": mine}))

table = pd.DataFrame(
    {
        "Delinquency (median %)": np.median(mine["levels"], axis=0),
        "Annualised charge-off (%)": np.median(mine["nco"], axis=0),
        "Annualised PD (%)": 100 * np.median(mine["pd"], axis=0),
        "Quarterly loss ($m)": np.median(mine["loss_q"], axis=0) / 1e6,
    },
    index=[q.strftime("%Y Q") + str((q.month - 1) // 3 + 1) for q in idx],
)
st.dataframe(table.round(2), use_container_width=True)

with st.expander("Model and limitations"):
    st.write(f"Specification (chosen by BIC on data to 2015Q4): `{eng.spec.label()}`")
    st.dataframe(pd.DataFrame({"coef": eng.res.params, "p-value": eng.res.pvalues}).round(3))
    st.markdown(
        "- Macro coefficients are estimated on about 130 quarterly observations; the 2020-21 "
        "quarters are excluded from estimation.\n"
        "- Out-of-sample, a model fitted before 2007 captured only a minority of the 2007-10 "
        "rise in delinquency; see the README for the replication results.\n"
        "- Loss = charge-off rate x exposure, where the charge-off rate is a fixed multiple of "
        "last quarter's delinquency rate. Exposure is held flat."
    )
