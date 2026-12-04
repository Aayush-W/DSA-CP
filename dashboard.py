"""Interactive Streamlit dashboard for the mortgage analytics pipeline outputs.

Missing pipeline outputs are generated automatically before the dashboard loads.
Start the app with:
    streamlit run dashboard.py
"""
from collections import deque
from pathlib import Path
import os
import subprocess
import sys

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


OUTPUT_DIR = Path(
    os.environ.get("MORTGAGE_DASHBOARD_DIR", str(Path.home() / "VA_Dashboard"))
).expanduser()
REQUIRED_TABLES = [
    "va_kpi",
    "va_winners",
    "va_test_final",
    "va_segments",
    "va_model_results",
    "va_segmentation_compare",
    "va_regression_compare",
    "va_gains",
    "va_threshold",
    "va_calibration",
    "va_roc",
    "va_loans",
]

st.set_page_config(page_title="Mortgage Default Analytics", page_icon="🏠", layout="wide")


@st.cache_data
def load_tables(directory, file_signature):
    # File modification times keep reruns from reusing tables from an older pipeline run.
    return {name: pd.read_csv(directory / f"{name}.csv") for name in REQUIRED_TABLES}


def run_pipeline():
    script = Path(__file__).resolve().with_name("start.py")
    source = script.with_name("md_prepared_full.csv")
    if not source.is_file():
        st.error(f"Required source dataset not found: {source.name}")
        st.stop()

    with st.status("Preparing dashboard data with the analytics pipeline...", expanded=True) as status:
        recent_logs = deque(maxlen=12)
        log_display = st.empty()
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        process = subprocess.Popen(
            [sys.executable, "-u", str(script)],
            cwd=script.parent,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        for line in process.stdout:
            recent_logs.append(line.rstrip())
            if len(recent_logs) == 1 or len(recent_logs) % 4 == 0:
                log_display.code("\n".join(recent_logs), language="text")
        return_code = process.wait()

        if return_code != 0:
            status.update(label="Analytics pipeline failed", state="error")
            log_display.code("\n".join(recent_logs), language="text")
            st.error("The analytics pipeline failed. Review the log above.")
            st.stop()

        status.update(label="Dashboard data is ready", state="complete")
        log_display.code("\n".join(recent_logs), language="text")


def outputs_are_stale(directory):
    pipeline_inputs = [
        Path(__file__).resolve(),
        Path(__file__).resolve().with_name("start.py"),
        Path(__file__).resolve().with_name("md_prepared_full.csv"),
    ]
    if not all(path.is_file() for path in pipeline_inputs):
        return False
    newest_input = max(path.stat().st_mtime_ns for path in pipeline_inputs)
    oldest_output = min(
        (directory / f"{name}.csv").stat().st_mtime_ns for name in REQUIRED_TABLES
    )
    return oldest_output < newest_input


def build_fairness_table(loans):
    test = loans[(loans["DataSplit"] == "Test") & (loans["Scored"] == "Yes")]
    rows = []
    for column, minimum in [
        ("FTHB_FLG", 100),
        ("OCC_STAT", 100),
        ("ORIG_CHN", 100),
        ("PROP_TYP", 100),
        ("STATE", 200),
    ]:
        for group, frame in test.groupby(column, dropna=False):
            if len(frame) < minimum:
                continue
            actual_default = frame["Actual_Outcome"] == "Defaulted"
            actual_nondefault = ~actual_default
            rows.append(
                {
                    "Group": f"{column}: {group}",
                    "Loans": len(frame),
                    "Actual default rate": actual_default.mean(),
                    "Flag rate": frame["Model_Outcome"].isin(
                        ["True positive", "False positive"]
                    ).mean(),
                    "Recall": (frame["Model_Outcome"] == "True positive").sum()
                    / max(1, actual_default.sum()),
                    "False-positive rate": (frame["Model_Outcome"] == "False positive").sum()
                    / max(1, actual_nondefault.sum()),
                }
            )
    return pd.DataFrame(rows).sort_values("False-positive rate", ascending=False)


missing_files = [
    OUTPUT_DIR / f"{name}.csv"
    for name in REQUIRED_TABLES
    if not (OUTPUT_DIR / f"{name}.csv").is_file()
]
stale_outputs = not missing_files and outputs_are_stale(OUTPUT_DIR)
if missing_files or stale_outputs:
    if os.environ.get("MORTGAGE_AUTO_RUN_PIPELINE", "1").lower() in {"0", "false", "no"}:
        if missing_files:
            st.error(
                "Dashboard data is missing. Run `python .\\start.py` first. Missing files: "
                + ", ".join(path.name for path in missing_files)
            )
        else:
            st.error("Dashboard data is outdated. Run `python .\\start.py` to refresh it.")
        st.stop()
    run_pipeline()
    missing_files = [
        OUTPUT_DIR / f"{name}.csv"
        for name in REQUIRED_TABLES
        if not (OUTPUT_DIR / f"{name}.csv").is_file()
    ]
    if missing_files:
        st.error(
            "The pipeline completed without producing all dashboard tables: "
            + ", ".join(path.name for path in missing_files)
        )
        st.stop()

file_signature = tuple(
    (name, (OUTPUT_DIR / f"{name}.csv").stat().st_mtime_ns) for name in REQUIRED_TABLES
)
tables = load_tables(OUTPUT_DIR, file_signature)
required_model_metrics = {"Accuracy_50", "Accuracy_best", "Thr_accuracy"}
missing_model_metrics = required_model_metrics - set(tables["va_model_results"].columns)
if missing_model_metrics:
    st.error(
        "The generated model-results file is outdated. Rerun `python .\\start.py` "
        "to regenerate it with accuracy metrics."
    )
    st.stop()

kpi = tables["va_kpi"].iloc[0]
winners = tables["va_winners"]
test_results = tables["va_test_final"]
segments = tables["va_segments"]
loans = tables["va_loans"]

st.title("Mortgage Default Analytics Dashboard")
st.caption(
    "Random Forest is the final model. Other classifiers are retained for "
    "validation comparison and test-set reference."
)

st.sidebar.header("Explore the results")
split_options = ["All"] + sorted(loans["DataSplit"].dropna().unique().tolist())
selected_split = st.sidebar.selectbox("Data partition", split_options)
risk_options = ["All"] + sorted(loans["Risk_Band"].dropna().unique().tolist())
selected_risk = st.sidebar.selectbox("Risk band", risk_options)
outcome_options = ["All"] + sorted(loans["Actual_Outcome"].dropna().unique().tolist())
selected_outcome = st.sidebar.selectbox("Actual outcome", outcome_options)
loan_search = st.sidebar.text_input("Search loan ID")

tabs = st.tabs(
    ["Overview", "Model performance", "Portfolio & segments", "Loan explorer", "Fairness & EDA"]
)

with tabs[0]:
    st.subheader("Portfolio at a glance")
    primary_metrics = st.columns(3)
    primary_metrics[0].metric("Loans", f"{int(kpi['Loans']):,}")
    primary_metrics[1].metric("Default rate", f"{kpi['Default_Rate']:.1%}")
    primary_metrics[2].metric("Average loan", f"${kpi['Avg_Loan_Amount']:,.0f}")
    secondary_metrics = st.columns(2)
    secondary_metrics[0].metric("Average interest rate", f"{kpi['Avg_Rate']:.2f}%")
    secondary_metrics[1].metric("Average credit score", f"{kpi['Avg_Credit_Score']:.0f}")

    final_model = winners.loc[winners["Step"] == "Final model (A)", "Winner"]
    challenger = winners.loc[winners["Step"] == "Challenger model (B)", "Winner"]
    top_segment = segments.sort_values("Default_Rate", ascending=False).iloc[0]
    gain = tables["va_gains"]
    second_decile = gain.loc[gain["Decile"] == 2].iloc[0]
    left, right = st.columns(2)
    with left:
        st.markdown("#### Pipeline selections")
        st.dataframe(winners, hide_index=True, width="stretch")
    with right:
        st.markdown("#### Key takeaways")
        st.write(
            f"- **Final model:** {final_model.iloc[0] if not final_model.empty else 'Not available'}; "
            f"**accuracy-ranked challenger:** {challenger.iloc[0] if not challenger.empty else 'Not available'}."
        )
        st.write(
            f"- **Highest-risk segment:** {top_segment['Segment_Name']} has a "
            f"{top_segment['Default_Rate']:.1%} default rate."
        )
        st.write(
            f"- Reviewing the riskiest 20% of scored test loans captures "
            f"{second_decile['Pct_Defaults_Caught']:.1%} of test-set defaults."
        )
        st.caption(
            "The risk segment is descriptive, not a causal explanation. "
            "Test-set metrics are estimates for this dataset, not guarantees of future performance."
        )

with tabs[1]:
    st.subheader("Held-out test-set model results")
    st.caption(
        "Random Forest is the final model. The comparison model is ranked by validation accuracy; "
        "thresholds were chosen on validation data and results shown here use the test partition."
    )
    test_display = test_results.copy()
    percentage_columns = ["Accuracy", "Precision", "Recall", "Specificity", "F1"]
    test_display[percentage_columns] = test_display[percentage_columns] / 100
    st.dataframe(
        test_display.style.format(
            {
                "Thr": "{:.2f}",
                "AUC": "{:.3f}",
                "Accuracy": "{:.1%}",
                "Precision": "{:.1%}",
                "Recall": "{:.1%}",
                "Specificity": "{:.1%}",
                "F1": "{:.1%}",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    fig, ax = plt.subplots(figsize=(7, 5))
    for model, frame in tables["va_roc"].groupby("Model"):
        ax.plot(
            frame["One_Minus_Specificity"],
            frame["Sensitivity"],
            label=model,
            linewidth=2,
        )
    ax.plot([0, 1], [0, 1], "k--", label="Random guess")
    ax.set(xlabel="False-positive rate", ylabel="Recall / sensitivity", title="ROC curves")
    ax.legend()
    ax.grid(alpha=0.25)
    st.pyplot(fig, clear_figure=True)

    threshold = tables["va_threshold"]
    cost_choice = threshold.loc[threshold["Total_Cost"].idxmin()]
    st.markdown(
        f"**Lowest-cost threshold on scored test loans:** {cost_choice['Threshold']:.2f} "
        f"(cost assumes a missed default costs 5× a false alarm)."
    )
    threshold_chart = threshold.set_index("Threshold")
    chart_columns = st.columns(2)
    chart_columns[0].markdown("#### Precision, recall, and F1 by threshold")
    chart_columns[0].line_chart(threshold_chart[["Precision", "Recall", "F1"]] * 100)
    chart_columns[0].caption("Percent")
    chart_columns[1].markdown("#### Assumed error cost by threshold")
    chart_columns[1].line_chart(threshold_chart[["Total_Cost"]])

    st.markdown("#### Validation model comparisons")
    model_comparisons = tables["va_model_results"].copy()
    model_comparisons.loc[model_comparisons["Stage"] == "M2_MODEL", "Variant"] = (
        model_comparisons.loc[model_comparisons["Stage"] == "M2_MODEL", "Variant"]
        .map({"Logistic": "Logistic Regression", "Tree": "Decision Tree", "Forest": "Random Forest"})
    )
    model_comparisons = model_comparisons.sort_values(
        ["Stage", "Accuracy_best"], ascending=[True, False]
    )
    st.dataframe(
        model_comparisons.style.format(
            {
                "Accuracy_50": "{:.1%}",
                "Accuracy_best": "{:.1%}",
                "Thr_accuracy": "{:.2f}",
                "F1_50": "{:.1%}",
                "F1_best": "{:.1%}",
                "Thr_best": "{:.2f}",
                "AUC": "{:.3f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )

with tabs[2]:
    st.subheader("Default risk by segment")
    segment_columns = st.columns([1, 1])
    segment_columns[0].bar_chart(
        segments.set_index("Segment_Name")[["Default_Rate"]]
    )
    segment_columns[1].dataframe(
        segments.sort_values("Default_Rate", ascending=False).style.format(
            {"Share": "{:.1%}", "Default_Rate": "{:.1%}", "Avg_Amount": "${:,.0f}"}
        ),
        hide_index=True,
        width="stretch",
    )

    st.subheader("How well does risk ranking concentrate defaults?")
    gains = tables["va_gains"].query("Decile > 0").copy()
    gains["Share of loans reviewed (%)"] = gains["Pct_Loans_Reviewed"] * 100
    gains["Share of defaults caught (%)"] = gains["Pct_Defaults_Caught"] * 100
    gains["Random-review baseline (%)"] = gains["Random_Baseline"] * 100
    st.line_chart(
        gains.set_index("Share of loans reviewed (%)")[
            ["Share of defaults caught (%)", "Random-review baseline (%)"]
        ]
    )
    st.caption("Percent. Loans are ranked from highest to lowest predicted default probability.")
    st.dataframe(
        gains[
            [
                "Decile",
                "Loans",
                "Defaults",
                "Actual_Default_Rate",
                "Predicted_Default_Rate",
                "Lift",
                "Pct_Defaults_Caught",
            ]
        ].style.format(
            {
                "Actual_Default_Rate": "{:.1%}",
                "Predicted_Default_Rate": "{:.1%}",
                "Pct_Defaults_Caught": "{:.1%}",
                "Lift": "{:.2f}×",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    with st.expander("Other analytics comparisons"):
        st.markdown("**Segmentation choices**")
        st.dataframe(tables["va_segmentation_compare"], hide_index=True, width="stretch")
        st.markdown("**Interest-rate regression choices**")
        st.dataframe(tables["va_regression_compare"], hide_index=True, width="stretch")

with tabs[3]:
    st.subheader("Loan-level risk explorer")
    filtered = loans
    if selected_split != "All":
        filtered = filtered[filtered["DataSplit"] == selected_split]
    if selected_risk != "All":
        filtered = filtered[filtered["Risk_Band"] == selected_risk]
    if selected_outcome != "All":
        filtered = filtered[filtered["Actual_Outcome"] == selected_outcome]
    if loan_search.strip():
        filtered = filtered[
            filtered["LOAN_ID"].astype(str).str.contains(loan_search.strip(), case=False, na=False)
        ]

    st.caption(f"{len(filtered):,} matching loans")
    display_columns = [
        "LOAN_ID",
        "DataSplit",
        "Risk_Band",
        "Default_Probability",
        "Actual_Outcome",
        "Model_Outcome",
        "ORIG_AMT",
        "CSCORE_B",
        "OLTV",
        "DTI",
    ]
    filtered = filtered.sort_values("Default_Probability", ascending=False, na_position="last")
    st.dataframe(
        filtered[display_columns],
        hide_index=True,
        width="stretch",
        column_config={
            "Default_Probability": st.column_config.ProgressColumn(
                "Predicted default probability", min_value=0, max_value=1, format="percent"
            ),
            "ORIG_AMT": st.column_config.NumberColumn("Original amount", format="$%,.0f"),
        },
    )
    st.caption(
        "Training rows are not scored. A missing probability is shown as not scored; "
        "risk labels and model outcomes use the final Random Forest model."
    )

with tabs[4]:
    st.subheader("Fairness review")
    fairness = build_fairness_table(loans)
    st.warning(
        "Group-level differences are screening signals, not proof of unfairness. "
        "Consider group sizes, base default rates, business context, and applicable policy."
    )
    st.dataframe(
        fairness.style.format(
            {
                "Actual default rate": "{:.1%}",
                "Flag rate": "{:.1%}",
                "Recall": "{:.1%}",
                "False-positive rate": "{:.1%}",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    if not fairness.empty:
        st.bar_chart(
            fairness.head(15).set_index("Group")[["False-positive rate"]]
        )

    st.subheader("Generated exploratory charts")
    figure_files = [
        ("eda_target.png", "Default / non-default balance"),
        ("eda_missing.png", "Missing values in source data"),
        ("eda_corr.png", "Predictor and default correlations"),
        ("eda_purpose_occ.png", "Default rate by purpose and occupancy"),
        ("unit6_histograms.png", "Selected numeric distributions"),
        ("fairness_fpr.png", "False-positive rate by group"),
    ]
    for filename, caption in figure_files:
        path = OUTPUT_DIR / "figs" / filename
        if path.is_file():
            with st.expander(caption):
                st.image(str(path), caption=caption)

st.sidebar.caption(f"Reading pipeline outputs from `{OUTPUT_DIR}`")
