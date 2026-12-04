"""
MORTGAGE DEFAULT - ONE-RUN ANALYTICS PIPELINE (Python translation of the SAS program)
Units 4-8: every step compares 2-3 options on a VALIDATION set, picks the winner and
carries it forward. TEST is touched only in the A/B step (Unit 8).

pip install pandas numpy scipy scikit-learn statsmodels matplotlib seaborn streamlit
"""
import os, pickle, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.linear_model import LogisticRegression, LassoCV, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, roc_curve, mean_squared_error, mean_absolute_error, r2_score
import statsmodels.api as sm
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")

# ------------------------------- 0. CONFIG ---------------------------------
SRC_PATH = str(Path(__file__).resolve().parent / "md_prepared_full.csv")  # .csv/.parquet/.sas7bdat
DASH_DIR = Path(os.path.expanduser(os.environ.get("MORTGAGE_DASHBOARD_DIR", "~/VA_Dashboard")))
DASH_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR = DASH_DIR / "figs"; FIG_DIR.mkdir(exist_ok=True)
MODEL_DIR = DASH_DIR / "classifier_models"; MODEL_DIR.mkdir(exist_ok=True)
SEED = 20261025
DATECOL = "ORIG_DTE"        # origination-date column; "" if none
HOLDOUT = 6
SEGN = 4000
MISS_COST = 5               # ASSUMPTION: a missed default costs 5x a false alarm

NUMVARS = "ORIG_RT ORIG_AMT ORIG_TRM OLTV OCLTV NUM_BO DTI CSCORE_B CSCORE_C NUM_UNIT MI_PCT".split()
CATVARS = "ORIG_CHN FTHB_FLG PURPOSE PROP_TYP OCC_STAT STATE RELOCATION_FLG MI_TYPE_C".split()
IND = ["CSCORE_C_MISSING", "MI_PCT_MISSING"]
DATEF = ["ORIG_YEAR", "ORIG_MONTH", "ORIG_QTR"]
SEGVARS = "ORIG_AMT ORIG_RT CSCORE_B DTI OLTV".split()
REQUIRED = (["LOAN_ID", "willDefault", "SellerName", "MI_TYPE"] + NUMVARS +
            "ORIG_CHN FTHB_FLG PURPOSE PROP_TYP OCC_STAT STATE RELOCATION_FLG".split())
DELCATS = "ORIG_CHN FTHB_FLG PURPOSE PROP_TYP OCC_STAT STATE RELOCATION_FLG".split()

rng = np.random.default_rng(SEED)
RESULTS = []        # rows: Stage, Variant, AUC, Accuracy, F1, thresholds, coverage, eligibility, preference
SCORES = {}         # saved score tables by model name


def figsave(name):
    plt.tight_layout(); plt.savefig(FIG_DIR / f"{name}.png", dpi=110); plt.close()


def title(t):
    print("\n" + "=" * 100 + f"\n{t}\n" + "=" * 100)


# ------------------------------- LOAD + CHECK ------------------------------
def load_source(path):
    if path.endswith(".sas7bdat"): return pd.read_sas(path, encoding="latin-1")
    if path.endswith(".parquet"):  return pd.read_parquet(path)
    return pd.read_csv(path)


src = load_source(SRC_PATH)
missing_cols = [c for c in REQUIRED if c not in src.columns]
if missing_cols:
    raise SystemExit(f"ERROR: Required variables missing from source: {missing_cols}")
for model_path in MODEL_DIR.glob("pipeline_*.pkl"):
    model_path.unlink()
HASDATE = bool(DATECOL) and DATECOL in src.columns
print(f"Data check passed. HASDATE={HASDATE}")
title("Source data check"); src.info(); print(src.head())

# ------------------------------- A. HELPERS --------------------------------
def score_metrics(scored, stage, variant, pref=1):
    """Metrics on VALIDATION rows of a scored frame (cols: DataSplit, willDefault, p)."""
    v = scored[scored.DataSplit == "Valid"]
    nv, ok = len(v), v[v.p.notna()]
    ns = len(ok)
    if ns < 50:
        RESULTS.append(dict(Stage=stage, Variant=variant, AUC=np.nan, Accuracy_50=np.nan,
                            Accuracy_best=np.nan, Thr_accuracy=np.nan, F1_50=np.nan,
                            F1_best=np.nan, Thr_best=np.nan, Coverage=0, Eligible=0, Pref=pref)); return
    cov = ns / nv
    a = (ok.willDefault == "Yes").values.astype(int); p = ok.p.values
    auc = roc_auc_score(a, p)
    thrs = np.arange(1, 20) / 20
    f1s, accuracies = [], []
    for t in thrs:
        tp = np.sum((a == 1) & (p >= t)); fp = np.sum((a == 0) & (p >= t)); fn = np.sum((a == 1) & (p < t))
        f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
        accuracies.append(np.mean((p >= t) == a))
    f1s = np.array(f1s); ib = int(np.argmax(f1s))          # first max = lowest threshold on ties
    accuracies = np.array(accuracies); ia = int(np.argmax(accuracies))
    RESULTS.append(dict(Stage=stage, Variant=variant, AUC=auc, Accuracy_50=accuracies[9],
                        Accuracy_best=accuracies[ia], Thr_accuracy=thrs[ia], F1_50=f1s[9],
                        F1_best=f1s[ib], Thr_best=thrs[ib], Coverage=cov,
                        Eligible=int(cov >= 0.99), Pref=pref))


def pick(stage, by="AUC", tol=0.001):
    """Best metric among eligible variants; ties (within tol) go to lowest Pref."""
    r = pd.DataFrame(RESULTS); r = r[(r.Stage == stage) & (r.Eligible == 1)].copy()
    r["_k"] = -(np.round(r[by] / tol) * tol)
    w = r.sort_values(["_k", "Pref"]).iloc[0].Variant
    print(f"NOTE: [{stage}] WINNER = {w}")
    return w


def show(stage, label):
    r = pd.DataFrame(RESULTS); r = r[r.Stage == stage].sort_values("AUC", ascending=False)
    title(f"{label} (selection on VALIDATION set)")
    print(r[["Variant", "AUC", "Accuracy_50", "Accuracy_best", "Thr_accuracy",
             "F1_50", "F1_best", "Thr_best", "Coverage", "Eligible"]]
          .round(4).to_string(index=False))


def make_X(df, ints, noms):
    """Design matrix; categorical -> reference-cell dummies (first sorted level is reference)."""
    X = df[list(ints)].astype(float)
    if noms:
        X = pd.concat([X, pd.get_dummies(df[list(noms)].astype(str), drop_first=True, dtype=float)], axis=1)
    return X


def fit_model(data, stage, variant, ints, noms, kind="lr", pref=1, save=None):
    data = data.reset_index(drop=True)
    X = make_X(data, ints, noms)
    tr = (data.DataSplit == "Train").values
    y = (data.willDefault == "Yes").astype(int).values
    ok_tr = tr & X.notna().all(axis=1).values
    if kind == "lr":
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1e6, max_iter=2000))
        # (internal standardisation only helps lbfgs converge; predictions are equivalent to plain MLE)
    elif kind == "tree":
        model = GridSearchCV(DecisionTreeClassifier(criterion="gini", min_samples_leaf=10, random_state=SEED),
                             {"ccp_alpha": [0, 1e-4, 5e-4, 1e-3, 5e-3]}, scoring="roc_auc", cv=3, n_jobs=-1)
    else:
        model = RandomForestClassifier(n_estimators=200, max_features=4, min_samples_leaf=10,
                                       max_depth=20, random_state=SEED, n_jobs=-1)
    model.fit(X[ok_tr], y[ok_tr])
    if save:
        model_path = MODEL_DIR / f"pipeline_{stage.lower()}__{variant.lower()}.pkl"
        with model_path.open("wb") as model_file:
            pickle.dump(
                {
                    "model": model,
                    "stage": stage,
                    "variant": variant,
                    "kind": kind,
                    "numeric_features": list(ints),
                    "categorical_features": list(noms),
                    "feature_columns": list(X.columns),
                },
                model_file,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
    out = data.loc[~tr, ["RID", "DataSplit", "willDefault"]].copy()
    out["p"] = np.nan
    Xs = X[~tr]; ok = Xs.notna().all(axis=1).values
    if ok.any():
        out.loc[out.index[ok], "p"] = model.predict_proba(Xs[ok])[:, 1]
    score_metrics(out, stage, variant, pref)
    if save:
        SCORES[save] = out.reset_index(drop=True)
    return model


# ------------------------------- B. LOAD, CLEAN, SPLIT ---------------------
n_raw = len(src)
dd = src.drop(columns=["DataSplit"], errors="ignore").drop_duplicates().copy()
print(f"NOTE: Rows before dedup={n_raw}, after={len(dd)}")

for c in "ORIG_CHN SellerName FTHB_FLG PURPOSE PROP_TYP OCC_STAT STATE RELOCATION_FLG".split():
    s = dd[c].astype("string").str.strip().str.upper()
    s = s.fillna("MISSING")
    dd[c] = s.where(~s.isin(["", "NA", "N/A", "NULL", "UNKNOWN", "?"]), "MISSING").astype(str)
for c in ["CSCORE_B", "CSCORE_C"]:
    dd.loc[(dd[c] < 300) | (dd[c] > 850), c] = np.nan

ids = pd.DataFrame({"LOAN_ID": np.sort(dd.LOAN_ID.unique())})
u = rng.uniform(size=len(ids))
ids["DataSplit"] = np.where(u < 0.6, "Train", np.where(u < 0.8, "Valid", "Test"))   # split BY LOAN ID

base = dd.sort_values("LOAN_ID").merge(ids, on="LOAN_ID", how="left").reset_index(drop=True)
base["RID"] = np.arange(1, len(base) + 1)
base["CSCORE_C_MISSING"] = base.CSCORE_C.isna().astype(int)
base["MI_PCT_MISSING"] = base.MI_PCT.isna().astype(int)
base["MI_TYPE_C"] = base.MI_TYPE.map(lambda x: "MISSING" if pd.isna(x) else
                                     (str(int(x)) if float(x).is_integer() else str(x)))
base["DefaultNum"] = (base.willDefault == "Yes").astype(int)
dvars = []
if HASDATE:
    d = base[DATECOL]
    base["ORIG_DT"] = (pd.to_datetime("01/" + d.astype(str), format="%d/%m/%Y", errors="coerce")
                       if d.dtype == object else pd.to_datetime(d, errors="coerce"))
    base["ORIG_YEAR"] = base.ORIG_DT.dt.year; base["ORIG_MONTH"] = base.ORIG_DT.dt.month
    base["ORIG_QTR"] = base.ORIG_DT.dt.quarter
    dvars = ["ORIG_DT"] + DATEF
base = base[["RID", "LOAN_ID", "DataSplit", "willDefault", "DefaultNum", "SellerName"]
            + NUMVARS + CATVARS + IND + dvars]

title("Split check: rows by partition and target")
print(pd.crosstab(base.DataSplit, base.willDefault))
n_cross = (base.groupby("LOAN_ID").DataSplit.nunique() > 1).sum()
print(f"Loan IDs appearing in more than one partition (must be 0): {n_cross}")

trn = base[base.DataSplit == "Train"]
tr_stats = pd.DataFrame({"mean": trn[NUMVARS].mean(), "median": trn[NUMVARS].median(),
                         "p1": trn[NUMVARS].quantile(.01), "p99": trn[NUMVARS].quantile(.99),
                         "q1": trn[NUMVARS].quantile(.25), "q3": trn[NUMVARS].quantile(.75)})


# ------------------------------- C. UNIT 4: CLEANING -----------------------
def prep(impute="median", outlier="none"):
    """All statistics come from TRAIN rows only."""
    d = base.copy()
    if outlier == "cap":
        for v in NUMVARS:
            s = tr_stats.loc[v]
            if s.p99 > s.p1: d[v] = d[v].clip(s.p1, s.p99)
    if outlier == "trim":
        drop = pd.Series(False, index=d.index)
        for v in NUMVARS:
            s = tr_stats.loc[v]; iqr = s.q3 - s.q1
            if iqr > 0:
                drop |= (d[v] < s.q1 - 3 * iqr) | (d[v] > s.q3 + 3 * iqr)
        d = d[~((d.DataSplit == "Train") & drop)]
    if impute in ("median", "mean"):
        for v in NUMVARS: d[v] = d[v].fillna(tr_stats.loc[v, impute])
    if impute == "delete":
        d = d[~((d.DataSplit == "Train") & d[NUMVARS].isna().any(axis=1))]
    return d.reset_index(drop=True)


u4 = {"Median": prep("median"), "Mean": prep("mean"),
      "MedianCap": prep("median", "cap"), "MedianTrim": prep("median", "trim"),
      "Delete": prep("delete")}
for i, (k, df) in enumerate(u4.items(), 1):
    if k == "Delete":
        fit_model(df, "U4_CLEAN", k, NUMVARS, DELCATS, pref=i)
    else:
        fit_model(df, "U4_CLEAN", k, NUMVARS + IND, CATVARS, pref=i)
win_u4 = pick("U4_CLEAN")
U4DS = u4[win_u4]
show("U4_CLEAN", "Unit 4 - cleaning strategies (Delete has Coverage<1 so it is ineligible)")

# ------------------------------- D. UNIT 5: FEATURES -----------------------
STOP = set("THE OF AND BANK N A NA INC LLC LTD CORP CORPORATION CO COMPANY MORTGAGE FINANCIAL NATIONAL "
           "ASSOCIATION SERVICES LP FSB MTG HOME LOANS LOAN GROUP TRUST MISSING".split())
import re
def seller_key(name):
    for tok in re.split(r"[ ,.\-/&]+", str(name)):
        if tok and tok not in STOP: return tok
    return ""

u5a = U4DS.copy()
u5a["SELLER_KEY"] = u5a.SellerName.map(seller_key)
trn5 = u5a[u5a.DataSplit == "Train"]
cnt = trn5.SELLER_KEY.value_counts()
keep = set(cnt[(cnt >= 0.01 * len(trn5)) & (cnt.index != "")].index)
u5a["SELLER_KEY"] = u5a.SELLER_KEY.where(u5a.SELLER_KEY.isin(keep), "OTHER")


def encode(df, noms, mode):
    """Label / frequency encoding learned on TRAIN only (unseen level -> 0)."""
    d = df.copy(); tr = d[d.DataSplit == "Train"]; ntr = len(tr)
    for v in noms:
        vc = tr[v].dropna().value_counts().sort_index()
        mp = ({lvl: i + 1 for i, lvl in enumerate(vc.index)} if mode == "label"
              else (vc / ntr).to_dict())
        d[v + "_E"] = d[v].map(mp).fillna(0.0)
    return d


def scale(df, nums, mode):
    d = df.copy(); tr = d[d.DataSplit == "Train"]
    for v in nums:
        if mode == "zscore":
            sd = tr[v].std()
            if sd > 0: d[v] = (d[v] - tr[v].mean()) / sd
        else:
            mn, mx = tr[v].min(), tr[v].max()
            if mx > mn: d[v] = (d[v] - mn) / (mx - mn)
    return d


NUMS, INTS, NOMS = list(NUMVARS), NUMVARS + IND, list(CATVARS)
fit_model(u5a, "U5A_FEAT", "Base", NUMVARS + IND, CATVARS, pref=1)
fit_model(u5a, "U5A_FEAT", "Seller", NUMVARS + IND, CATVARS + ["SELLER_KEY"], pref=2)
if HASDATE:
    fit_model(u5a, "U5A_FEAT", "Date", NUMVARS + IND + DATEF, CATVARS, pref=3)
    fit_model(u5a, "U5A_FEAT", "DateSeller", NUMVARS + IND + DATEF, CATVARS + ["SELLER_KEY"], pref=4)
win_u5a = pick("U5A_FEAT")
if "Date" in win_u5a: NUMS += DATEF; INTS += DATEF
if "Seller" in win_u5a: NOMS += ["SELLER_KEY"]
show("U5A_FEAT", "Unit 5a - feature construction")

u5b_label, u5b_freq = encode(u5a, NOMS, "label"), encode(u5a, NOMS, "freq")
ENCINTS = INTS + [v + "_E" for v in NOMS]
fit_model(u5a, "U5B_ENCODE", "OneHot", INTS, NOMS, pref=1)
fit_model(u5b_label, "U5B_ENCODE", "Label", ENCINTS, [], pref=2)
fit_model(u5b_freq, "U5B_ENCODE", "Frequency", ENCINTS, [], pref=3)
win_u5b = pick("U5B_ENCODE")
show("U5B_ENCODE", "Unit 5b - categorical encoding")
if win_u5b == "OneHot": U5BDS = u5a
else:
    U5BDS = {"Label": u5b_label, "Frequency": u5b_freq}[win_u5b]; INTS = ENCINTS; NOMS = []

u5c = {"None": U5BDS, "ZScore": scale(U5BDS, NUMS, "zscore"), "MinMax": scale(U5BDS, NUMS, "minmax")}
for i, (k, df) in enumerate(u5c.items(), 1):
    fit_model(df, "U5C_SCALE", k, INTS, NOMS, pref=i)
win_u5c = pick("U5C_SCALE")
show("U5C_SCALE", "Unit 5c - feature scaling")
U5CDS = u5c[win_u5c]

# ------------------------------- E. MODELLING ------------------------------
trm = U5CDS.DataSplit == "Train"
nyes = ((U5CDS.willDefault == "Yes") & trm).sum(); nno = ((U5CDS.willDefault == "No") & trm).sum()
yes_tr = U5CDS[trm & (U5CDS.willDefault == "Yes")]
m_over = pd.concat([U5CDS, yes_tr], ignore_index=True)                       # duplicate train defaulters
keep_mask = ~(trm & (U5CDS.willDefault == "No")) | (rng.uniform(size=len(U5CDS)) < nyes / nno)
m_under = U5CDS[keep_mask].reset_index(drop=True)

fit_model(U5CDS, "M1_BALANCE", "None", INTS, NOMS, pref=1)
fit_model(m_over, "M1_BALANCE", "Oversample", INTS, NOMS, pref=2)
fit_model(m_under, "M1_BALANCE", "Undersample", INTS, NOMS, pref=3)
win_bal = pick("M1_BALANCE", by="F1_best", tol=0.005)
show("M1_BALANCE", "Class imbalance handling")
BALDS = {"None": U5CDS, "Oversample": m_over, "Undersample": m_under}[win_bal]

fit_model(BALDS, "M2_MODEL", "Logistic", INTS, NOMS, "lr", 1, save="Logistic")
fit_model(BALDS, "M2_MODEL", "Tree", INTS, NOMS, "tree", 2, save="Tree")
fit_model(BALDS, "M2_MODEL", "Forest", INTS, NOMS, "rf", 3, save="Forest")
show("M2_MODEL", "Model comparison")
res = pd.DataFrame(RESULTS)
MODEL_LABELS = {"Logistic": "Logistic Regression", "Tree": "Decision Tree", "Forest": "Random Forest"}
m2 = res[(res.Stage == "M2_MODEL") & res.Eligible.eq(1) & res.Accuracy_best.notna()]
CHAMP = "Forest"
CHALL = m2[m2.Variant != CHAMP].sort_values("Accuracy_best", ascending=False).Variant.iloc[0]
champ_row = m2[m2.Variant == CHAMP].iloc[0]
chall_row = m2[m2.Variant == CHALL].iloc[0]
CHAMP_LABEL, CHALL_LABEL = MODEL_LABELS[CHAMP], MODEL_LABELS[CHALL]
thrA, thrB = float(champ_row.Thr_accuracy), float(chall_row.Thr_accuracy)
print(f"NOTE: Final model={CHAMP_LABEL} (validation accuracy threshold {thrA}); "
      f"Challenger={CHALL_LABEL} (validation accuracy threshold {thrB})")

# ------------------------------- F. UNIT 6: STATISTICS ---------------------
stat = U4DS[U4DS.DataSplit == "Train"]

title("Unit 6 - Descriptive statistics (mean, median, mode, variance, std)")
desc = stat[NUMVARS].agg(["count", "mean", "median", lambda s: s.mode().iloc[0] if len(s.mode()) else np.nan,
                          "var", "std", "min", "max"]).T
desc.columns = ["n", "mean", "median", "mode", "var", "std", "min", "max"]
desc.insert(1, "nmiss", stat[NUMVARS].isna().sum())
print(desc.round(3))

title("Unit 6 - Distributions: histogram with normal and kernel density")
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, v in zip(axes.ravel(), ["ORIG_RT", "CSCORE_B", "DTI", "OLTV"]):
    x = stat[v].dropna(); ax.hist(x, bins=40, density=True, alpha=.5)
    g = np.linspace(x.min(), x.max(), 200)
    ax.plot(g, stats.norm.pdf(g, x.mean(), x.std()), label="normal")
    ax.plot(g, stats.gaussian_kde(x.sample(min(len(x), 20000), random_state=SEED))(g), label="kernel")
    ax.set_title(v); ax.legend()
figsave("unit6_histograms")

TV = ["CSCORE_B", "DTI", "OLTV", "ORIG_RT"]
yes, no = stat[stat.willDefault == "Yes"], stat[stat.willDefault == "No"]
title("Unit 6 - t-test (Welch) and Wilcoxon/Mann-Whitney: defaulters vs non-defaulters")
rows = []
for v in TV:
    a, b = yes[v].dropna(), no[v].dropna()
    t, p = stats.ttest_ind(a, b, equal_var=False)
    diff = a.mean() - b.mean(); se = np.sqrt(a.var() / len(a) + b.var() / len(b))
    w, pw = stats.mannwhitneyu(a, b, alternative="two-sided")
    rows.append(dict(Var=v, MeanDiff=diff, CI_lo=diff - 1.96 * se, CI_hi=diff + 1.96 * se,
                     t=t, p_t=p, MWU_p=pw))
print(pd.DataFrame(rows).round(4).to_string(index=False))

title("Unit 6 - Chi-square tests of default vs categorical predictors (Cramer's V)")
rows = []
for v in ["PURPOSE", "ORIG_CHN", "OCC_STAT", "FTHB_FLG", "PROP_TYP"]:
    ct = pd.crosstab(stat.willDefault, stat[v]); chi2, p, dof, _ = stats.chi2_contingency(ct)
    rows.append(dict(Var=v, chi2=chi2, df=dof, p=p, CramersV=np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))))
print(pd.DataFrame(rows).round(4).to_string(index=False))

title("Unit 6 - 95% confidence intervals: means by default status")
ci = stat.groupby("willDefault")[TV].agg(["count", "mean", "sem"])
for v in TV:
    ci[(v, "lo")] = ci[(v, "mean")] - stats.t.ppf(.975, ci[(v, "count")] - 1) * ci[(v, "sem")]
    ci[(v, "hi")] = ci[(v, "mean")] + stats.t.ppf(.975, ci[(v, "count")] - 1) * ci[(v, "sem")]
print(ci.sort_index(axis=1).round(3))
title("Unit 6 - 95% CI for the default rate (Wilson)")
k, n = int((stat.willDefault == "Yes").sum()), len(stat)
lo, hi = sm.stats.proportion_confint(k, n, method="wilson")
print(f"rate={k/n:.4%}  95% CI=({lo:.4%}, {hi:.4%})")

title("Unit 6 - Correlation of each numeric variable with default (0/1)")
print(pd.DataFrame({"Pearson": [stat[v].corr(stat.DefaultNum) for v in NUMVARS],
                    "Spearman": [stat[v].corr(stat.DefaultNum, method="spearman") for v in NUMVARS]},
                   index=NUMVARS).round(4))
title("Unit 6 - Correlation matrix among numeric predictors")
print(stat[NUMVARS].corr().round(3))

# ---- Regression: ORIG_RT, compared on VALIDATION (lowest RMSE wins)
REGX = [v for v in "ORIG_AMT ORIG_TRM OLTV OCLTV NUM_BO DTI CSCORE_B CSCORE_C NUM_UNIT MI_PCT".split()] + IND
REGC = "ORIG_CHN FTHB_FLG PURPOSE PROP_TYP OCC_STAT RELOCATION_FLG".split()
if HASDATE: REGX += ["ORIG_YEAR"]
rtr, rva = U4DS[U4DS.DataSplit == "Train"].dropna(subset=["ORIG_RT"]), U4DS[U4DS.DataSplit == "Valid"].dropna(subset=["ORIG_RT"])

title("Unit 6 - Simple linear regression: ORIG_RT on CSCORE_B (with 95% CL)")
d1 = rtr.dropna(subset=["CSCORE_B"]); ols = sm.OLS(d1.ORIG_RT, sm.add_constant(d1.CSCORE_B)).fit()
print(ols.summary().tables[1]); print(ols.conf_int(alpha=.05))

reg_rows = []
def reg_metrics(name, y, pred):
    reg_rows.append(dict(Model=name, RMSE=np.sqrt(mean_squared_error(y, pred)),
                         R2=1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2),
                         MAE=mean_absolute_error(y, pred)))
v1 = rva.dropna(subset=["CSCORE_B"])
reg_metrics("Simple linear (CSCORE_B)", v1.ORIG_RT.values, ols.predict(sm.add_constant(v1.CSCORE_B)).values)
Xall = make_X(pd.concat([rtr, rva]), REGX, REGC); Xt, Xv = Xall.iloc[:len(rtr)], Xall.iloc[len(rtr):]
okt, okv = Xt.notna().all(axis=1).values, Xv.notna().all(axis=1).values
mlr = LinearRegression().fit(Xt[okt], rtr.ORIG_RT[okt])
reg_metrics("Multiple linear", rva.ORIG_RT[okv].values, mlr.predict(Xv[okv]))
las = make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=SEED)).fit(Xt[okt], rtr.ORIG_RT[okt])
reg_metrics("LASSO (CV)", rva.ORIG_RT[okv].values, las.predict(Xv[okv]))
reg_results = pd.DataFrame(reg_rows).sort_values("RMSE")
title("Unit 6 - Regression model comparison on VALIDATION set (lowest RMSE wins)")
print(reg_results.round(4).to_string(index=False))

# ------------------------------- G. UNIT 7: BUSINESS CASE ------------------
kpi = pd.DataFrame([dict(Loans=len(U4DS), Default_Rate=U4DS.DefaultNum.mean(), Avg_Loan_Amount=U4DS.ORIG_AMT.mean(),
                         Avg_Rate=U4DS.ORIG_RT.mean(), Avg_Credit_Score=U4DS.CSCORE_B.mean(),
                         Avg_LTV=U4DS.OLTV.mean(), Avg_DTI=U4DS.DTI.mean())])
dr_all = kpi.Default_Rate.iloc[0]
title("Unit 7 - Portfolio KPIs"); print(kpi.round(4).to_string(index=False))
for var in ["PURPOSE", "OCC_STAT", "ORIG_CHN", "FTHB_FLG"]:
    title(f"Unit 7 - Default rate by {var}")
    print(U4DS.groupby(var).agg(Loans=("DefaultNum", "size"), Default_Rate=("DefaultNum", "mean"),
                                Avg_Amount=("ORIG_AMT", "mean")).sort_values("Default_Rate", ascending=False).round(4))

# ---- Segmentation: k-means vs Ward vs average linkage, k=3..6
seg0 = U4DS[U4DS.DataSplit == "Train"].dropna(subset=SEGVARS)
seg0 = seg0.sample(n=min(SEGN, len(seg0)), random_state=SEED).reset_index(drop=True)
seg0["seg_id"] = np.arange(1, len(seg0) + 1)
Z = ((seg0[SEGVARS] - seg0[SEGVARS].mean()) / seg0[SEGVARS].std(ddof=1)).values
sst = ((Z - Z.mean(0)) ** 2).sum()

def clus_metrics(labels, method, k):
    ssw = sum(((Z[labels == c] - Z[labels == c].mean(0)) ** 2).sum() for c in np.unique(labels))
    n = len(Z)
    return dict(Method=method, K=k, CH=((sst - ssw) / (k - 1)) / (ssw / (n - k)), R2=(sst - ssw) / sst,
                MinShare=pd.Series(labels).value_counts(normalize=True).min())

seg_rows, seg_labels = [], {}
link = {"ward": linkage(Z, "ward"), "avg": linkage(Z, "average")}
for k in range(3, 7):
    lab = KMeans(n_clusters=k, n_init=10, max_iter=100, random_state=SEED).fit_predict(Z)
    seg_labels[("km", k)] = lab; seg_rows.append(clus_metrics(lab, "km", k))
    for m in ("ward", "avg"):
        lab = fcluster(link[m], k, "maxclust"); seg_labels[(m, k)] = lab
        seg_rows.append(clus_metrics(lab, m, k))
seg_results = pd.DataFrame(seg_rows).sort_values("CH", ascending=False)
title("Unit 7 - Segmentation comparison (higher CH better; MinShare<5% disqualified)")
print(seg_results.round(4).to_string(index=False))
w = seg_results[seg_results.MinShare >= 0.05].iloc[0]; segm, segk = w.Method, int(w.K)
print(f"NOTE: Segmentation winner = {segm} with k={segk}")
seg0["Segment"] = seg_labels[(segm, segk)]
seg_prof = (seg0.groupby("Segment").agg(Loans=("seg_id", "size"), Avg_Amount=("ORIG_AMT", "mean"),
            Avg_Rate=("ORIG_RT", "mean"), Avg_Score=("CSCORE_B", "mean"), Avg_DTI=("DTI", "mean"),
            Avg_LTV=("OLTV", "mean"), Default_Rate=("DefaultNum", "mean")).reset_index())
seg_prof.insert(2, "Share", seg_prof.Loans / seg_prof.Loans.sum())
seg_prof = seg_prof.sort_values("Default_Rate", ascending=False)
hs = seg_prof.iloc[0]; lo_dr = seg_prof.Default_Rate.min()
title(f"Unit 7 - Chosen segmentation: profile ({segm}, k={segk}), highest default rate first")
print(seg_prof.round(4).to_string(index=False))

# ---- Time series
tsm, ts_slope, ts_p = "NA", "NA", "NA"
if not HASDATE:
    print("NOTE: No date column - time-series section skipped.")
else:
    raw = (U4DS.dropna(subset=["ORIG_DT"]).assign(month=lambda d: d.ORIG_DT.dt.to_period("M").dt.to_timestamp())
           .groupby("month").agg(avg_rate=("ORIG_RT", "mean"), n_loans=("ORIG_RT", "size"),
                                 default_rate=("DefaultNum", "mean")))
    ts = raw.reindex(pd.date_range(raw.index.min(), raw.index.max(), freq="MS"))
    ts["avg_rate"] = ts.avg_rate.ffill(); ts["t"] = np.arange(1, len(ts) + 1); nts = len(ts)
    if nts < HOLDOUT + 24:
        print("NOTE: Series too short for forecasting.")
    else:
        title("Unit 7 - Trend analysis: monthly average origination rate")
        tr_fit = sm.OLS(ts.avg_rate, sm.add_constant(ts.t)).fit()
        print(tr_fit.summary().tables[1]); ts_slope, ts_p = tr_fit.params["t"], tr_fit.pvalues["t"]
        fig, ax = plt.subplots(figsize=(9, 4)); ts.avg_rate.plot(ax=ax)
        ax.plot(ts.index, tr_fit.fittedvalues, "--"); ax.set_ylabel("Average origination rate"); figsave("unit7_trend")
        for col, name in [("n_loans", "loans_per_month"), ("default_rate", "default_rate_by_month")]:
            fig, ax = plt.subplots(figsize=(9, 4)); ts[col].plot(ax=ax); ax.set_title(col); figsave(f"unit7_{name}")

        train, hold = ts.iloc[:nts - HOLDOUT], ts.iloc[nts - HOLDOUT:]
        fcs = {"Naive": np.repeat(train.avg_rate.iloc[-1], HOLDOUT)}
        fcs["ESM damped trend"] = ExponentialSmoothing(train.avg_rate, trend="add", damped_trend=True
                                                       ).fit().forecast(HOLDOUT).values
        fcs["ARIMA(1,1,1)"] = ARIMA(train.avg_rate, order=(1, 1, 1)).fit().forecast(HOLDOUT).values
        ts_res = pd.DataFrame([dict(Method=m, MAPE=np.mean(np.abs(hold.avg_rate.values - f) / np.abs(hold.avg_rate.values)) * 100,
                                    RMSE=np.sqrt(np.mean((hold.avg_rate.values - f) ** 2))) for m, f in fcs.items()]
                              ).sort_values("MAPE")
        title(f"Unit 7 - Forecast comparison on {HOLDOUT}-month holdout (lowest MAPE wins)")
        print(ts_res.round(3).to_string(index=False)); tsm = ts_res.Method.iloc[0]

        idx = pd.date_range(ts.index[-1] + pd.offsets.MonthBegin(1), periods=12, freq="MS")
        if tsm.startswith("Naive"): f12 = np.repeat(ts.avg_rate.iloc[-1], 12)
        elif tsm.startswith("ESM"):
            f12 = ExponentialSmoothing(ts.avg_rate, trend="add", damped_trend=True).fit().forecast(12).values
        else: f12 = ARIMA(ts.avg_rate, order=(1, 1, 1)).fit().forecast(12).values
        fig, ax = plt.subplots(figsize=(9, 4)); ts.avg_rate.plot(ax=ax)
        ax.plot(idx, f12, "--", lw=2); ax.set_title(f"12-month forecast of average origination rate (winner: {tsm})")
        figsave("unit7_forecast")

# ------------------------------- H. UNIT 8: A/B TEST (TEST SET) ------------
def delong_test(y, p1, p2):
    """Paired DeLong test for the difference in AUC. Returns (auc1, auc2, diff, z, p)."""
    def midrank(x):
        o = np.argsort(x); z = x[o]; n = len(x); t = np.zeros(n); i = 0
        while i < n:
            j = i
            while j < n and z[j] == z[i]: j += 1
            t[i:j] = 0.5 * (i + j - 1) + 1; i = j
        out = np.empty(n); out[o] = t; return out
    pos, neg = y == 1, y == 0; m, n = pos.sum(), neg.sum()
    aucs, v10, v01 = [], [], []
    for p in (p1, p2):
        tx, ty, tz = midrank(p[pos]), midrank(p[neg]), midrank(p)
        aucs.append(tz[pos].sum() / m / n - (m + 1) / 2 / n)
        v10.append((tz[pos] - tx) / n); v01.append(1 - (tz[neg] - ty) / m)
    s = np.cov(np.vstack(v10)) / m + np.cov(np.vstack(v01)) / n
    d = aucs[0] - aucs[1]; var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    z = d / np.sqrt(var); return aucs[0], aucs[1], d, z, 2 * stats.norm.sf(abs(z))

a, b = SCORES[CHAMP], SCORES[CHALL]
ab = (a[a.DataSplit == "Test"][["RID", "willDefault", "p"]].rename(columns={"p": "pA"})
      .merge(b[b.DataSplit == "Test"][["RID", "p"]].rename(columns={"p": "pB"}), on="RID").dropna())
ab["act"] = (ab.willDefault == "Yes").astype(int)
ab["predA"] = (ab.pA >= thrA).astype(int); ab["predB"] = (ab.pB >= thrB).astype(int)
ab["corrA"] = (ab.predA == ab.act).astype(int); ab["corrB"] = (ab.predB == ab.act).astype(int)

title(f"Unit 8 - DeLong test for AUC difference (A={CHAMP_LABEL} vs B={CHALL_LABEL})")
aA, aB, dlt, z, pz = delong_test(ab.act.values, ab.pA.values, ab.pB.values)
print(f"AUC A={aA:.4f}  AUC B={aB:.4f}  diff={dlt:.4f}  z={z:.3f}  p={pz:.4g}")
fig, ax = plt.subplots(figsize=(5.5, 5.5))
for nm, col in [(f"A {CHAMP_LABEL}", "pA"), (f"B {CHALL_LABEL}", "pB")]:
    fpr, tpr, _ = roc_curve(ab.act, ab[col]); ax.plot(fpr, tpr, label=nm)
ax.plot([0, 1], [0, 1], "k--"); ax.set_xlabel("1 - Specificity"); ax.set_ylabel("Sensitivity"); ax.legend()
figsave("unit8_roc")

title("Unit 8 - McNemar test: do A and B differ in how often they are correct?")
ct = pd.crosstab(ab.corrA, ab.corrB).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
print(ct); print(mcnemar(ct.values, exact=False, correction=True))

boot = []
n = len(ab); y, pA_, pB_ = ab.act.values, ab.pA.values, ab.pB.values
for _ in range(500):
    i = rng.integers(0, n, n)
    if y[i].min() == y[i].max(): continue
    boot.append(roc_auc_score(y[i], pA_[i]) - roc_auc_score(y[i], pB_[i]))
mdiff, blo, bhi = np.mean(boot), *np.percentile(boot, [2.5, 97.5])

def test_metrics(p, thr, label):
    pr = p >= thr
    TP, FP = int(np.sum(pr & (y == 1))), int(np.sum(pr & (y == 0)))
    TN, FN = int(np.sum(~pr & (y == 0))), int(np.sum(~pr & (y == 1)))
    return dict(Model=label, Thr=thr, TP=TP, FP=FP, TN=TN, FN=FN, AUC=roc_auc_score(y, p),
                Accuracy=100 * (TP + TN) / (TP + FP + TN + FN), Precision=100 * TP / max(1, TP + FP),
                Recall=100 * TP / max(1, TP + FN), Specificity=100 * TN / max(1, TN + FP),
                F1=100 * 2 * TP / max(1, 2 * TP + FP + FN))
test_final = pd.DataFrame([
    test_metrics(pA_, thrA, f"A: {CHAMP_LABEL}"),
    test_metrics(pB_, thrB, f"B: {CHALL_LABEL}"),
])
title("Unit 8 - FINAL TEST-SET RESULTS (thresholds chosen on validation)")
print(test_final.round(4).to_string(index=False))

if blo > 0: auc_comparison = f"Variant A ({CHAMP_LABEL}) has significantly higher AUC."
elif bhi < 0: auc_comparison = f"Variant B ({CHALL_LABEL}) has significantly higher AUC."
else: auc_comparison = "There is no significant AUC difference between A and B."
verdict = f"{CHAMP_LABEL} remains the selected final model. {auc_comparison}"

# ------------------------------- I. FINAL REPORT ---------------------------
results_df = pd.DataFrame(RESULTS)
title("Every comparison made (all stages)")
print(results_df.drop(columns="Pref").round(4).to_string(index=False))
print(f"""
==================== PIPELINE WINNERS (carried forward) ====================
Unit 4  cleaning      : {win_u4}
Unit 5a features      : {win_u5a}
Unit 5b encoding      : {win_u5b}
Unit 5c scaling       : {win_u5c}
Imbalance handling    : {win_bal}
Final model           : {CHAMP_LABEL} | challenger: {CHALL_LABEL} (ranked by validation accuracy)
Time-series forecast  : {tsm}

==================== UNIT 8 A/B RESULT ====================
AUC difference A-B (test): mean={mdiff:.4f}  95% bootstrap CI=[{blo:.4f}, {bhi:.4f}]
Verdict: {verdict}

==================== UNIT 7 RECOMMENDATIONS ====================
1. Portfolio default rate is {dr_all:.2%}.
2. Highest-risk segment (#{hs.Segment}): default rate {hs.Default_Rate:.2%} vs lowest segment {lo_dr:.2%},
   avg credit score {hs.Avg_Score:.1f}, avg LTV {hs.Avg_LTV:.1f}. Tighten underwriting or review pricing here first.
3. Use the final model's validation-accuracy threshold to flag loans for manual review.
4. Origination-rate trend slope per month: {ts_slope} (p={ts_p}). Re-check pricing assumptions if the trend is significant.
""")

# ------------------------------- DASHBOARD EXPORT --------------------------
sc = SCORES[CHAMP][["RID", "p"]].rename(columns={"p": "Default_Probability"})
loans = U4DS.merge(sc, on="RID", how="left")
loans["Risk_Rank"] = pd.qcut(loans.Default_Probability.rank(method="first"), 3, labels=False)  # 0,1,2 (proc rank groups=3)

def band(x, cuts, labels, unknown="Unknown", right=True):
    if pd.isna(x): return unknown
    for c, l in zip(cuts, labels):
        if (x <= c if right else x < c): return l
    return labels[-1]
loans["Credit_Band"] = loans.CSCORE_B.map(lambda x: band(x, [619.999, 679.999, 739.999], ["a) <620", "b) 620-679", "c) 680-739", "d) 740+"]))
loans["LTV_Band"] = loans.OLTV.map(lambda x: band(x, [60, 80, 95], ["a) <=60", "b) 61-80", "c) 81-95", "d) >95"]))
loans["DTI_Band"] = loans.DTI.map(lambda x: band(x, [28, 36, 43], ["a) <=28", "b) 29-36", "c) 37-43", "d) >43"]))
loans["Actual_Outcome"] = np.where(loans.willDefault == "Yes", "Defaulted", "Did not default")
loans["Scored"] = np.where(loans.Default_Probability.isna(), "No", "Yes")
pr, d_ = loans.Default_Probability >= thrA, loans.willDefault == "Yes"
loans["Risk_Band"] = np.where(loans.Scored == "Yes", loans.Risk_Rank.map({0: "Low", 1: "Medium", 2: "High"}), "Not scored")
loans["Model_Outcome"] = np.select([loans.Scored == "No", pr & d_, pr & ~d_, ~pr & ~d_],
                                   ["Not scored", "True positive", "False positive", "True negative"], "False negative")
loans = loans.drop(columns="Risk_Rank")

seg_out = seg_prof.assign(Segment_Name=lambda d: "Segment " + d.Segment.astype(str))
winners = pd.DataFrame({"Step": ["Unit 4 - Cleaning", "Unit 5a - Features", "Unit 5b - Encoding", "Unit 5c - Scaling",
                                 "Imbalance handling", "Final model (A)", "Challenger model (B)"],
                        "Winner": [win_u4, win_u5a, win_u5b, win_u5c, win_bal, CHAMP_LABEL, CHALL_LABEL]})
roc_rows = []
for nm, col in [(f"A: {CHAMP_LABEL}", "pA"), (f"B: {CHALL_LABEL}", "pB")]:
    f, t_, th = roc_curve(ab.act, ab[col])
    roc_rows.append(pd.DataFrame(dict(Model=nm, Sensitivity=t_, One_Minus_Specificity=f, Threshold=th)))
x = np.arange(0, 1.0001, .05)
roc_rows.append(pd.DataFrame(dict(Model="Random guess", Sensitivity=x, One_Minus_Specificity=x, Threshold=np.nan)))
va_roc = pd.concat(roc_rows, ignore_index=True)

# Gains / lift / threshold / calibration (test, scored loans)
tst = loans[(loans.DataSplit == "Test") & (loans.Scored == "Yes")][["Default_Probability", "DefaultNum"]].copy()
tst["Decile"] = pd.qcut(tst.Default_Probability.rank(method="first", ascending=False), 10, labels=False) + 1
tot_def, tot_n = tst.DefaultNum.sum(), len(tst)
g = tst.groupby("Decile").agg(Loans=("DefaultNum", "size"), Defaults=("DefaultNum", "sum"),
                              Actual_Default_Rate=("DefaultNum", "mean"),
                              Predicted_Default_Rate=("Default_Probability", "mean")).reset_index()
g1 = g.copy(); g1["Pct_Loans_Reviewed"] = g.Loans.cumsum() / tot_n
g1["Pct_Defaults_Caught"] = g.Defaults.cumsum() / tot_def; g1["Random_Baseline"] = g1.Pct_Loans_Reviewed
g1["Lift"] = g.Actual_Default_Rate / (tot_def / tot_n)
va_gains = pd.concat([pd.DataFrame([dict(Decile=0, Loans=0, Defaults=0, Pct_Loans_Reviewed=0,
                                         Pct_Defaults_Caught=0, Random_Baseline=0)]), g1], ignore_index=True)
th_rows = []
for t_ in np.arange(1, 20) / 20:
    pr_ = tst.Default_Probability >= t_; yy = tst.DefaultNum == 1
    TP, FP, FN, TN = (pr_ & yy).sum(), (pr_ & ~yy).sum(), (~pr_ & yy).sum(), (~pr_ & ~yy).sum()
    th_rows.append(dict(Threshold=t_, TP=TP, FP=FP, FN=FN, TN=TN, Precision=TP / max(1, TP + FP),
                        Recall=TP / max(1, TP + FN), F1=2 * TP / max(1, 2 * TP + FP + FN),
                        Flagged_Share=(TP + FP) / (TP + FP + TN + FN), Total_Cost=MISS_COST * FN + FP))
va_threshold = pd.DataFrame(th_rows)
va_calibration = g.assign(Perfect_Calibration=g.Predicted_Default_Rate)

tables = {"va_loans": loans, "va_model_results": results_df, "va_winners": winners, "va_test_final": test_final,
          "va_roc": va_roc, "va_kpi": kpi, "va_segments": seg_out, "va_segmentation_compare": seg_results,
          "va_regression_compare": reg_results, "va_gains": va_gains, "va_threshold": va_threshold,
          "va_calibration": va_calibration}
for name, df in tables.items():
    df.to_csv(DASH_DIR / f"{name}.csv", index=False)
    try: df.to_parquet(DASH_DIR / f"{name}.parquet", index=False)
    except Exception: pass
title("Tables saved for dashboarding"); print(sorted(p.name for p in DASH_DIR.glob("*.csv")))
# NOTE: SAS Viya/CAS upload (cas mysess; proc casutil) has no direct Python equivalent here.
#       Use the CSVs/parquet above, or the `swat` package (conn.upload_frame) if you have a CAS server.

# ------------------------------- EDA + INSIGHTS + FAIRNESS -----------------
import seaborn as sns
L = loans
title("EDA 1 - Target distribution (class balance)")
print((L.willDefault.value_counts(normalize=True) * 100).round(2))
fig, ax = plt.subplots(figsize=(4, 4)); (L.willDefault.value_counts(normalize=True) * 100).plot.bar(ax=ax); figsave("eda_target")

title("EDA 2 - Missing values in the RAW data (before imputation)")
miss_pct = (src[NUMVARS + ["MI_TYPE"]].isna().mean() * 100).sort_values(ascending=False)
print(miss_pct.round(2))
fig, ax = plt.subplots(figsize=(7, 4)); miss_pct.plot.barh(ax=ax); ax.invert_yaxis(); ax.set_xlabel("% of rows missing"); figsave("eda_missing")

for v in ["CSCORE_B", "OLTV", "DTI", "ORIG_RT"]:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.histplot(data=L, x=v, hue="willDefault", stat="density", common_norm=False, kde=True, alpha=.4, ax=axes[0])
    sns.boxplot(data=L, x="willDefault", y=v, ax=axes[1]); axes[0].set_title(f"{v} by default status"); figsave(f"eda_{v}")

fig, ax = plt.subplots(figsize=(9, 4))
sns.barplot(data=L, x="PURPOSE", y="DefaultNum", hue="OCC_STAT", errorbar=None, ax=ax); ax.set_ylabel("Default rate"); figsave("eda_purpose_occ")
cm = L[["ORIG_RT", "ORIG_AMT", "ORIG_TRM", "OLTV", "DTI", "CSCORE_B", "DefaultNum"]].corr()
fig, ax = plt.subplots(figsize=(7, 6)); sns.heatmap(cm, annot=True, fmt=".2f", cmap="bwr", center=0, ax=ax); figsave("eda_corr")

# ---- Business insights
base_dr = L.DefaultNum.mean(); frames = []
for var in ["PURPOSE", "OCC_STAT", "ORIG_CHN", "FTHB_FLG", "Credit_Band", "LTV_Band", "DTI_Band"]:
    t_ = L.groupby(var).agg(Loans=("DefaultNum", "size"), Default_Rate=("DefaultNum", "mean")).reset_index()
    t_ = t_[t_.Loans >= 300]; t_.insert(0, "Variable", var); t_ = t_.rename(columns={var: "Grp"}); frames.append(t_)
allg = pd.concat(frames); allg["Grp"] = allg.Grp.astype(str); allg["Rate_vs_Portfolio"] = allg.Default_Rate / base_dr
title("Insight table 1 - riskiest groups (1.50 = 50% above the portfolio average)")
print(allg.sort_values("Default_Rate", ascending=False).head(8).round(4).to_string(index=False))
title("Insight table 2 - safest groups")
print(allg.sort_values("Default_Rate").head(5).round(4).to_string(index=False))

c20 = va_gains.loc[va_gains.Decile == 2, "Pct_Defaults_Caught"].iloc[0]
l1 = va_gains.loc[va_gains.Decile == 1, "Lift"].iloc[0]
bt = va_threshold.sort_values("Total_Cost").iloc[0]
sg = seg_out.sort_values("Default_Rate", ascending=False).iloc[0]
ntest = int(((L.DataSplit == "Test") & (L.Scored == "Yes")).sum())
title("Insight table 3 - numbers to quote in the report")
print(f"""Base default rate: {base_dr:.1%}
1. Reviewing the riskiest 20% of loans catches {c20:.1%} of all defaults (random review catches 20%).
2. The riskiest decile defaults at {l1:.2f} times the portfolio rate.
3. Lowest-cost flagging cut-off is {bt.Threshold}: catches {bt.Recall:.1%} of defaults, precision {bt.Precision:.1%},
   flagging {bt.Flagged_Share:.1%} of loans (assumes a missed default costs {MISS_COST}x a false alarm).
4. Highest-risk segment ({sg.Segment_Name}): default rate {sg.Default_Rate:.1%}, average credit score {sg.Avg_Score:.0f}, average LTV {sg.Avg_LTV:.1f}.
(Test-set loans scored: {ntest})""")

# ---- Fairness audit (test loans only)
T = L[(L.DataSplit == "Test") & (L.Scored == "Yes")]
aud_frames = []
for var, minn in [("FTHB_FLG", 100), ("OCC_STAT", 100), ("ORIG_CHN", 100), ("PROP_TYP", 100), ("STATE", 200)]:
    def f(d):
        pos = (d.Actual_Outcome == "Defaulted").sum(); neg = (d.Actual_Outcome == "Did not default").sum()
        return pd.Series(dict(Loans=len(d), Actual_Default_Rate=pos / len(d),
                              Flag_Rate=d.Model_Outcome.isin(["True positive", "False positive"]).mean(),
                              Recall=(d.Model_Outcome == "True positive").sum() / max(1, pos),
                              False_Positive_Rate=(d.Model_Outcome == "False positive").sum() / max(1, neg)))
    t_ = T.groupby(var).apply(f); t_ = t_[t_.Loans >= minn].reset_index().rename(columns={var: "Grp"})
    t_["Grp"] = f"{var}: " + t_.Grp.astype(str); aud_frames.append(t_)
aud = pd.concat(aud_frames).sort_values("False_Positive_Rate", ascending=False)
title("Fairness audit - model behaviour by group (test set, groups with enough loans)")
print(aud.round(4).to_string(index=False))
fig, ax = plt.subplots(figsize=(8, max(4, 0.25 * len(aud))))
ax.barh(aud.Grp, aud.False_Positive_Rate); ax.invert_yaxis()
ax.set_title("False-positive rate by group (creditworthy borrowers wrongly flagged)"); figsave("fairness_fpr")
print(f"\nDone. Figures in {FIG_DIR}, tables in {DASH_DIR}")