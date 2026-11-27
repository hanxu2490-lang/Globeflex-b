"""Module B: out-of-sample portfolio validation and DCC-GARCH (Question 1).

Module A3 reports the in-sample mean-variance results. B uses the same A3 optimization convention only for its
own out-of-sample tests; it does not repeat A3's full-sample or rolling in-sample tables and figures.

Out-of-sample tests (T7-T9d, Fig 5)
- Two separate strategies, with 60- and 120-month look-backs. At the end of each month t, take the previous 60 (or 120)
  months of monthly simple returns; annualize mean and covariance (x 12); risk-free = average 3-month T-bill over the same
  months; choose long-only weights summing to 1 that maximize the Sharpe ratio or minimize variance (with EM fixed at 10% or
  20%, the S&P 500 / U.S. Aggregate split of the rest on a 451-point grid; otherwise SLSQP); hold them in month t+1 only and
  record the realized return. No data after t is used. Then move one month ahead.
- Baseline S&P 500 + U.S. Aggregate; + MSCI EM, EM ex-IT or EM IT, free or fixed at 10% / 20%. First holding month
  2006-01 (60 months; 248 months to 2026-08) or 2011-01 (120 months; 188 months). Geometric annual return, volatility,
  Sharpe ratio (mean excess return / sigma x sqrt 12) and maximum drawdown, by five-year block and in total.
- Results are also split at Module C's break (October 2009); with 120 months there are no holding months before it.
- Country test: S&P 500, U.S. Aggregate and all eight EM countries optimized jointly on the previous 60 months; first
  holding month April 2020. Transaction costs are ignored.
- Stress months (T9e): the out-of-sample portfolios' average monthly return in Question 2's financial-stress and
  geopolitical / trade-stress months, past (before 2018) and current, against normal months; descriptive, not a test.

Dynamic-correlation tests
- Weekly and monthly univariate GARCH diagnostics (`arch` package) followed by pairwise DCC-GARCH.
- DCC persistence-cap sensitivity and 36-/60-month rolling-correlation gaps.
"""
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from arch import arch_model  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.special import expit, logit  # noqa: E402
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch  # noqa: E402

from . import config as C  # noqa: E402
from . import q2_data_prep  # noqa: E402
from .q1_data import BLUE, BREAK, COUNTRIES, GOLD, NAVY, RED, panel, weekly_log  # noqa: E402

OUT_DIR = C.OUT_DIR / "q1" / "module_B"
START, END = "2001-01-31", "2026-08-31"
US, VERSIONS = ["S&P 500", "US Agg"], ["MSCI EM", "EM ex-IT", "EM IT"]
COUNTRY_ASSETS = US + COUNTRIES
LOOKBACKS, FIXED = [60, 120], [0.10, 0.20]
AFTER = (pd.Period(BREAK, "M") + 1).strftime("%Y-%m")
EVAL = {"2006–10": ("2006", "2010"), "2011–15": ("2011", "2015"), "2016–20": ("2016", "2020"), "2021–26": ("2021", END),
        f"Before break (…{BREAK})": ("2006", BREAK), f"After break ({AFTER}…)": (AFTER, END), "Total": ("2006", END)}


# ---------------------------------------------------------------- 2. A3 optimizer and out-of-sample backtest
def oos_data():
    """Monthly simple returns for the out-of-sample tests: S&P 500, U.S. Agg, MSCI EM, EM ex-IT, EM IT, the 8 countries."""
    p = panel()
    em = p["ret"][["EM", "EM_exIT", "EM_IT", *COUNTRIES]].rename(columns={"EM": "MSCI EM", "EM_exIT": "EM ex-IT", "EM_IT": "EM IT"})
    return pd.concat([p["us"], em], axis=1).loc[START:END]


def solve(mu, S, r_f, kind="sharpe"):
    """A3's SLSQP optimizer: max Sharpe or min variance, long-only, weights sum to 1."""
    n = len(mu)
    f = (lambda w: -(w @ mu - r_f) / np.sqrt(w @ S @ w)) if kind == "sharpe" else (lambda w: w @ S @ w)
    res = minimize(f, np.full(n, 1 / n), method="SLSQP", bounds=[(0, 1)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], options={"ftol": 1e-12, "maxiter": 1000})
    return res.x


def weights_at(hist, assets, kind, fix=None):
    """Weights from one estimation window; with EM fixed, a 451-point grid over the S&P 500 share."""
    mu, S, r_f = hist[assets].mean().values * 12, hist[assets].cov().values * 12, hist["rf"].mean() * 12
    if fix is not None:                                   # [S&P 500, US Agg, EM]
        s = np.linspace(0, 1 - fix, 451); Wm = np.column_stack([s, 1 - fix - s, np.full_like(s, fix)])
        pr, pv = Wm @ mu, np.sqrt(np.einsum("ij,jk,ik->i", Wm, S, Wm))
        return Wm[np.argmax((pr - r_f) / pv) if kind == "sharpe" else np.argmin(pv)]
    return solve(mu, S, r_f, kind)


def backtest(ret, rf, assets, kind, lb, fix=None):
    """Each month t: weights from months t-lb ... t-1, held in month t; the realized returns."""
    d = ret[assets].join(rf.rename("rf")).dropna(); out = {}
    for i in range(lb, len(d)):
        out[d.index[i]] = float(weights_at(d.iloc[i - lb:i], assets, kind, fix) @ d[assets].iloc[i].values)
    return pd.Series(out)


def perf_stats(r, rf):
    r = r.dropna(); x = r - rf.reindex(r.index); wealth = (1 + r).cumprod()
    return pd.Series({"months": len(r), "ann. return %": ((1 + r).prod() ** (12 / len(r)) - 1) * 100, "ann. vol %": r.std() * np.sqrt(12) * 100,
                      "Sharpe": x.mean() / r.std() * np.sqrt(12), "max drawdown %": (wealth / wealth.cummax() - 1).min() * 100})


def out_of_sample(rf):
    """Steps 5-6 of A3's notebook: T7-T9d and Fig 5."""
    ret = oos_data(); res = {}
    oos = {}
    for lb in LOOKBACKS:
        for kind in ["sharpe", "minvar"]:
            oos[(lb, kind, "Baseline")] = backtest(ret, rf, US, kind, lb)
            for v in VERSIONS:
                oos[(lb, kind, f"+ {v} (free)")] = backtest(ret, rf, US + [v], kind, lb)
                for f in FIXED:
                    oos[(lb, kind, f"+ {int(f * 100)}% {v}")] = backtest(ret, rf, US + [v], kind, lb, fix=f)
    rows = {(f"{lb}m", kind, name, blk): perf_stats(r.loc[a:z], rf)
            for (lb, kind, name), r in oos.items() for blk, (a, z) in EVAL.items() if len(r.loc[a:z]) >= 24}
    t7 = pd.DataFrame(rows).T; t7.index.names = ["look-back", "objective", "portfolio", "period"]; t7 = t7.round(3)
    base7 = t7.xs("Baseline", level="portfolio")["Sharpe"]
    res["T7_oos_performance"] = t7
    res["T8_oos_sharpe_vs_baseline"] = t7["Sharpe"].unstack("portfolio").sub(base7, axis=0).drop(columns="Baseline").round(3)

    # eight countries, 60-month look-back, from 2020-04
    c_rows, c_w, c_ser, c_wts = {}, {}, {}, {}
    d = ret[COUNTRY_ASSETS].join(rf.rename("rf")).dropna()
    for kind in ["sharpe", "minvar"]:
        r_c, r_b, ws = {}, {}, {}
        for i in range(60, len(d)):
            h = d.iloc[i - 60:i]; dt = d.index[i]
            w = weights_at(h, COUNTRY_ASSETS, kind); wb = weights_at(h, US, kind)
            r_c[dt] = float(w @ d[COUNTRY_ASSETS].iloc[i].values); r_b[dt] = float(wb @ d[US].iloc[i].values); ws[dt] = w
        c_rows[(kind, "Baseline")] = perf_stats(pd.Series(r_b), rf); c_rows[(kind, "+ 8 countries")] = perf_stats(pd.Series(r_c), rf)
        c_wts[kind] = pd.DataFrame(ws, index=COUNTRY_ASSETS).T * 100
        c_w[kind] = c_wts[kind].mean().round(1)
        c_ser[kind] = (pd.Series(r_c), pd.Series(r_b))
    t9c = c_wts["sharpe"].describe().T[["mean", "min", "max"]].round(1)    # monthly max-Sharpe weights
    t9c["months > 1%"] = (c_wts["sharpe"] > 1).sum()
    res["T9_oos_countries"] = pd.DataFrame(c_rows).T.round(3)
    res["T9b_oos_country_avg_weights"] = pd.DataFrame(c_w)
    res["T9c_oos_country_weight_range"] = t9c

    # Fig 5: cumulative return relative to the baseline, %, max Sharpe, 60-month look-back
    def rel(r, b):
        r, b = r.align(b, join="inner"); return 100 * ((1 + r).cumprod() / (1 + b).cumprod() - 1)
    gap = pd.DataFrame({f"10% {v}": rel(oos[(60, "sharpe", f"+ 10% {v}")], oos[(60, "sharpe", "Baseline")]) for v in VERSIONS})
    gap["8 countries (optimizer, from 2020-04)"] = rel(*c_ser["sharpe"])
    res["T9d_oos_cumulative_vs_baseline"] = gap.round(2)

    # crisis months: how the out-of-sample portfolios did in Question 2's stress months (Fin, Geo; past / current)
    flags = q2_data_prep.build_monthly(q2_data_prep.load_raw())[["Fin", "Geo", "Crisis", "Current"]]
    flags.index = flags.index.to_timestamp("M")
    regimes = {"Normal months": flags["Crisis"] == 0, "Financial stress (Fin)": flags["Fin"] == 1,
               "Geopolitical / trade stress (Geo)": flags["Geo"] == 1,
               "Any stress, past (before 2018)": (flags["Crisis"] == 1) & (flags["Current"] == 0),
               "Any stress, current (from 2018)": (flags["Crisis"] == 1) & (flags["Current"] == 1)}
    names = ["Baseline"] + [f"+ 10% {v}" for v in VERSIONS]
    rows = {}
    for lb in LOOKBACKS:
        for kind in ["sharpe", "minvar"]:
            P = pd.DataFrame({n: oos[(lb, kind, n)] for n in names})
            for g, mask in regimes.items():
                p = P[mask.reindex(P.index).fillna(False).astype(bool)]
                row = {"months": len(p), **{f"{n} %/month": p[n].mean() * 100 for n in names}}
                row.update({f"{n[2:]} − baseline (pp)": (p[n] - p["Baseline"]).mean() * 100 for n in names[1:]})
                row["Baseline worst month %"] = p["Baseline"].min() * 100
                row["+ 10% MSCI EM worst month %"] = p["+ 10% MSCI EM"].min() * 100
                rows[(f"{lb}m", kind, g)] = row
    t9e = pd.DataFrame(rows).T; t9e.index.names = ["look-back", "objective", "month type"]
    res["T9e_oos_crisis_months"] = t9e.round(3)
    with plt.rc_context({"axes.grid": False}):
        fig, ax = plt.subplots(figsize=(10, 3.8))
        for c, col in zip(gap.columns, [NAVY, GOLD, BLUE, RED]):
            gap[c].dropna().plot(ax=ax, color=col, lw=1.6 if "countries" in c else 2, label=c)
        ax.axhline(0, color="black", lw=0.8)
        ax.set(title="Fig 5. Out of sample: cumulative return relative to the stock-bond baseline (%, max Sharpe, 60-month look-back)", xlabel="")
        ax.legend(frameon=False, fontsize=8, ncol=2)
        fig.savefig(OUT_DIR / "fig5_oos_cumulative_gap.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # checks: first holding months and lengths
    assert oos[(60, "sharpe", "Baseline")].index[0] == pd.Timestamp("2006-01-31") and len(oos[(60, "sharpe", "Baseline")]) == 248
    assert oos[(120, "sharpe", "Baseline")].index[0] == pd.Timestamp("2011-01-31") and len(oos[(120, "sharpe", "Baseline")]) == 188
    assert c_ser["sharpe"][0].index[0] == pd.Timestamp("2020-04-30") and c_ser["sharpe"][0].index[-1] == pd.Timestamp(END)
    return res


# ---------------------------------------------------------------- 5. GARCH diagnostics using `arch`
def fit_garch_one(s, asset, frequency):
    x = pd.Series(s).dropna().astype(float) * 100
    base_specs = [
        ("AR(2)-GARCH-t", "GARCH", 1, 0, 1, 2, "t"),
        ("AR(2)-GJR-GARCH-t", "GARCH", 1, 1, 1, 2, "t"),
    ]
    # Targeted alternatives for the only weekly series whose squared-residual and ARCH-LM tests failed.
    if frequency == "Weekly" and asset == "USA_IT":
        specs = base_specs + [
            ("AR(2)-EGARCH-t", "EGARCH", 1, 1, 1, 2, "t"),
            ("AR(1)-GARCH-skewt", "GARCH", 1, 0, 1, 1, "skewt"),
            ("AR(1)-GJR-GARCH-skewt", "GARCH", 1, 1, 1, 1, "skewt"),
            ("AR(2)-GJR-GARCH-skewt", "GARCH", 1, 1, 1, 2, "skewt"),
            ("AR(1)-ARCH(10)-t", "ARCH", 10, 0, 0, 1, "t"),
            ("AR(2)-ARCH(10)-t", "ARCH", 10, 0, 0, 2, "t"),
            ("AR(1)-ARCH(10)-skewt", "ARCH", 10, 0, 0, 1, "skewt"),
        ]
    else:
        specs = base_specs

    candidates = []
    for name, vol, p, o, q, mean_lags, dist in specs:
        try:
            fit = arch_model(x, mean="AR", lags=mean_lags, vol=vol,
                             p=p, o=o, q=q, dist=dist, rescale=False).fit(
                                 disp="off", show_warning=False, options={"maxiter": 3000})
            z = fit.std_resid.dropna()
            lb = float(acorr_ljungbox(z, lags=[10], model_df=mean_lags, return_df=True).lb_pvalue.iloc[0])
            lb2 = float(acorr_ljungbox(z**2, lags=[10], return_df=True).lb_pvalue.iloc[0])
            arch_p = float(het_arch(z, nlags=10, ddof=1 + mean_lags)[1])
            passed = [lb >= 0.05, lb2 >= 0.05, arch_p >= 0.05]
            row = {"Asset": asset, "Candidate": name, "Distribution": dist,
                   "Mean Lags": mean_lags, "N": len(z), "AIC": fit.aic, "BIC": fit.bic,
                   "Convergence": fit.convergence_flag == 0,
                   "LB Residual p(10)": lb, "LB Squared p(10)": lb2,
                   "ARCH LM p(10)": arch_p, "Diagnostics Passed": sum(passed),
                   "All Diagnostics Pass": all(passed)}
            candidates.append((row, z, fit))
        except Exception as exc:
            candidates.append(({"Asset": asset, "Candidate": name, "Distribution": dist,
                                "Mean Lags": mean_lags, "Convergence": False,
                                "Diagnostics Passed": 0, "All Diagnostics Pass": False,
                                "Error": str(exc)}, None, None))

    valid = [v for v in candidates if v[2] is not None and v[0]["Convergence"]]
    if not valid:
        raise RuntimeError(f"No converged GARCH candidate for {frequency} {asset}")
    passing = [v for v in valid if v[0]["All Diagnostics Pass"]]
    pool = passing if passing else valid
    chosen = min(pool, key=lambda v: (v[0]["BIC"] if passing else -v[0]["Diagnostics Passed"], v[0]["BIC"]))
    row = dict(chosen[0])
    row["Selected"] = True
    row["Selection Note"] = ("Lowest BIC among converged models passing all three diagnostics"
                             if passing else "No candidate passed all diagnostics; selected the converged model passing the most tests, then lowest BIC")
    return chosen[1], row, [v[0] for v in candidates], chosen[2]


def fit_garch_panel(panel_, frequency):
    std = pd.DataFrame(index=panel_.index)
    selected, candidates, fits = [], [], {}
    for asset in panel_:
        z, row, rows, fit = fit_garch_one(panel_[asset], asset, frequency)
        selected.append(row); candidates.extend(rows); fits[asset] = fit
        std.loc[z.index, asset] = z
    return std, pd.DataFrame(selected).set_index("Asset"), pd.DataFrame(candidates), fits


# ---------------------------------------------------------------- 6. DCC-GARCH(1,1), cap sensitivity, rolling correlations
def dcc_path(a, b, z, qbar):
    q = qbar.copy(); rho = np.empty(len(z)); c = 1 - a - b
    for t in range(len(z)):
        if t:
            q = c*qbar + a*np.outer(z[t-1], z[t-1]) + b*q
        rho[t] = q[0, 1] / np.sqrt(max(q[0, 0]*q[1, 1], 1e-14))
    return np.clip(rho, -0.999999, 0.999999)


def fit_dcc_pair(zdf, label, cap=0.998):
    d = zdf.dropna(); z = d.to_numpy(float)
    if len(z) < 80:
        raise ValueError(f"{label}: insufficient paired residuals ({len(z)})")
    qbar = np.cov(z, rowvar=False); qbar = (qbar + qbar.T)/2 + np.eye(2)*1e-8

    # Smooth transformation guarantees a>0, b>0 and a+b<cap at every optimizer step.
    def decode(theta):
        a = cap * expit(theta[0])
        b = (cap - a) * expit(theta[1])
        return float(a), float(b)

    def encode(a0, b0):
        aa = np.clip(a0/cap, 1e-6, 1-1e-6)
        bb = np.clip(b0/max(cap-a0, 1e-8), 1e-6, 1-1e-6)
        return np.array([logit(aa), logit(bb)], dtype=float)

    def objective(theta):
        a, b = decode(theta)
        rho = dcc_path(a, b, z, qbar)
        det = np.maximum(1-rho*rho, 1e-12)
        quad = (z[:, 0]**2 + z[:, 1]**2 - 2*rho*z[:, 0]*z[:, 1]) / det
        return float(0.5*np.sum(np.log(det) + quad - z[:, 0]**2 - z[:, 1]**2))

    starts = [(0.03, 0.94), (0.05, 0.88), (0.10, 0.75)]
    fits = []
    for a0, b0 in starts:
        if a0 + b0 >= cap:
            continue
        res = minimize(objective, encode(a0, b0), method="L-BFGS-B",
                       bounds=[(-12, 12), (-12, 12)],
                       options={"maxiter": 3000, "ftol": 1e-12, "maxls": 50})
        a, b = decode(res.x)
        if np.isfinite(res.fun):
            fits.append((bool(res.success), float(res.fun), a, b, str(res.message),
                         float(np.linalg.norm(getattr(res, "jac", np.array([np.nan]))))))

    converged = [x for x in fits if x[0]]
    pool = converged if converged else fits
    if not pool:
        raise RuntimeError(f"DCC produced no finite solution for {label} (cap={cap})")
    ok, nll, a, b, message, grad_norm = min(pool, key=lambda x: x[1])
    distance = cap - (a+b)
    row = {"Pair": label, "Cap": cap, "a": a, "b": b, "a+b": a+b,
           "Distance to Cap": distance, "NLL": nll, "N": len(d),
           "Convergence": ok, "Near Cap": bool(distance <= 0.002),
           "Gradient Norm": grad_norm, "Status": message}
    return row, pd.Series(dcc_path(a, b, z, qbar), index=d.index, name=label)


def dcc_panel(std, pairs, cap=0.998):
    rows, paths = [], {}
    for label, cols in pairs.items():
        row, path = fit_dcc_pair(std[cols], label, cap)
        rows.append(row); paths[label] = path
    return pd.DataFrame(rows).set_index("Pair"), pd.DataFrame(paths)


# ---------------------------------------------------------------- 1. data (Module A's monthly panel, q1_data)
def monthly_data():
    """B's monthly simple returns: S&P 500 and U.S. Aggregate, A's EM, EM ex-IT and countries, 3M T-bill (RF);
    and A's monthly log returns for the monthly GARCH / DCC and rolling correlations."""
    p = panel()
    monthly = pd.concat([p["us"], p["ret"][["EM", "EM_exIT", *COUNTRIES]], p["rf"].rename("RF")],
                        axis=1).loc[START:END].sort_index()
    monthly_log = p["lret"].loc[START:END].copy()
    return monthly, monthly_log


def _savefig(fig, name):
    fig.tight_layout(); fig.savefig(OUT_DIR / name, dpi=220); plt.close(fig)


def run():
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)                       # no stale files from earlier B versions
    OUT_DIR.mkdir(parents=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.18, "figure.figsize": (10, 5)})
    monthly, monthly_log = monthly_data()
    rf = monthly["RF"].rename("rf")
    coverage = pd.DataFrame({c: {"First": s.first_valid_index(), "Last": s.last_valid_index(), "N": int(s.notna().sum())}
                             for c, s in monthly.items()}).T


    # ---------------------------------------------------------------- 3-4. out of sample: EM versions and the eight countries
    oos = out_of_sample(rf)

    # ---------------------------------------------------------------- 5. GARCH: weekly (daily levels -> Friday, weeks 2001-01 to 2026-08) and monthly (A's log returns)
    weekly_log_ = weekly_log()
    monthly_garch_log = monthly_log[[c for c in ["EM", "EM_exIT", "EM_exTWKR", "USA", "USA_IT"] if c in monthly_log]].copy()
    weekly_std, weekly_diag, weekly_candidates, weekly_fits = fit_garch_panel(weekly_log_, "Weekly")
    monthly_std, monthly_diag, monthly_candidates, monthly_fits = fit_garch_panel(monthly_garch_log, "Monthly")

    # ---------------------------------------------------------------- 6. DCC
    weekly_pairs = {"EM vs USA": ["EM", "USA"], "EM vs USA IT": ["EM", "USA_IT"],
                    "EM Small Cap vs USA": ["EM Small Cap Price", "USA"],
                    "EM Small Cap vs USA IT": ["EM Small Cap Price", "USA_IT"]}
    monthly_pairs = {"EM vs USA": ["EM", "USA"], "EM ex-IT vs USA": ["EM_exIT", "USA"],
                     "EM ex-TWKR vs USA": ["EM_exTWKR", "USA"], "EM vs USA IT": ["EM", "USA_IT"],
                     "EM ex-IT vs USA IT": ["EM_exIT", "USA_IT"],
                     "EM ex-TWKR vs USA IT": ["EM_exTWKR", "USA_IT"]}
    weekly_dcc_params, weekly_dcc = dcc_panel(weekly_std, weekly_pairs, 0.998)
    monthly_dcc_params, monthly_dcc = dcc_panel(monthly_std, monthly_pairs, 0.998)
    cap_sensitivity = pd.concat([dcc_panel(weekly_std, weekly_pairs, c)[0].reset_index()
                                 for c in [0.995, 0.998, 0.999]], ignore_index=True)

    roll_rows = []
    for win in [36, 60]:
        for benchmark in ["USA", "USA_IT"]:
            broad = monthly_log["EM"].rolling(win).corr(monthly_log[benchmark])
            for alternative in ["EM_exIT", "EM_exTWKR"]:
                alt = monthly_log[alternative].rolling(win).corr(monthly_log[benchmark])
                roll_rows.append(pd.DataFrame({"Window": win, "Benchmark": benchmark,
                                               "Alternative": alternative, "Broad EM Corr": broad,
                                               "Alternative Corr": alt, "Gap": alt-broad}))
    rolling_corr = pd.concat(roll_rows).reset_index(names="Date")

    fig, ax = plt.subplots(figsize=(12, 4.8))
    for name, g in rolling_corr[(rolling_corr.Window == 60) & (rolling_corr.Benchmark == "USA")].groupby("Alternative"):
        ax.plot(g.Date, g.Gap, label=f"{name} minus Broad EM")
    ax.axhline(0, color="black", lw=.8)
    ax.set(title="60-month rolling correlation gap vs U.S. market", xlabel="Date", ylabel="Correlation gap")
    ax.legend(frameon=False); _savefig(fig, "B_09_Rolling_Correlation_Gaps.png")
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for c in weekly_dcc:
        ax.plot(weekly_dcc.index, weekly_dcc[c], lw=1, label=c)
    ax.set(title="Weekly DCC-GARCH conditional correlations", xlabel="Date", ylabel="Conditional correlation")
    ax.legend(frameon=False, ncol=2, fontsize=8); _savefig(fig, "B_07_Weekly_DCC.png")
    for benchmark, cols in [("USA", ["EM vs USA", "EM ex-IT vs USA", "EM ex-TWKR vs USA"]),
                            ("USA IT", ["EM vs USA IT", "EM ex-IT vs USA IT", "EM ex-TWKR vs USA IT"])]:
        fig, ax = plt.subplots(figsize=(12, 4.8))
        for c in cols:
            ax.plot(monthly_dcc.index, monthly_dcc[c], lw=1.1, label=c)
        ax.set(title=f"Monthly DCC-GARCH vs {benchmark}", xlabel="Date", ylabel="Conditional correlation")
        ax.legend(frameon=False, fontsize=8)
        _savefig(fig, f"B_08_Monthly_DCC_{benchmark.replace(' ', '_')}.png")


    # ---------------------------------------------------------------- 7. export results
    readme = pd.DataFrame({
        "Item": ["Return convention", "Out-of-sample weights", "Out-of-sample strategies", "Country OOS",
                 "Out-of-sample performance", "GARCH / DCC", "A3 overlap"],
        "Definition": [
            "Monthly simple returns; arithmetic mean and covariance annualized by 12; monthly 3M T-bill mean annualized by 12",
            "Each month t, A3's optimizer on months t-60...t-1 (or t-120...t-1), weights held in month t only; first holding month 2006-01 (60) / 2011-01 (120)",
            "Baseline S&P 500 + US Agg; + MSCI EM, EM ex-IT or EM IT free (SLSQP) or fixed at 10% / 20% (451-point grid); Maximum Sharpe and Minimum Variance",
            "S&P 500 + US Agg + eight countries jointly optimized; 60-month training; April 2020–August 2026 (77 months)",
            "Geometric annual return, sigma x sqrt 12, Sharpe = mean excess return / sigma x sqrt 12, max drawdown; by block, before / after the October 2009 break and in total; transaction costs ignored (T7-T9d). T9e: average monthly return in Question 2's stress months",
            "Univariate GARCH diagnostics; weekly/monthly DCC using transformed parameters; persistence-cap sensitivity; 36/60-month rolling correlation gaps",
            "A3's in-sample tables, figures, and window-by-window optimization outputs are not rerun or exported in B",
        ],
    })
    sheets = {
        "README": readme, "Coverage": coverage.reset_index().rename(columns={"index": "Asset"}),
        "Weekly_GARCH": weekly_diag.reset_index(), "Weekly_GARCH_Candidates": weekly_candidates,
        "Monthly_GARCH": monthly_diag.reset_index(), "Monthly_GARCH_Candidates": monthly_candidates,
        "Weekly_DCC_Params": weekly_dcc_params.reset_index(), "Weekly_DCC_Cap_Sensitivity": cap_sensitivity,
        "Monthly_DCC_Params": monthly_dcc_params.reset_index(), "Rolling_Correlations": rolling_corr,
    }
    with pd.ExcelWriter(OUT_DIR / "B_Module_Results.xlsx", engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name[:31], index=False)
            ws = writer.sheets[name[:31]]; ws.freeze_panes = "A2"; ws.auto_filter.ref = ws.dimensions
        for name, frame in oos.items():                   # out-of-sample tables (with their row labels)
            frame.to_excel(writer, sheet_name=name[:31])
    csv_outputs = {"Weekly_DCC_Full": weekly_dcc, "Monthly_DCC_Full": monthly_dcc, "Rolling_Correlations": rolling_corr}
    for name, frame in csv_outputs.items():
        frame.to_csv(OUT_DIR / f"{name}.csv", index=False if "Date" in frame.columns else True)

    return {"coverage": coverage, **oos,
            "weekly_garch": weekly_diag, "monthly_garch": monthly_diag,
            "weekly_dcc_params": weekly_dcc_params, "monthly_dcc_params": monthly_dcc_params,
            "cap_sensitivity": cap_sensitivity, "rolling_corr": rolling_corr}
