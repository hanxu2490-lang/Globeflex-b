"""Module A3: mean-variance optimization with EM (Question 1).

Does adding EM improve a U.S. stock-bond portfolio, does that depend on tech, and which EM countries
would an optimizer choose?

| Step | Question | Assets | Sample, windows | Output |
|---|---|---|---|---|
| 1 | What is the baseline? | S&P 500 + U.S. Aggregate | 2001-01...2026-08; rolling 5-year (21) and 10-year (16) | T1-T2 |
| 2 | Does adding MSCI EM help, at different times and amounts? | + MSCI EM fixed at 0%, 10%, ..., 100% | same | Fig 1-2, T3-T4 |
| 3 | Is it about tech? | same with EM ex-IT (EM without tech) and EM IT (EM tech only) | same | Fig 1-2b, T3-T4b |
| 4 | Which EM countries would the optimizer choose? | S&P 500 + U.S. Aggregate + 8 countries, weights free | 2015-04...2026-08; rolling 5-year (7) | Fig 3-4, T5-T6 |
| 5 | Did EM's value come from its return or from low correlation? | Sharpe gain of 10% EM split into diversification only (EM given the S&P 500's mean return) and return effect | five-year blocks; before / after Module C's break | T15 |
| 8 | Where do EM's returns come from? (exhibit) | TSMC ADR vs MSCI Taiwan, MSCI EM and a 60/40 portfolio | 2006-09...2026-08 (20 years) | Fig 8, T14 |

The out-of-sample tests (60- and 120-month look-backs, held one month) and DCC-GARCH are in Module B.

S&P 500 total return (SPXT), Bloomberg U.S. Aggregate total return (LBUSTRUU), MSCI net USD indices.
Monthly simple returns; mean and covariance annualized (x 12, arithmetic). Risk-free rate = average 3-month
T-bill in the window. Long-only, weights sum to 1. Rolling windows move one year at a time; every window ends
in August. Steps 2-3: EM is fixed at x; the optimizer chooses the split of the remaining 1 - x between the
S&P 500 and U.S. Aggregate on a 2,001-point grid; the max-Sharpe and min-variance portfolios are reported.
EM ex-IT = (r_EM - w r_EM IT) / (1 - w), w = last month's IT share of MSCI EM. EM IT is an analytical
comparison (no liquid fund tracks it): it shows where EM's return comes from, not an investable choice.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mtick  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from . import config as C  # noqa: E402
from .q1_data import BLOCKS, BLUE, BREAK, COUNTRIES, END, GOLD, GREY, NAVY, RED, panel  # noqa: E402

START, START_C = "2001-01", "2015-04"          # steps 1-3 / step 4 (first month with returns for all 8 countries)
WINDOWS_Y = [5, 10]                            # rolling window lengths (years), steps 1-3
EM_STEPS = np.round(np.arange(0, 1.01, 0.10), 2)
GRID = 2001                                    # grid points for the S&P 500 / U.S. Agg split
US, VERSIONS = ["S&P 500", "US Agg"], ["MSCI EM", "EM ex-IT", "EM IT"]
ASSETS = US + COUNTRIES
PALETTE = dict(zip(ASSETS, [NAVY, "#B9C2D0", GOLD, BLUE, RED, "#E67E22", "#27AE60", "#8E44AD", "#16A085", "#7F8C8D"]))
OUT = C.OUT_DIR / "q1" / "module_A3"


def _save(name, dpi=150, tight=True):
    OUT.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT / name, dpi=dpi, bbox_inches="tight" if tight else None); plt.close("all")


def data():
    """A3's return panel (Module A's monthly panel): S&P 500, U.S. Agg, the three EM versions, MSCI USA and the
    8 countries; and the risk-free rate."""
    p = panel()
    em = p["ret"][["EM", "EM_IT", "EM_exIT", "USA", *COUNTRIES]].rename(
        columns={"EM": "MSCI EM", "EM_IT": "EM IT", "EM_exIT": "EM ex-IT"})
    return pd.concat([p["us"], em], axis=1).loc[START:END], p["rf"]


def windows(start, years):
    """Rolling windows of `years` years, one ending each August: {label: (first month, last month)}."""
    first_end = pd.Timestamp(start) + pd.DateOffset(years=years)
    first_end = pd.Timestamp(f"{first_end.year if first_end.month <= 8 else first_end.year + 1}-08-31")
    ends = pd.date_range(first_end, pd.Period(END, "M").end_time.normalize(), freq="12ME")
    return {f"{(e - pd.DateOffset(months=12 * years - 1)):%Y-%m}…{e:%Y-%m}":
            ((e - pd.DateOffset(months=12 * years - 1)).strftime("%Y-%m"), e.strftime("%Y-%m")) for e in ends}


def solve(mu, S, r_f, kind="sharpe"):
    """General optimizer (SLSQP) for step 4: max Sharpe or min variance, long-only, weights sum to 1."""
    n = len(mu)
    f = (lambda w: -(w @ mu - r_f) / np.sqrt(w @ S @ w)) if kind == "sharpe" else (lambda w: w @ S @ w)
    res = minimize(f, np.full(n, 1 / n), method="SLSQP", bounds=[(0, 1)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], options={"ftol": 1e-12, "maxiter": 1000})
    return res.x


def run():
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    ret, rf = data()
    results = {}
    WIN = {y: windows(START, y) for y in WINDOWS_Y}
    WIN_C = windows(START_C, 5)
    results["T0_coverage"] = pd.DataFrame({"first month": ret.apply(lambda s: s.first_valid_index().strftime("%Y-%m")),
                                           "months": ret.count()})

    def inputs(assets, a, z):
        r = ret.loc[a:z, assets].dropna()
        return r.mean().values * 12, r.cov().values * 12, rf.loc[a:z].mean() * 12

    def fixed_em(version, x, a, z):
        """EM fixed at x; the S&P 500 share s runs over [0, 1 - x] on a fine grid (U.S. Agg = 1 - x - s)."""
        mu, S, r_f = inputs(US + [version], a, z)
        s = np.linspace(0, 1 - x, GRID if x < 1 else 1)
        W = np.column_stack([s, 1 - x - s, np.full_like(s, x)])
        pr, pv = W @ mu, np.sqrt(np.einsum("ij,jk,ik->i", W, S, W))
        return pd.DataFrame({"spx": s, "agg": 1 - x - s, "ret": pr, "vol": pv, "sharpe": (pr - r_f) / pv})

    def summarize(df):
        i, j = df["sharpe"].idxmax(), df["vol"].idxmin()
        return {"max-Sharpe Sharpe": df.loc[i, "sharpe"], "max-Sharpe return %": df.loc[i, "ret"] * 100, "max-Sharpe vol %": df.loc[i, "vol"] * 100,
                "max-Sharpe S&P 500 %": df.loc[i, "spx"] * 100, "max-Sharpe US Agg %": df.loc[i, "agg"] * 100,
                "min-var vol %": df.loc[j, "vol"] * 100, "min-var return %": df.loc[j, "ret"] * 100}

    def efficient(df):
        return df[df["ret"] >= df.loc[df["vol"].idxmin(), "ret"]].sort_values("vol")

    # ---------------------------------------------------------------- step 1: inputs and baseline
    def describe(a, z):
        r = ret.loc[a:z, US + VERSIONS]
        return pd.DataFrame({"return %": r.mean() * 1200, "vol %": r.std() * np.sqrt(12) * 100, "corr S&P 500": r.corrwith(r["S&P 500"])})
    results["T1_inputs"] = pd.concat({(f"{y}y", w): describe(a, z) for y in WINDOWS_Y for w, (a, z) in WIN[y].items()}).round(2)
    results["T2_baseline"] = pd.DataFrame({(f"{y}y", w): summarize(fixed_em("MSCI EM", 0.0, a, z))
                                           for y in WINDOWS_Y for w, (a, z) in WIN[y].items()}).T.round(2)

    # ---------------------------------------------------------------- steps 2-3: EM fixed at 0%, 10%, ..., 100%
    rows = [{"window length": f"{y}y", "window": w, "version": v, "EM %": int(round(x * 100)), **summarize(fixed_em(v, x, a, z))}
            for y in WINDOWS_Y for w, (a, z) in WIN[y].items() for v in VERSIONS for x in EM_STEPS]
    t3 = pd.DataFrame(rows).set_index(["window length", "window", "version", "EM %"])
    base = t3.xs(0, level="EM %")
    t3["Sharpe gain"] = t3["max-Sharpe Sharpe"] - base["max-Sharpe Sharpe"].reindex(t3.index.droplevel("EM %")).values
    t3["min-var vol change"] = t3["min-var vol %"] - base["min-var vol %"].reindex(t3.index.droplevel("EM %")).values
    t3 = t3.round(3)

    def best(g):
        g = g.droplevel([0, 1, 2])
        return pd.Series({"best EM % (Sharpe)": g["max-Sharpe Sharpe"].idxmax(), "Sharpe gain at best": g["Sharpe gain"].max(),
                          "Sharpe gain at 10%": g.loc[10, "Sharpe gain"],
                          "best EM % (min var)": g["min-var vol %"].idxmin(), "vol change at best (pp)": g["min-var vol change"].min(),
                          "vol change at 10% (pp)": g.loc[10, "min-var vol change"]})
    results["T3_fixed_EM_all"] = t3
    results["T4_best_share"] = t3.groupby(level=["window length", "window", "version"], sort=False).apply(best).round(3)

    # T4b: EM's beta and correlation on MSCI USA in each 5-year window (log returns), same windows as steps 2-3
    lr = np.log1p(ret[VERSIONS + ["USA"]])

    def link(a, z):
        d = lr.loc[a:z]; out = {}
        for v in VERSIONS:
            out[(v, "beta on USA")] = d[v].cov(d["USA"]) / d["USA"].var(); out[(v, "corr with USA")] = d[v].corr(d["USA"])
        return pd.Series(out)
    results["T4b_beta_by_window"] = pd.DataFrame({w: link(a, z) for w, (a, z) in WIN[5].items()}).T.round(3)

    # Fig 1: efficient frontiers, every window; one curve per EM share (light = 0%, dark = 100%); dots = max Sharpe
    cmap = plt.get_cmap("viridis")
    for y in WINDOWS_Y:
        wins = list(WIN[y]); n = len(wins); cols = 4; rws = int(np.ceil(n / cols))
        for v in VERSIONS:
            fig, axes = plt.subplots(rws, cols, figsize=(16, 3.2 * rws), sharex=True, sharey=True)
            for ax, w in zip(axes.flat, wins):
                a, z = WIN[y][w]
                for k, x in enumerate(EM_STEPS):
                    df = fixed_em(v, x, a, z); e = efficient(df); col = cmap(k / (len(EM_STEPS) - 1))
                    ax.plot(e["vol"] * 100, e["ret"] * 100, color=col, lw=1.2)
                    i = df["sharpe"].idxmax(); ax.scatter(df.loc[i, "vol"] * 100, df.loc[i, "ret"] * 100, color=col, s=10, zorder=3)
                ax.set_title(w, fontsize=9)
            for ax in axes.flat[n:]:
                ax.axis("off")
            fig.suptitle(f"Fig 1. Efficient frontiers with {v} fixed at 0–100% ({y}-year windows)  ·  x = volatility %, y = return %", y=1.0)
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 100)); fig.colorbar(sm, ax=axes, fraction=0.015, label="EM share %")
            _save(f'fig1_frontiers_{v.replace(" ", "_")}_{y}y.png')

    # Fig 2: Sharpe gain by EM share over time; Fig 2b: the three EM versions at 10%, 5-year windows
    for y in WINDOWS_Y:
        fig, axes = plt.subplots(1, len(VERSIONS), figsize=(7 * len(VERSIONS), 4), sharey=True)
        for ax, v in zip(axes, VERSIONS):
            g = t3.xs((f"{y}y", v), level=["window length", "version"])["Sharpe gain"].unstack("EM %")
            for k, x in enumerate(EM_STEPS[1:]):
                ax.plot(range(len(g)), g[int(round(x * 100))], color=cmap((k + 1) / (len(EM_STEPS) - 1)), lw=1.4, label=f"{int(round(x * 100))}%")
            ax.axhline(0, color="black", lw=0.8); ax.set_xticks(range(len(g))); ax.set_xticklabels([w[-7:] for w in g.index], rotation=90, fontsize=7)
            ax.set_title(f"{v}: Sharpe gain vs. no EM ({y}-year windows, by window end)")
        axes[-1].legend(frameon=False, fontsize=7, ncol=2)
        _save(f"fig2_sharpe_gain_{y}y.png")

    g10 = t3.xs(("5y", 10), level=["window length", "EM %"])["Sharpe gain"].unstack("version")[VERSIONS]
    g10.index = [w[-7:-3] for w in g10.index]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for v, col in zip(VERSIONS, [NAVY, GOLD, BLUE]):
        ax.plot(g10.index, g10[v], color=col, lw=2, label=v)
    ax.axhline(0, color="black", lw=0.8); ax.set_xticks(g10.index[::2])
    ax.set(title="Fig 2b. Sharpe gain from holding 10% EM, by version (5-year windows, by window end)", ylabel="Sharpe gain vs. no EM")
    ax.legend(frameon=False, ncol=3)
    _save("fig2b_sharpe_gain_10pct_versions.png")

    # ---------------------------------------------------------------- step 4: countries
    WIN4 = {**WIN_C, f"{START_C}…{END} (full)": (START_C, END)}
    rows, wts = {}, {}
    for w, (a, z) in WIN4.items():
        mu_b, S_b, r_f = inputs(US, a, z); mu_e, S_e, _ = inputs(ASSETS, a, z)
        wb, we, ve = solve(mu_b, S_b, r_f), solve(mu_e, S_e, r_f), solve(mu_e, S_e, r_f, "minvar")
        vb = solve(mu_b, S_b, r_f, "minvar")
        sh = lambda w_, m, S: (w_ @ m - r_f) / np.sqrt(w_ @ S @ w_)
        rows[w] = {"Sharpe baseline": sh(wb, mu_b, S_b), "Sharpe with countries": sh(we, mu_e, S_e), "Sharpe gain": sh(we, mu_e, S_e) - sh(wb, mu_b, S_b),
                   "EM total, max Sharpe %": we[2:].sum() * 100, "EM total, min var %": ve[2:].sum() * 100,
                   "min-var vol baseline %": np.sqrt(vb @ S_b @ vb) * 100, "min-var vol with countries %": np.sqrt(ve @ S_e @ ve) * 100}
        wts[("max Sharpe", w)] = pd.Series(we, ASSETS) * 100; wts[("min variance", w)] = pd.Series(ve, ASSETS) * 100
    t5w = pd.DataFrame(wts).T.round(1)
    results["T5_countries_summary"] = pd.DataFrame(rows).T.round(3)
    results["T5b_countries_weights"] = t5w
    results["T6_country_corr_SP500"] = pd.DataFrame({w: ret.loc[a:z, ASSETS].corrwith(ret.loc[a:z, "S&P 500"]) for w, (a, z) in WIN4.items()}).T.round(2)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), sharey=True)
    for ax, k in zip(axes, ["max Sharpe", "min variance"]):
        t5w.loc[k].plot.bar(stacked=True, ax=ax, color=[PALETTE[c] for c in ASSETS], width=0.75, legend=False)
        ax.set(title=f"Fig 3. Weights, {k} (%)", xlabel="", ylim=(0, 100)); ax.tick_params(axis="x", rotation=60)
    axes[1].legend(ASSETS, frameon=False, fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
    _save("fig3_country_weights.png")

    fig, axes = plt.subplots(2, 4, figsize=(16, 6.5), sharex=True, sharey=True)
    for ax, (w, (a, z)) in zip(axes.flat, WIN4.items()):
        for assets, col, lab in [(US, GREY, "S&P 500 + US Agg"), (ASSETS, GOLD, "+ 8 EM countries")]:
            mu, S, _ = inputs(assets, a, z); lo, hi = solve(mu, S, 0, "minvar") @ mu, mu.max(); pts = []
            for t in np.linspace(lo, hi, 30):
                res = minimize(lambda w_: w_ @ S @ w_, np.full(len(mu), 1 / len(mu)), method="SLSQP", bounds=[(0, 1)] * len(mu),
                               constraints=[{"type": "eq", "fun": lambda w_: w_.sum() - 1}, {"type": "eq", "fun": lambda w_, t=t: w_ @ mu - t}])
                pts.append((np.sqrt(res.x @ S @ res.x) * 100, t * 100))
            ax.plot(*zip(*pts), color=col, lw=1.6, label=lab)
        ax.set_title(w, fontsize=9)
    axes.flat[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Fig 4. Efficient frontier with and without the 8 EM countries (x = volatility %, y = return %)")
    _save("fig4_country_frontiers.png")

    # ---------------------------------------------------------------- bridge: return or correlation? (five-year blocks)
    # Sharpe gain from holding 10% EM (max Sharpe, split of the rest optimized), split into two parts:
    #   diversification only = the gain if EM had earned the S&P 500's mean return, keeping its own volatility and correlation
    #   return effect        = actual gain - diversification only, i.e. what EM's extra (or lower) return added
    def gain10(v, a, z, same_return=False):
        mu, S, r_f = inputs(US + [v], a, z)
        if same_return:
            mu = mu.copy(); mu[2] = mu[0]
        def best(x):
            s = np.linspace(0, 1 - x, GRID); W = np.column_stack([s, 1 - x - s, np.full_like(s, x)])
            return np.max((W @ mu - r_f) / np.sqrt(np.einsum("ij,jk,ik->i", W, S, W)))
        return best(0.10) - best(0.0)

    after = (pd.Period(BREAK, "M") + 1).strftime("%Y-%m")
    periods = {**BLOCKS, f"Before break ({START}…{BREAK})": (START, BREAK), f"After break ({after}…{END})": (after, END)}
    rows = {}
    for k, (a, z) in periods.items():
        r = ret.loc[a:z]
        for v in VERSIONS:
            actual, div = gain10(v, a, z), gain10(v, a, z, same_return=True)
            rows[(k, v)] = {"EM return %": r[v].mean() * 1200, "S&P 500 return %": r["S&P 500"].mean() * 1200,
                            "return gap (pp)": (r[v].mean() - r["S&P 500"].mean()) * 1200,
                            "corr with S&P 500": r[v].corr(r["S&P 500"]), "beta on S&P 500": r[v].cov(r["S&P 500"]) / r["S&P 500"].var(),
                            "EM vol %": r[v].std() * np.sqrt(12) * 100,
                            "Sharpe gain at 10%": actual, "of which: diversification only": div, "of which: return effect": actual - div}
    t15 = pd.DataFrame(rows).T; t15.index.names = ["period", "version"]
    results["T15_gain_return_vs_correlation"] = t15.round(3)

    # ---------------------------------------------------------------- step 8: TSMC exhibit
    # Growth of $100, 2006-09...2026-08 (240 months). TSMC = NYSE ADR, Yahoo Finance monthly Adj Close (dividends
    # reinvested); Yahoo labels each month's close by the first day of the month, moved here to month-end.
    # 60/40 = 60% S&P 500 + 40% U.S. Aggregate, rebalanced monthly; MSCI Taiwan and MSCI EM as in steps 1-4.
    tsm = pd.read_csv(C.DATA_DIR / "TSM_monthly.csv", parse_dates=["Date"]).set_index("Date")["Adj Close"]
    tsm.index = tsm.index.to_period("M").to_timestamp("M")
    r8 = pd.DataFrame({"TSMC (ADR)": tsm.pct_change(), "MSCI Taiwan": ret["Taiwan"], "MSCI EM": ret["MSCI EM"],
                       "60/40": 0.6 * ret["S&P 500"] + 0.4 * ret["US Agg"], "S&P 500": ret["S&P 500"]}).loc["2006-09":END]
    C8 = ["TSMC (ADR)", "MSCI Taiwan", "MSCI EM", "60/40"]
    assert len(r8) == 240 and r8[C8].notna().all().all(), "expected 240 complete months"
    g8 = 100 * (1 + r8[C8]).cumprod()
    g8.loc[pd.Timestamp("2006-08-31")] = 100; g8 = g8.sort_index()
    r5 = r8.loc["2021-09":]
    results["T14_tsmc_exhibit"] = pd.DataFrame({
        "growth of $100": g8.iloc[-1], "CAGR %": ((g8.iloc[-1] / 100) ** (12 / len(r8)) - 1) * 100,
        "vol %": r8[C8].std() * np.sqrt(12) * 100, "max drawdown %": (g8 / g8.cummax() - 1).min() * 100,
        "corr S&P 500": r8[C8].corrwith(r8["S&P 500"]), "corr TSMC": r8[C8].corrwith(r8["TSMC (ADR)"]),
        "CAGR % 2021-09…2026-08": ((1 + r5[C8]).prod() ** (12 / len(r5)) - 1) * 100}).round(2)

    style = {"TSMC (ADR)": (RED, 2.2), "MSCI Taiwan": (GOLD, 1.8), "MSCI EM": (BLUE, 1.8), "60/40": (NAVY, 1.8)}
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for c in C8:
        col, lw = style[c]
        ax.plot(g8.index, g8[c], color=col, lw=lw)
        ax.annotate(f"{c}  ${g8[c].iloc[-1]:,.0f}", (g8.index[-1], g8[c].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=col, fontsize=10, fontweight="bold")
    ax.set_yscale("log"); ax.set_yticks([50, 100, 200, 500, 1000, 2000, 5000])
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"${v:,.0f}")); ax.yaxis.set_minor_formatter(mtick.NullFormatter())
    ax.set_xlim(g8.index[0], g8.index[-1] + pd.DateOffset(months=1)); ax.grid(axis="y", color="#E3E6EB", lw=0.8)
    ax.set_title("Fig 8. Growth of $100, September 2006 to August 2026 (U.S. dollars, log scale)", loc="left", fontsize=12)
    fig.text(0.01, 0.005, "TSMC: NYSE ADR, dividends reinvested (Yahoo Finance). 60/40: S&P 500 and Bloomberg U.S. Aggregate, "
             "rebalanced monthly. MSCI indices from Bloomberg. Authors’ calculations.", fontsize=8, color="#5B6475")
    fig.subplots_adjust(right=0.80, bottom=0.10)
    _save("fig8_tsmc_exhibit.png", dpi=200, tight=False)

    # ---------------------------------------------------------------- save
    OUT.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUT / "module_A3_optimizer_results.xlsx") as xl:
        pd.DataFrame({"setting": {
            "steps 1-3": f"{START}…{END}; rolling {WINDOWS_Y} years, one window ending each August; MSCI EM, EM ex-IT and EM IT fixed 0–100% "
                         "in 10% steps; S&P 500 / U.S. Agg split chosen by grid search",
            "step 4": f"{START_C}…{END}; rolling 5 years; S&P 500, U.S. Agg and 8 countries, weights free (SLSQP)",
            "T15": "Sharpe gain from 10% EM by five-year block and before / after Module C's break; diversification only = gain if EM had "
                   "the S&P 500's mean return with its own volatility and correlation; return effect = actual gain - diversification only",
            "step 8": "2006-09…2026-08; TSMC ADR (Yahoo Adj Close, dividends reinvested), MSCI Taiwan, MSCI EM, "
                      "60/40 = 0.6 S&P 500 + 0.4 U.S. Agg rebalanced monthly",
            "returns": "monthly simple returns; mean and covariance annualized x12",
            "risk-free": "average 3-month T-bill in window", "constraints": "long-only, weights sum to 1",
            "out of sample, DCC": "Module B"}}).to_excel(xl, sheet_name="README")
        for name, df in results.items():
            df.to_excel(xl, sheet_name=name[:31])
    return results
