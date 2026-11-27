"""Run the full GlobeFlex B analysis and write output/results_summary.md.

Question 1 (Modules A, A3, A tests, B, C) -> Question 2 (crisis regression, event study) -> summary.

Usage:  python run_all.py            full run (Module C's Monte Carlo and bootstraps take a while)
        python run_all.py --fast     fewer Monte Carlo / bootstrap draws in Module C, for testing only
"""
import sys
import time
import warnings

import pandas as pd

from analysis import config as C
from analysis import q2_data_prep, q2_robustness, q2_step3_crisis, report_q2
from analysis import q1_data, q1_module_a, q1_module_a3, q1_module_a_tests, q1_module_b, q1_module_c
from analysis import utils as U


def describe_data(raw, m, daily):
    U.save_table(m, "data_monthly_panel")
    rows = {"monthly returns (Question 2)": (m.index[0], m.index[-1], len(m)),
            "daily returns (event study)": (daily.index[0].date(), daily.index[-1].date(), len(daily))}
    tab = pd.DataFrame(rows, index=["first", "last", "observations"]).T
    tab["note"] = ["", f"sample end {raw['END_DATE'].date()}"]
    U.save_table(tab, "data_samples")
    return tab


def int_rows(df, rows):
    """Show count rows (N, months, weeks) as whole numbers."""
    df = df.astype(object)
    for r in rows:
        if r in df.index:
            df.loc[r] = [v if v != v else str(int(v)) for v in df.loc[r]]
    return df


def evidence(qa, qat, qa3, qb, rc, r3):
    """Each main conclusion with the table it rests on and the key numbers (all read from the results, none typed in)."""
    t4, p1, t15, t7 = qa["T4_link_by_block"], qat["P1_main_tests"], qa3["T15_gain_return_vs_correlation"], qb["T7_oos_performance"]
    h1, brk, sh = rc["C2_primary"].loc["H1-USA"], rc["C1_breaks"].loc[("EM", "USA")], rc["C4c_sharpe_blocks"].loc[("EM", "2001–05")]
    tot = t7.xs("Total", level="period")["Sharpe"]
    t9, t9e, pl = qb["T9_oos_countries"]["Sharpe"], qb["T9e_oos_crisis_months"], r3["placebo"]
    dxy = r3["coefs"]["EM - World, with X"]
    f = lambda x, d=2: f"{x:.{d}f}"
    rows = [
        ("EM's link to the U.S. weakened, not strengthened", "A T4; C C2",
         f"corr with USA {f(t4[('USA', '2001–05', 'corr')]['EM'])} → {f(t4[('USA', '2021–26', 'corr')]['EM'])}; "
         f"beta {f(t4[('USA', '2001–05', 'beta')]['EM'])} → {f(t4[('USA', '2021–26', 'beta')]['EM'])}; "
         f"EM ex-IT beta {f(h1['β first'])} → {f(h1['β last'])}", f"Holm p = {f(h1['p Holm'], 3)}"),
        ("One change, after the global financial crisis", "C C1", f"break {brk['dates']}, 90% CI {brk['90% CI']}",
         f"sup-F {brk['sup-F stats']}; BIC {brk['BIC']}, LWZ {brk['LWZ']} breaks"),
        ("The remaining link to U.S. tech runs through Taiwan and Korea", "A tests P1",
         f"removing Taiwan + Korea lowers corr with US tech by {f(p1.loc['T1', 'estimate'])} in 2021–26", f"Holm p = {f(p1.loc['T1', 'p Holm'], 3)}"),
        ("EM's early portfolio value came from its return, not low correlation", "A3 T15; C C4c",
         f"2001–05 Sharpe gain at 10% {f(t15.loc[('2001–05', 'MSCI EM'), 'Sharpe gain at 10%'])}: diversification only "
         f"{f(t15.loc[('2001–05', 'MSCI EM'), 'of which: diversification only'])}, return effect {f(t15.loc[('2001–05', 'MSCI EM'), 'of which: return effect'])}",
         f"GRS p = {f(sh['GRS p'], 3)}, Holm p (10%) = {f(sh['Holm p 10%'], 3)}"),
        ("Lower correlation now helps a little, but lower returns outweigh it", "A3 T15",
         f"2021–26 EM ex-IT: diversification only {f(t15.loc[('2021–26', 'EM ex-IT'), 'of which: diversification only'], 3)}, "
         f"return effect {f(t15.loc[('2021–26', 'EM ex-IT'), 'of which: return effect'], 3)}, return gap {f(t15.loc[('2021–26', 'EM ex-IT'), 'return gap (pp)'], 1)} pp",
         "descriptive"),
        ("Out of sample, a 10% EM allocation is fragile; only EM IT beats the baseline with both look-backs", "B T7",
         f"Sharpe 60m {f(tot[('60m', 'sharpe', 'Baseline')])} → {f(tot[('60m', 'sharpe', '+ 10% MSCI EM')])}; "
         f"120m {f(tot[('120m', 'sharpe', 'Baseline')])} → {f(tot[('120m', 'sharpe', '+ 10% MSCI EM')])}; "
         f"10% EM IT {f(tot[('60m', 'sharpe', '+ 10% EM IT')])} and {f(tot[('120m', 'sharpe', '+ 10% EM IT')])}", "descriptive"),
        ("Choosing countries month by month hurts", "B T9",
         f"Sharpe {f(t9[('sharpe', 'Baseline')])} → {f(t9[('sharpe', '+ 8 countries')])}", "descriptive; in-sample gains not beyond chance (C C4c)"),
        ("EM gives a U.S. portfolio no protection in stress months", "B T9e",
         f"10% MSCI EM − baseline, %/month: financial stress {f(t9e.loc[('60m', 'sharpe', 'Financial stress (Fin)'), '10% MSCI EM − baseline (pp)'], 3)}, "
         f"current stress {f(t9e.loc[('60m', 'sharpe', 'Any stress, current (from 2018)'), '10% MSCI EM − baseline (pp)'], 3)}", "descriptive"),
        ("EM trailed World in past crises; current crises look like normal times", "Q2 placebo",
         f"CAR[-5,+20] all {f(pl.loc['All 15', 'observed mean'])}, past {f(pl.loc['Past', 'observed mean'])}, current {f(pl.loc['Current', 'observed mean'])} pp",
         f"p = {f(pl.loc['All 15', 'p two-sided'], 3)}, {f(pl.loc['Past', 'p two-sided'], 3)}, {f(pl.loc['Current', 'p two-sided'], 3)}"),
        ("The dollar, not the type of crisis, drives EM's relative return", "Q2 equation (2)",
         f"ΔDXY coefficient {f(dxy['phi dDXY'], 3)}; Post {f(dxy['theta Post'])}; crisis terms insignificant",
         f"t = {f(dxy['t: phi dDXY'])} (DXY), {f(dxy['t: theta Post'])} (Post)"),
    ]
    return pd.DataFrame(rows, columns=["conclusion", "source", "evidence", "test"]).set_index("conclusion")


def write_summary(data_tab, qa, qa3, qat, qb, qc, r3, rob, m):
    count_rows = ["N", "Fin months, past", "Fin months, current", "Geo months, past", "Geo months, current"]
    crisis_md = lambda tab: U.to_markdown(int_rows(tab, count_rows), "{:.3f}")
    rc = qc["results"]
    t4 = qa3["T4_best_share"]
    latest = [w for w in t4.index if w[1] in ("2021-09…2026-08", "2016-09…2026-08")]
    lines = [
        "# GlobeFlex B - results summary",
        "",
        "Generated by `python run_all.py`. Question 1 follows Modules A, A3, A tests, B and C; every table of each module "
        "is in its Excel file under `output/q1/`. Question 2 tables and figures are under `output/q2/`.",
        "",
        "## Data",
        U.to_markdown(data_tab, "{}"),
        "",
        "# Question 1",
        "",
        "## Module A - EM's link to the U.S. by five-year block (log returns)",
        U.to_markdown(qa["T4_link_by_block"], "{:.2f}"),
        "",
        "Trend regression r = a + (b0 + b1 t) r_bench, Newey-West (12 lags):",
        U.to_markdown(qa["T5_trend_regression"], "{:.3f}"),
        "",
        "Drop in EM's correlation with U.S. tech when Taiwan / Korea are removed:",
        U.to_markdown(qa["T7_taiwan_korea_by_block"], "{:.3f}"),
        "",
        "## Module A tests - latest five-year block (block bootstrap, Holm over T1-T8)",
        U.to_markdown(qat["P1_main_tests"], "{:.4f}"),
        "",
        "## Module C - structural break and primary tests",
        f"Break (EM on U.S., sequential sup-F at 5%): **{', '.join(qc['BREAKS_C']) or 'none'}** (last month of the first regime).",
        "",
        U.to_markdown(rc["C1_breaks"], "{}"),
        "",
        U.to_markdown(rc["C5_summary"], "{}"),
        "",
        "## Module B - full-sample DCC-GARCH (weekly, persistence cap 0.998)",
        U.to_markdown(qb["weekly_dcc_params"][["a", "b", "a+b", "N", "Near Cap"]], "{:.4f}"),
        "",
        "## Module A3 - mean-variance optimizer: best EM share, latest windows",
        U.to_markdown(t4.loc[latest], "{:.3f}"),
        "",
        "Countries chosen by the optimizer (S&P 500 + U.S. Agg + 8 countries):",
        U.to_markdown(qa3["T5_countries_summary"], "{:.3f}"),
        "",
        "Did EM's value come from its return or from low correlation? Sharpe gain of 10% EM, split into diversification only "
        "(EM given the S&P 500's mean return) and the return effect:",
        U.to_markdown(qa3["T15_gain_return_vs_correlation"], "{:.3f}"),
        "",
        "## Module B - out-of-sample tests (60- and 120-month look-backs, held one month; total 2006-01 / 2011-01 to 2026-08)",
        U.to_markdown(qb["T7_oos_performance"].xs("Total", level="period"), "{:.3f}"),
        "",
        "Country portfolio (S&P 500 + U.S. Aggregate + eight countries, 60-month look-back, 2020-04 to 2026-08):",
        U.to_markdown(qb["T9_oos_countries"], "{:.3f}"),
        "",
        "Out-of-sample portfolios in Question 2's stress months (average monthly return %, max Sharpe and min variance):",
        U.to_markdown(qb["T9e_oos_crisis_months"], "{:.3f}"),
        "",
        "## Module C - is the Sharpe gain from adding EM beyond chance? (A's five-year blocks)",
        U.to_markdown(rc["C4c_sharpe_blocks"][["Sharpe gain, free EM", "p free", "Sharpe gain, EM = 10%", "p 10%", "GRS p"]].astype(float), "{:.3f}"),
        "",
        "# Question 2",
        "",
        "## Crisis behaviour today versus the past",
        f"Equation (2), dependent = EM (or EM ex-IT) minus World. Current = from 2018. Post = after {', '.join(qc['BREAKS_C'])} "
        "(Module C's break). Columns ending 'no Post' drop the Post_t term.",
        "",
        crisis_md(r3["coefs"]),
        "",
        "Crisis selection: each named crisis against the crisis rule in its event month (Module E).",
        "",
        U.to_markdown(r3["selection"][["type", "period", "test", "test value (event month)", "threshold", "result", "status"]], "{:.3f}"),
        "",
        "Daily event study: cumulative EM minus World (log %), from day -5.",
        "",
        U.to_markdown(r3["events"], "{:.2f}"),
        "",
        "Average by group:",
        "",
        U.to_markdown(r3["event_groups"], "{:.2f}"),
        "",
        "Crisis vs non-crisis placebo (mean CAR[-5,+20], 5,000 placebo sets matched by Past / Current; "
        f"control dates: {r3['placebo_controls'].get('Past', 0)} past, {r3['placebo_controls'].get('Current', 0)} current):",
        "",
        U.to_markdown(r3["placebo"], "{:.3f}"),
        "",
        "![Event study](q2/step3_event_study.png)",
        "",
        "## Robustness (Question 2)",
        "### Local-currency EM returns",
        crisis_md(rob["local_ccy"]),
        "",
        "### Current period from 2022",
        crisis_md(rob["current_2022"]),
        "",
        "# Conclusions and the evidence behind them",
        "",
        U.to_markdown(evidence(qa, qat, qa3, qb, rc, r3), "{}"),
        "",
    ]
    (C.OUT_DIR / "results_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main(fast=False):
    warnings.filterwarnings("ignore", category=FutureWarning)
    t0 = time.time()

    # ---------------------------------------------------------------- Question 1
    qa = q1_module_a.run(); print("Module A done")
    qa3 = q1_module_a3.run(); print("Module A3 done")
    qat = q1_module_a_tests.run(); print("Module A tests done")
    qb = q1_module_b.run(); print("Module B done")
    qc = q1_module_c.run(fast=fast); print(f"Module C done (break: {qc['BREAKS_C']})")
    assert qc["BREAKS_C"][:1] == [q1_data.BREAK], f"Module C's break {qc['BREAKS_C']} differs from q1_data.BREAK used by A3 and B"

    # ---------------------------------------------------------------- Question 2
    raw = q2_data_prep.load_raw()
    m = q2_data_prep.build_monthly(raw)
    daily = q2_data_prep.build_daily(raw)
    data_tab = describe_data(raw, m, daily)
    break_month = pd.Period(qc["BREAKS_C"][0], "M")
    m["Post"] = (m.index > break_month).astype(int)          # Post_t = 1 after Module C's break
    r3 = q2_step3_crisis.run(raw, m, daily); print("Question 2 regression and event study done")
    rob = q2_robustness.run(m); print("Question 2 robustness done")
    report_q2.run(m, r3); print("Question 2 tables for the report done")
    U.save_table(m, "data_monthly_panel")
    write_summary(data_tab, qa, qa3, qat, qb, qc, r3, rob, m)
    print(f"finished in {time.time() - t0:.0f}s -> {C.OUT_DIR}")


if __name__ == "__main__":
    main(fast="--fast" in sys.argv)
