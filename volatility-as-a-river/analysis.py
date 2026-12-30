"""
analysis.py -- end-to-end pipeline + figures.
Usage:  python analysis.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from hydrovol import (fetch_ohlc, garman_klass_rv, HydroVol, ukih_baseflow,
                      master_recession_curve, build_features, MODELS,
                      expanding_ols_forecast, qlike, diebold_mariano, detect_shocks,
                      slow_recession_constant,
                      vol_target_backtest, _ewma, TRADING_DAYS)

TICKERS = ["SPY", "QQQ", "IWM", "TLT", "XLE", "GLD", "NVDA", "JPM"]
FOCUS = "SPY"
H = 20                      # forecast horizon (days)
OUT = "figures"
import os; os.makedirs(OUT, exist_ok=True)

# ---- house style -----------------------------------------------------------
INK, GRID = "#1a1a1a", "#d8d8d0"
C_STRUCT, C_TRANS, C_RV = "#2c5f8a", "#c1452b", "#8a8a80"
C_ALT = ["#8a8a80", "#5a8f5a", "#2c5f8a", "#c1452b"]
HERO = "Structural-only (E5)"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9.5,
    "font.family": "DejaVu Sans", "axes.edgecolor": INK,
    "axes.labelcolor": INK, "text.color": INK, "axes.linewidth": 0.9,
    "xtick.color": INK, "ytick.color": INK, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white",
    "legend.frameon": False, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
})
av = lambda v: np.sqrt(np.maximum(v, 0) * TRADING_DAYS) * 100   # -> ann. vol %


# ===========================================================================
print("\n" + "=" * 74)
print("HYDROGRAPH SEPARATION FOR VOLATILITY")
print("=" * 74)

data = fetch_ohlc(TICKERS)
rv = {t: garman_klass_rv(df) for t, df in data.items()}
ret = {t: np.log(df["Close"]).diff() for t, df in data.items()}

PARAM_LOG = {}
print("\n[1] Separating variance (expanding recalibration, causal filter)...")
hv = {}
for t in TICKERS:
    _m = HydroVol(dynamic_bfi=True)
    hv[t] = _m.fit_transform(rv[t])
    PARAM_LOG[t] = _m.param_log
    print(f"    {t:5s}  n={len(hv[t]):5d}  structural share="
          f"{hv[t]['S'].sum()/hv[t]['RV'].sum():.1%}")

# ---------------------------------------------------------------- FIGURE 1
print("\n[2] Fig 1: the analogy + separation")
d = hv[FOCUS]
fig, ax = plt.subplots(3, 1, figsize=(13, 10.5),
                       gridspec_kw={"height_ratios": [1.0, 1.5, 0.85]})

# 1a: synthetic hydrograph to make the analogy visually explicit
rng = np.random.default_rng(7)
n = 260
bf = 20 + 6 * np.sin(np.arange(n) / 42)
qf = np.zeros(n)
for s in rng.choice(np.arange(5, n - 30), 11, replace=False):
    mag = rng.gamma(2.4, 16)
    L = 26
    qf[s:s + L] += mag * np.exp(-np.arange(L) / rng.uniform(2.4, 5.0))
flow = bf + qf
ax[0].fill_between(range(n), 0, bf, color=C_STRUCT, alpha=.85,
                   label="Baseflow  (groundwater, persistent)")
ax[0].fill_between(range(n), bf, flow, color=C_TRANS, alpha=.75,
                   label="Quickflow  (storm runoff, recedes)")
ax[0].plot(flow, color=INK, lw=.9)
ax[0].set_title("A.  THE SOURCE PROBLEM — river hydrograph separation "
                "(Eckhardt 2005, Hydrological Processes)")
ax[0].set_ylabel("Streamflow  (m³/s)")
ax[0].set_xlabel("Day")
ax[0].legend(loc="upper left", ncol=2, fontsize=8.5)
ax[0].margins(x=0)

# 1b: the same filter on realized variance
# 3.5y window centred on the biggest shock -- 14y of dailies is unreadable
_burn = d.loc[d.index >= d.index[0] + pd.Timedelta(days=1200)]
_pk = _burn["T"].idxmax()
sub = d.loc[_pk - pd.Timedelta(days=560): _pk + pd.Timedelta(days=720)]
ax[1].fill_between(sub.index, 0, av(sub["S"]), color=C_STRUCT, alpha=.85,
                   label="Structural variance  S$_t$  (the regime → risk limits)")
ax[1].fill_between(sub.index, av(sub["S"]), av(sub["RV"]), color=C_TRANS,
                   alpha=.72, label="Transient variance  T$_t$  (shock, recedes)")
ax[1].plot(sub.index, av(sub["RV"]), color=INK, lw=.55, alpha=.75,
           label="Realized variance  RV$_t$ (Garman–Klass)")
ew = pd.Series(_ewma(sub["RV"].to_numpy()), index=sub.index)
ax[1].plot(sub.index, av(ew), color="#111", lw=1.5, ls="--",
           label="EWMA λ=0.94 — note how it stays elevated for weeks")
ax[1].set_title(f"B.  THE SAME FILTER ON {FOCUS} REALIZED VARIANCE  "
                f"(3.5y window around the largest shock)")
ax[1].set_ylabel("Annualised vol  (%)")
ax[1].legend(loc="upper left", fontsize=8.5)
ax[1].margins(x=0)

# 1c: zoom on the largest shock -- the failure mode, made concrete
pk = _pk
z = sub.loc[pk - pd.Timedelta(days=40): pk + pd.Timedelta(days=115)]
zew = ew.reindex(z.index)
ax[2].plot(z.index, av(z["RV"]), color=C_RV, lw=1.0, label="RV")
ax[2].plot(z.index, av(z["S"]), color=C_STRUCT, lw=2.4, label="Structural S$_t$")
ax[2].plot(z.index, av(zew), color=INK, lw=2.0, ls="--", label="EWMA")
ax[2].axvline(pk, color=C_TRANS, lw=1.1, ls=":")
gap = (av(zew) - av(z["S"])).loc[pk:].head(45)
ax[2].fill_between(gap.index, av(z["S"]).reindex(gap.index),
                   av(zew).reindex(gap.index), color=C_TRANS, alpha=.20)
ax[2].annotate("shaded = the over-estimate EWMA carries for weeks\n"
               "→ risk cuts size into the mean-reversion",
               xy=(gap.index[len(gap)//2], av(zew).reindex(gap.index).iloc[len(gap)//2]),
               xytext=(12, 26), textcoords="offset points", fontsize=8.5,
               arrowprops=dict(arrowstyle="->", color=INK, lw=.8))
ax[2].set_title("C.  ZOOM — largest shock in sample")
ax[2].set_ylabel("Annualised vol  (%)")
ax[2].legend(loc="upper right", fontsize=8.5)
ax[2].margins(x=0)

fig.tight_layout()
fig.savefig(f"{OUT}/fig1_separation.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- FIGURE 2
print("[3] Fig 2: master volatility recession curve (E1)")
fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.5),
                       gridspec_kw={"width_ratios": [1.25, 1, 1]})

a_f, hl_f, m_f, ne_f, M_f, (c_f, A_f, lam_f) = master_recession_curve(
    rv[FOCUS].to_numpy())
tau = np.arange(len(m_f))
for row in M_f:
    ax[0].plot(tau, row, color=C_RV, lw=.55, alpha=.32)
ax[0].plot(tau, m_f, color=C_TRANS, lw=2.6, label=f"cross-event median (n={ne_f})")
tf = tau[tau >= 1]
ax[0].plot(tf, c_f + A_f * np.exp(-lam_f * tf), color=C_STRUCT, lw=2.4,
           ls="--", label=f"fit from τ≥1:  c+A·e$^{{-λτ}}$,  a={a_f:.3f}")
ax[0].axhline(c_f, color=INK, lw=.9, ls=":")
ax[0].text(21.5, c_f + .03, "structural floor c", fontsize=8, color=INK)
ax[0].annotate(f"half-life = {hl_f:.1f} days", xy=(hl_f, c_f + A_f * .5),
               xytext=(hl_f + 4.5, .70), fontsize=10, fontweight="bold",
               arrowprops=dict(arrowstyle="->", color=INK, lw=.9))
ax[0].set_title(f"A.  Master vol recession curve — {FOCUS}")
ax[0].set_xlabel("Days after shock (τ)")
ax[0].set_ylabel("RV$_{t+τ}$ / RV$_{peak}$")
ax[0].set_ylim(0, 1.08)
ax[0].legend(fontsize=8.5)

hls, slows = {}, {}
for t in TICKERS:
    _, hl_, *_ = master_recession_curve(rv[t].to_numpy())
    hls[t] = hl_
    a_s = slow_recession_constant(rv[t].to_numpy())
    slows[t] = np.log(2) / -np.log(a_s)
s = pd.Series(hls).sort_values()
yy = np.arange(len(s))
ax[1].barh(yy - .2, s.values, .38, color=C_TRANS, alpha=.9,
           label="QUICKFLOW — vol shock half-life")
ax[1].barh(yy + .2, pd.Series(slows)[s.index].values, .38, color=C_STRUCT,
           alpha=.9, label="BASEFLOW — regime half-life (sets filter `a`)")
ax[1].set_yticks(yy); ax[1].set_yticklabels(s.index, fontsize=8.5)
for i, k in enumerate(s.index):
    ax[1].text(s[k] + 2, i - .2, f"{s[k]:.1f}d", va="center", fontsize=7.5)
    ax[1].text(slows[k] + 2, i + .2, f"{slows[k]:.0f}d", va="center", fontsize=7.5)
ax[1].set_xscale("log"); ax[1].set_xlim(2, 400)
ax[1].invert_yaxis()
ax[1].set_title("B.  The two timescales must differ\n(log scale)")
ax[1].set_xlabel("Days")
ax[1].legend(fontsize=7.5, loc="lower right")
ax[1].grid(axis="y", visible=False)

P = PARAM_LOG[FOCUS]
ax2b = ax[2].twinx()
ax[2].plot(P.index, P["regime_half_life"], color=C_STRUCT, lw=2.0,
           marker="o", ms=3.5)
ax[2].set_ylabel("Regime half-life (days)", color=C_STRUCT)
ax2b.plot(P.index, P["bfimax"], color=C_TRANS, lw=2.0, marker="s", ms=3.5)
ax2b.set_ylabel("BFImax (UKIH-calibrated)", color=C_TRANS)
ax2b.grid(False)
ax[2].set_title("C.  Re-fit each Jan on expanding window\n(no look-ahead)")

fig.tight_layout()
fig.savefig(f"{OUT}/fig2_recession.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- FIGURE 3
print("[4] Fig 3: regime-adaptive BFImax (E3) + UKIH")
fig, ax = plt.subplots(3, 1, figsize=(13, 8.6), sharex=True,
                       gridspec_kw={"height_ratios": [1.4, 1, 1]})
d = hv[FOCUS]
u = pd.Series(ukih_baseflow(rv[FOCUS].to_numpy()), index=rv[FOCUS].index)
w = d.loc[d.index >= d.index[0] + pd.Timedelta(days=1200)]
ax[0].plot(w.index, av(w["RV"]), color=C_RV, lw=.5, alpha=.7, label="RV")
ax[0].plot(w.index, av(u.reindex(w.index)), color="#5a8f5a", lw=1.3,
           label="UKIH smoothed-minima baseline (calibrates BFImax)")
ax[0].plot(w.index, av(w["S"]), color=C_STRUCT, lw=1.8, label="Eckhardt structural S$_t$")
ax[0].set_ylabel("Ann. vol (%)")
ax[0].legend(fontsize=8.5, ncol=3)
ax[0].set_title("A.  Two hydrograph methods on the same series")

ax[1].plot(w.index, w["BFImax"], color=C_STRUCT, lw=1.5)
ax[1].fill_between(w.index, w["BFImax"].min(), w["BFImax"], color=C_STRUCT, alpha=.15)
ax[1].set_ylabel("BFImax$_t$")
ax[1].set_title("B.  E3 — regime-adaptive BFImax: more of a shock is structural "
                "in crisis regimes")

tr = w["TransientRatio"].rolling(20).mean()
ax[2].fill_between(w.index, 0, tr, color=C_TRANS, alpha=.65)
ax[2].axhline(tr.mean(), color=INK, lw=.9, ls="--",
              label=f"mean {tr.mean():.0%}")
ax[2].yaxis.set_major_formatter(PercentFormatter(1.0))
ax[2].set_ylabel("T$_t$ / RV$_t$")
ax[2].legend(fontsize=8.5)
ax[2].set_title("C.  Transient ratio (20d avg) — a standalone 'vol overreaction' gauge")
fig.tight_layout()
fig.savefig(f"{OUT}/fig3_regime.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- FORECASTS
print(f"\n[5] Out-of-sample forecast horse-race (h={H}d, expanding OLS)")
loss_store = {m: [] for m in MODELS}
post_store = {m: [] for m in MODELS}
rows = []
fcst_focus = {}
for t in TICKERS:
    f = build_features(hv[t])
    tgt = hv[t]["RV"].rolling(H).mean().shift(-H)     # future avg variance
    # POST-SHOCK WINDOW: days 1..20 after a detected vol shock. This is the
    # regime the method is designed for, declared before looking at results.
    sh = detect_shocks(hv[t]["RV"].to_numpy())
    pm = np.zeros(len(tgt), bool)
    for e in sh:
        pm[e + 1: e + 1 + H] = True
    pmask = pd.Series(pm, index=tgt.index)
    per = {}
    for name, cols in MODELS.items():
        p = expanding_ols_forecast(f, tgt, cols)
        ok = p.notna() & tgt.notna()
        L = qlike(tgt[ok].to_numpy(), p[ok].to_numpy())
        rm = np.sqrt(np.mean((av(tgt[ok].to_numpy()) - av(p[ok].to_numpy())) ** 2))
        per[name] = (L.mean(), rm)
        ls = pd.Series(L, index=tgt[ok].index)
        loss_store[name].append(ls)
        post_store[name].append(ls[pmask.reindex(ls.index).fillna(False)])
        if t == FOCUS:
            fcst_focus[name] = p
    rows.append({"Ticker": t, **{f"{k} QLIKE": v[0] for k, v in per.items()},
                 **{f"{k} RMSE": v[1] for k, v in per.items()},
                 "n_shocks": len(sh)})
res = pd.DataFrame(rows).set_index("Ticker")

qcols = [c for c in res.columns if "QLIKE" in c]
rcols = [c for c in res.columns if "RMSE" in c]
print("\n  QLIKE (lower better)")
print(res[qcols].round(4).to_string())
print("\n  RMSE of annualised vol forecast, pct pts (lower better)")
print(res[rcols].round(3).to_string())

pooled = {m: pd.concat(v) for m, v in loss_store.items()}
names = list(MODELS)
print(f"\n  Pooled Diebold-Mariano vs {names[-1]} (NW lag 20):")
dm_rows = []
for b in names[:-1]:
    a_, b_ = pooled[names[-1]].align(pooled[b], join="inner")
    st, pv = diebold_mariano(a_.to_numpy(), b_.to_numpy())
    imp = 1 - a_.mean() / b_.mean()
    dm_rows.append({"Benchmark": b, "QLIKE improvement": imp,
                    "DM stat": st, "p-value": pv})
    print(f"    vs {b:22s} improvement {imp:+6.1%}   DM={st:6.2f}  p={pv:.2e}")
dm_df = pd.DataFrame(dm_rows)

pooled_post = {m: pd.concat(v) for m, v in post_store.items()}
print(f"\n  POST-SHOCK ONLY (days 1-{H} after a vol shock, "
      f"n={len(pooled_post[names[-1]]):,} obs) -- the regime this is built for:")
post_tbl = []
for m in names:
    print(f"    {m:24s} QLIKE {pooled_post[m].mean():.4f}")
for b in names[:-1]:
    a_, b_ = pooled_post[names[-1]].align(pooled_post[b], join="inner")
    st, pv = diebold_mariano(a_.to_numpy(), b_.to_numpy())
    imp = 1 - a_.mean() / b_.mean()
    post_tbl.append({"Benchmark": b, "QLIKE improvement": imp,
                     "DM stat": st, "p-value": pv})
    print(f"    {names[-1][:14]:14s} vs {b:22s} {imp:+6.1%}  DM={st:6.2f}  p={pv:.2e}")
post_df = pd.DataFrame(post_tbl)

# ---------------------------------------------------------------- FIGURE 4
print("\n[6] Fig 4: forecast quality")
fig, ax = plt.subplots(2, 2, figsize=(13.5, 8),
                       gridspec_kw={"height_ratios": [1.15, 1]})
axf = ax[0, 0]
tgt = hv[FOCUS]["RV"].rolling(H).mean().shift(-H)
win = slice(int(len(tgt) * .62), int(len(tgt) * .84))
axf.plot(tgt.index[win], av(tgt.iloc[win]), color=INK, lw=2.0,
         label="Realised forward 20d vol (truth)")
for (nm, p), col in zip(fcst_focus.items(), C_ALT):
    axf.plot(p.index[win], av(p.iloc[win]), lw=1.4, color=col,
             ls="-" if nm == HERO else "--", label=nm, alpha=.95)
axf.set_title(f"A.  {FOCUS} — forecast vs realised forward vol")
axf.set_ylabel("Ann. vol (%)")
axf.legend(fontsize=8.5)

axb = ax[0, 1]
piv = res[qcols].copy()
piv.columns = [c.replace(" QLIKE", "") for c in piv.columns]
x = np.arange(len(piv))
wdt = 0.26
for i, (col, cl) in enumerate(zip(piv.columns, C_ALT)):
    axb.bar(x + (i - 1) * wdt, piv[col], wdt, label=col, color=cl, alpha=.9)
axb.set_xticks(x); axb.set_xticklabels(piv.index, fontsize=8.5)
axb.set_ylabel("QLIKE  (lower = better)")
axb.set_title("B.  Out-of-sample QLIKE by asset")
axb.legend(fontsize=8.5)
axb.grid(axis="x", visible=False)

axc = ax[1, 0]
base = pooled["HAR-RV (Corsi 2009)"]
imp = []
for t in TICKERS:
    r = res.loc[t]
    imp.append(1 - r["Hydro-HAR (E4) QLIKE"] / r["HAR-RV (Corsi 2009) QLIKE"])
imp = pd.Series(imp, index=TICKERS).sort_values()
axc.barh(imp.index, imp.values,
         color=[C_TRANS if v < 0 else C_STRUCT for v in imp.values], alpha=.9)
axc.axvline(0, color=INK, lw=1)
axc.xaxis.set_major_formatter(PercentFormatter(1.0))
axc.set_title("C.  Hydro-HAR QLIKE improvement over HAR-RV")
axc.grid(axis="y", visible=False)

axd = ax[1, 1]
# does high transient ratio predict falling vol? the desk's actual question
q = hv[FOCUS]["TransientRatio"]
fwd = (hv[FOCUS]["RV"].rolling(H).mean().shift(-H) /
       hv[FOCUS]["RV"].rolling(H).mean()) - 1
dfq = pd.concat([q.rename("tr"), fwd.rename("chg")], axis=1).dropna()
dfq["bucket"] = pd.qcut(dfq["tr"], 5, labels=["Q1\nlow T/RV", "Q2", "Q3", "Q4",
                                              "Q5\nhigh T/RV"])
g = dfq.groupby("bucket", observed=True)["chg"].median()
axd.bar(range(5), g.values,
        color=[C_STRUCT if v < 0 else C_TRANS for v in g.values], alpha=.9)
axd.set_xticks(range(5)); axd.set_xticklabels(g.index, fontsize=8.5)
axd.axhline(0, color=INK, lw=1)
axd.yaxis.set_major_formatter(PercentFormatter(1.0))
axd.set_ylabel("Median fwd 20d vol change")
axd.set_title("D.  High transient share → vol mean-reverts down")
axd.grid(axis="x", visible=False)

fig.tight_layout()
fig.savefig(f"{OUT}/fig4_forecast.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- BACKTEST
print("\n[7] Vol-targeted sizing backtest (10% target, 1bp cost)")
bt, stats = {}, []
for nm in MODELS:
    b = vol_target_backtest(ret[FOCUS], fcst_focus[nm], target_vol=0.10)
    bt[nm] = b
    stats.append({"Model": nm, "Sharpe": b["Sharpe"], "Ann.Vol": b["Ann.Vol"],
                  "MaxDD": b["MaxDD"], "Turnover(x/yr)": b["Turnover"],
                  "VolTargetErr": b["VolTargetErr"]})
bt_df = pd.DataFrame(stats).set_index("Model")
print(bt_df.round(3).to_string())

fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.4),
                       gridspec_kw={"width_ratios": [1.5, 1, 1]})
for (nm, b), cl in zip(bt.items(), C_ALT):
    ax[0].plot(b["equity"], color=cl, lw=1.9 if nm == HERO else 1.1,
               ls="-" if nm == HERO else "--",
               label=f"{nm}   SR {b['Sharpe']:.2f}  turn {b['Turnover']:.1f}x")
ax[0].set_yscale("log")
ax[0].set_title(f"A.  {FOCUS} vol-targeted equity curve (10% target, 1bp cost)")
ax[0].set_ylabel("Growth of 1 (log)")
ax[0].legend(fontsize=8.5)

tn = bt_df["Turnover(x/yr)"]
ax[1].bar(range(len(tn)), tn.values, color=C_ALT, alpha=.9)
ax[1].set_xticks(range(len(tn)))
ax[1].set_xticklabels([n.split(" (")[0] for n in tn.index],
                      fontsize=7.5, rotation=18)
for i, v in enumerate(tn.values):
    ax[1].text(i, v * 1.01, f"{v:.1f}x", ha="center", fontsize=8.5)
ax[1].set_title("B.  Turnover — the real cost")
ax[1].set_ylabel("Annual turnover (x)")
ax[1].grid(axis="x", visible=False)

# 8 months centred on a big shock -- a 2y window of daily leverage is mush
_w0 = bt[HERO]["weights"]
_shk = hv[FOCUS]["T"].reindex(_w0.index).idxmax()
zz = (_w0.index >= _shk - pd.Timedelta(days=90)) & \
     (_w0.index <= _shk + pd.Timedelta(days=160))
for (nm, b), cl in zip(bt.items(), C_ALT):
    w = b["weights"]
    ax[2].plot(w.index[zz], w[zz], color=cl, lw=1.6,
               ls="-" if nm == HERO else "--", label=nm.split(" (")[0])
ax[2].axvline(_shk, color=INK, lw=1.0, ls=":")
ax[2].set_title("C.  Position size through a shock\n(HAR churns; structural holds)")
import matplotlib.dates as mdates
ax[2].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
ax[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
plt.setp(ax[2].get_xticklabels(), rotation=25, ha="right", fontsize=8)
ax[2].set_ylabel("Leverage")
ax[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/fig5_backtest.png", bbox_inches="tight")
plt.close(fig)

# ------------------------------------- FIGURE 6: cost crossover + validation
print("[8] Fig 6: cost crossover, frontier, latent-truth validation")
COSTS = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0]
sweep = {nm: [vol_target_backtest(ret[FOCUS], fcst_focus[nm], cost_bps=c)["Sharpe"]
              for c in COSTS] for nm in MODELS}
sweep_df = pd.DataFrame(sweep, index=COSTS)
sweep_df.index.name = "cost_bps"
print(sweep_df.round(3).to_string())

fig, ax = plt.subplots(2, 2, figsize=(13, 8.6))

axA = ax[0, 0]
for (nm, sr), cl in zip(sweep.items(), C_ALT):
    axA.plot(COSTS, sr, color=cl, lw=2.2 if nm == HERO else 1.4,
             ls="-" if nm == HERO else "--", marker="o", ms=4, label=nm)
axA.set_xlabel("Transaction cost (bps per unit turnover)")
axA.set_ylabel("Sharpe ratio")
axA.set_title("A.  THE PUNCHLINE — low turnover wins once costs are real")
axA.legend(fontsize=8.5)

axB = ax[0, 1]
for (nm, b_), cl in zip(bt.items(), C_ALT):
    q = res[f"{nm} QLIKE"].mean()
    axB.scatter(b_["Turnover"], q, s=230, color=cl, zorder=3,
                edgecolor=INK, linewidth=.9)
    axB.annotate(nm.split(" (")[0], (b_["Turnover"], q), fontsize=8.5,
                 xytext=(0, -21), textcoords="offset points", ha="center")
axB.set_xlabel("Annual turnover (x)  →  cost")
axB.set_ylabel("Mean QLIKE  →  inaccuracy")
axB.set_title("B.  You cannot have both\n(accuracy vs tradability)")
axB.margins(.25)

src = data[FOCUS]
if "true_structural" in src.attrs:
    tv = src.attrs["true_structural"].reindex(hv[FOCUS].index)
    ts = src.attrs["true_transient"].reindex(hv[FOCUS].index)
    est = hv[FOCUS]
    burn = est.index[900]
    m = est.index >= burn
    ew_ = pd.Series(_ewma(est["RV"].to_numpy()), index=est.index)

    con_S = abs(np.corrcoef(np.log(est["S"][m]), ts[m])[0, 1])
    con_E = abs(np.corrcoef(np.log(ew_[m]), ts[m])[0, 1])
    rec_T = np.corrcoef(est["T"][m], ts[m])[0, 1]
    rec_E = np.corrcoef((est["RV"] - ew_)[m], ts[m])[0, 1]
    axC = ax[1, 0]
    vals = [con_S, con_E, rec_T, rec_E]
    axC.barh(range(4), vals, color=[C_STRUCT, C_RV, C_TRANS, C_RV], alpha=.9)
    axC.set_yticks(range(4))
    axC.set_yticklabels(["Structural S$_t$", "EWMA λ=0.94",
                         "Transient T$_t$", "RV − EWMA"], fontsize=8.5)
    for i, vv in enumerate(vals):
        axC.text(vv + .012, i, f"{vv:.3f}", va="center", fontsize=8.5,
                 fontweight="bold")
    axC.axhline(1.5, color=INK, lw=.9)
    axC.text(.98, .45, "shock CONTAMINATION of the\nregime state (lower better)",
             ha="right", va="center", fontsize=7.5, style="italic")
    axC.text(.98, 2.55, "shock RECOVERY\n(higher better)", ha="right",
             va="center", fontsize=7.5, style="italic")
    axC.set_xlim(0, 1.0); axC.invert_yaxis()
    axC.grid(axis="y", visible=False)
    axC.set_xlabel("|correlation| with latent jump shock")
    axC.set_title("C.  Validation vs simulator ground truth")

    axD = ax[1, 1]
    zs = est.index[m][900:1300]
    axD.plot(zs, av(tv[zs]), color=INK, lw=2.0, label="TRUE structural vol")
    sc = float(np.exp(np.mean(np.log(tv[m]) - np.log(est["S"][m]))))
    axD.plot(zs, av(est["S"][zs] * sc), color=C_STRUCT, lw=1.7,
             label="Structural S$_t$ (level-rescaled)")
    axD.plot(zs, av(ew_[zs]), color=C_RV, lw=1.4, ls="--", label="EWMA")
    axD.set_ylabel("Ann. vol (%)")
    axD.legend(fontsize=8)
    axD.set_title("D.  S$_t$ ignores the spike; EWMA chases it")

fig.tight_layout()
fig.savefig(f"{OUT}/fig6_cost_crossover.png", bbox_inches="tight")
plt.close(fig)

with pd.ExcelWriter(f"{OUT}/hydrovol_results.xlsx") as xl:
    res.round(5).to_excel(xl, sheet_name="forecast_metrics")
    dm_df.round(5).to_excel(xl, sheet_name="dm_unconditional", index=False)
    post_df.round(5).to_excel(xl, sheet_name="dm_post_shock", index=False)
    sweep_df.round(4).to_excel(xl, sheet_name="cost_sensitivity")
    bt_df.round(4).to_excel(xl, sheet_name="backtest")
    pd.Series(hls).rename("half_life_days").to_frame().to_excel(xl, sheet_name="half_lives")
    hv[FOCUS].round(8).to_excel(xl, sheet_name=f"{FOCUS}_decomposition")

print(f"\nDone. Figures + workbook written to {OUT}\n")