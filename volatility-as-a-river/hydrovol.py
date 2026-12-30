"""
hydrovol.py
===============================================================================
HYDROGRAPH SEPARATION FOR VOLATILITY
Porting catchment hydrology's baseflow/quickflow decomposition to realized
variance, to fix trailing-vol contamination on a trading desk.

SOURCE PAPER (different field, deliberately niche)
--------------------------------------------------
Eckhardt, K. (2005). "How to construct recursive digital filters for baseflow
separation." Hydrological Processes, 19(2), 507-515.
Supporting: Institute of Hydrology (1980), UKIH "smoothed minima" method,
Low Flow Studies, Wallingford, UK.


THE HYDROLOGY PROBLEM
---------------------
A river's streamflow Q_t is the sum of two physically distinct processes:
  * BASEFLOW b_t   -- slow drainage from groundwater storage. Persistent,
                      smooth, decays geometrically at a "recession constant" a.
  * QUICKFLOW q_t  -- storm runoff. Spikes hard, recedes within days.
Eckhardt's two-parameter recursive digital filter:

    b_t = [ (1 - BFImax) * a * b_{t-1} + (1 - a) * BFImax * y_t ]
          / ( 1 - a * BFImax )                       s.t.  b_t <= y_t

  a      = recession constant (persistence of the slow store)
  BFImax = maximum long-run share of flow that can be baseflow

Two things make this NOT just an EWMA:
  1. The hard constraint b_t <= y_t. Variance is non-negative and the slow
     component cannot exceed what actually happened. An EWMA blithely sits
     above the series after a spike -- which is exactly the failure mode.
  2. BFImax caps the structural share, so a shock cannot be fully absorbed
     into the persistent state. Transient stays transient.

THE QUANT PROBLEM IT FIXES
--------------------------
Realized variance RV_t is also two processes wearing one coat:
  * STRUCTURAL variance S_t -- the regime. What your risk limits should track.
  * TRANSIENT variance T_t  -- earnings gaps, index rebalances, liquidation
                               cascades, fat-finger prints. Recedes in days.
Every trailing estimator (EWMA/RiskMetrics, rolling stdev, and to a lesser
degree HAR) smears T_t across the whole lookback. Desk consequences:
  - Risk cuts size for weeks after a one-day event, at the exact moment
    forward vol is mean-reverting DOWN. You are systematically under-risked
    into the recovery.
  - VWAP/POV schedulers over-estimate the vol they will face and pay too
    much urgency premium.
  - Vol-target books churn: every spike forces a de-lever then a re-lever.
The standard patches -- winsorize, trim, drop earnings days -- are ad hoc and
throw the information away instead of modelling it.

MY EXTENSIONS BEYOND ECKHARDT
-----------------------------
E1  MASTER VOLATILITY RECESSION CURVE. Hydrologists get 'a' from a "master
    recession curve": splice together post-storm recession segments and fit
    the decay. I do the financial analogue -- detect vol shocks, stack the
    forward paths event-aligned, take the cross-event median, and fit
    m(tau) = c + (1-c)exp(-lambda*tau) robustly. a = exp(-lambda). Output is
    a directly interpretable desk number: the VOL SHOCK HALF-LIFE per name.

E2  BFImax AUTO-CALIBRATION. Eckhardt reads BFImax off a lookup table by
    catchment type -- unusable in finance. I estimate it non-parametrically
    from the UKIH smoothed-minima baseline, so it is fitted per asset.

E3  REGIME-ADAPTIVE BFImax (time-varying). Eckhardt's BFImax is a constant.
    I let it breathe: BFImax_t interpolates between a calm-regime floor and a
    crisis ceiling using the rolling percentile of long-run variance. Economic
    claim: in a crisis a larger share of a shock is genuinely structural; in a
    calm tape shocks are mostly noise. Hydrological analogue: seasonal
    aquifer storage state.

E4  HYDRO-HAR. Replace the RV inputs of Corsi's HAR-RV with the separated
    components (S daily/weekly/monthly + T daily). This is the headline: the
    separation is not decoration, it is a better feature basis.

E5  DESK APPLICATION + HONEST BACKTEST. Vol-targeted sizing off the Hydro-HAR
    forecast vs EWMA and vs standard HAR. Scored on Sharpe, max drawdown AND
    turnover -- turnover is the real money.

RIGOUR NOTES
------------
* The filter is strictly causal (b_t uses only y_<=t).
* a and BFImax are re-fit on an EXPANDING window each January, never on the
  full sample. Forecast regressions are expanding-window OLS. No look-ahead.
* Forecast comparison uses QLIKE (the right loss for variance) and a
  Newey-West Diebold-Mariano test.
===============================================================================
"""

from __future__ import annotations

import hashlib
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

TRADING_DAYS = 252


# =============================================================================
# 1. DATA  (yfinance primary, simulator fallback)
# =============================================================================

def fetch_ohlc(tickers, start="2007-01-01", end=None) -> dict[str, pd.DataFrame]:
    """Download daily OHLC via yfinance. Falls back to a simulator if the
    network is unavailable, so the pipeline is always demonstrable."""
    try:
        import yfinance as yf
        raw = yf.download(tickers, start=start, end=end, progress=False,
                          auto_adjust=True, group_by="ticker", threads=True)
        out = {}
        for t in tickers:
            df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
            df = df[["Open", "High", "Low", "Close"]].dropna()
            if len(df) < 1000:
                raise ValueError(f"too little data for {t}")
            out[t] = df
        print(f"[data] yfinance OK -- {len(out)} names, "
              f"{min(len(v) for v in out.values())} min rows")
        return out
    except Exception as e:
        print(f"[data] yfinance unavailable ({type(e).__name__}: "
              f"{str(e)[:70]}). Using simulator.")
        return {t: simulate_ohlc(t, start, end) for t in tickers}


def simulate_ohlc(ticker, start="2007-01-01", end=None, n_intraday=24):
    """Heston-like stochastic vol + self-exciting decaying jump shocks.
    Generates a full intraday path per day so Open/High/Low/Close are
    internally consistent (needed for Garman-Klass to be meaningful)."""
    # hashlib, NOT hash(): Python string hashing is salted per process, so
    # hash() would silently re-randomise the whole simulation on every run.
    seed = int(hashlib.md5(ticker.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end or "2025-06-30")
    n = len(idx)

    # name-specific character
    base_vol = {"SPY": 0.16, "QQQ": 0.21, "IWM": 0.22, "TLT": 0.13,
                "XLE": 0.26, "GLD": 0.15}.get(ticker, 0.32)
    kappa, theta, xi = 3.0, base_vol ** 2, 0.55 * base_vol
    shock_hl = {"SPY": 9.0, "QQQ": 8.0, "TLT": 6.0}.get(ticker, 4.5)
    shock_decay = np.exp(-np.log(2) / shock_hl)

    v = np.full(n, theta)
    shock = np.zeros(n)
    dt = 1 / TRADING_DAYS
    for t in range(1, n):
        v[t] = max(1e-8, v[t - 1] + kappa * (theta - v[t - 1]) * dt
                   + xi * np.sqrt(max(v[t - 1], 0) * dt) * rng.standard_normal())
        intensity = 0.010 + 0.06 * (v[t] > 2.2 * theta)
        jump = rng.random() < intensity
        shock[t] = shock_decay * shock[t - 1] + (
            jump * rng.gamma(2.0, 5.0 * theta) if jump else 0.0)
    v_tot = v + shock

    # intraday path -> OHLC
    step_sig = np.sqrt(v_tot * dt / n_intraday)[:, None]
    steps = step_sig * rng.standard_normal((n, n_intraday))
    steps[:, 0] += 0.55 * np.sqrt(v_tot * dt) * rng.standard_normal(n)  # gap
    path = np.cumsum(steps, axis=1)
    log_close = 4.6 + np.cumsum(path[:, -1] + 0.06 * dt)
    log_open = log_close - path[:, -1]
    O = np.exp(log_open)
    C = np.exp(log_close)
    H = np.exp(log_open[:, None] + np.maximum.accumulate(path, axis=1).max(1, keepdims=True)).ravel()
    L = np.exp(log_open[:, None] + path.min(1, keepdims=True)).ravel()
    H = np.maximum.reduce([H, O, C])
    L = np.minimum.reduce([L, O, C])
    out = pd.DataFrame({"Open": O, "High": H, "Low": L, "Close": C}, index=idx)
    # latent ground truth -- only exists in the simulator, used to validate
    # that the filter actually recovers the two components it claims to.
    # stored in DAILY variance units to match the RV proxy (v is annualised)
    out.attrs["true_structural"] = pd.Series(v / TRADING_DAYS, index=idx)
    out.attrs["true_transient"] = pd.Series(shock / TRADING_DAYS, index=idx)
    return out


# =============================================================================
# 2. VARIANCE PROXY  ("streamflow")
# =============================================================================

def garman_klass_rv(df: pd.DataFrame) -> pd.Series:
    """Garman-Klass daily variance. ~7x more efficient than close-to-close,
    which matters because the filter is fed the proxy directly."""
    hl = np.log(df["High"] / df["Low"]) ** 2
    co = np.log(df["Close"] / df["Open"]) ** 2
    rv = 0.5 * hl - (2 * np.log(2) - 1) * co
    floor = np.nanpercentile(rv[rv > 0], 1)
    return rv.clip(lower=floor).rename("RV")


# =============================================================================
# 3. HYDROLOGY CORE
# =============================================================================

def eckhardt_filter(y: np.ndarray, a, bfimax) -> np.ndarray:
    """Eckhardt (2005) two-parameter recursive digital filter.
    `a` and `bfimax` may be scalars OR arrays (my E3 time-varying version).
    Strictly causal."""
    y = np.asarray(y, float)
    n = len(y)
    a = np.broadcast_to(np.asarray(a, float), (n,))
    bm = np.broadcast_to(np.asarray(bfimax, float), (n,))
    b = np.empty(n)
    b[0] = min(y[0] * bm[0], y[0])
    for t in range(1, n):
        num = (1.0 - bm[t]) * a[t] * b[t - 1] + (1.0 - a[t]) * bm[t] * y[t]
        den = 1.0 - a[t] * bm[t]
        b[t] = min(max(num / den, 0.0), y[t])          # the two constraints
    return b


def ukih_baseflow(y: np.ndarray, block: int = 5, f: float = 0.9) -> np.ndarray:
    """UKIH / Institute of Hydrology (1980) smoothed-minima method.
    Non-parametric: block minima -> turning points -> linear interpolation.
    Used here only to CALIBRATE BFImax (extension E2)."""
    y = np.asarray(y, float)
    n = len(y)
    starts = np.arange(0, n - block + 1, block)
    idx = np.array([s + int(np.argmin(y[s:s + block])) for s in starts])
    val = y[idx]
    keep = [k for k in range(1, len(val) - 1)
            if f * val[k] <= val[k - 1] and f * val[k] <= val[k + 1]]
    if len(keep) < 3:
        return np.minimum(np.full(n, np.median(y)), y)
    base = np.interp(np.arange(n), idx[keep], val[keep])
    return np.minimum(base, y)


def calibrate_bfimax(y: np.ndarray) -> float:
    """E2: BFImax as the long-run baseflow index implied by UKIH."""
    b = ukih_baseflow(y)
    # NB: hydrology's typical BFI range (0.3-0.9) does NOT transfer. Variance
    # series are far spikier than streamflow -- empirical values land near
    # 0.15-0.30 -- so the floor is set well below the hydrological one.
    return float(np.clip(b.sum() / y.sum(), 0.08, 0.90))


# =============================================================================
# 4. EXTENSION E1 -- MASTER VOLATILITY RECESSION CURVE
# =============================================================================

def detect_shocks(y: np.ndarray, thresh_mult: float = 3.5,
                  lookback: int = 250, spacing: int = 15) -> np.ndarray:
    """Vol-shock dates: RV_t above k x trailing median AND a local maximum."""
    y = np.asarray(y, float)
    med = pd.Series(y).rolling(lookback, min_periods=60).median().to_numpy()
    ev, last = [], -spacing
    for t in range(lookback, len(y) - 1):
        if (y[t] > thresh_mult * med[t]
                and y[t] == y[max(0, t - 2):t + 3].max()
                and t - last >= spacing):
            ev.append(t); last = t
    return np.array(ev, dtype=int)


def master_recession_curve(y: np.ndarray, horizon: int = 30,
                           thresh_mult: float = 3.5, lookback: int = 250,
                           min_events: int = 12):
    """Financial analogue of the hydrologist's master recession curve.

    1. Flag vol shocks: RV_t > k * trailing median RV, and a local maximum.
    2. Stack the forward path of each event, normalised by its own peak.
    3. Cross-event MEDIAN -> the master curve m(tau).
    4. Fit m(tau) = c + (1-c) * exp(-lambda * tau); a = exp(-lambda).

    Fitted from tau >= 1, NOT from the peak: the peak day is an extreme
    order statistic and RV drops discontinuously on day 1. Hydrologists do the
    same thing -- the master recession curve is fitted from the inflection
    point after the storm peak, not the peak itself. The amplitude A is
    therefore estimated, not forced to (1 - c).

    Returns (a, half_life_days, master_curve, n_events, stacked, (c, A, lam))
    """
    y = np.asarray(y, float)
    n = len(y)
    med = pd.Series(y).rolling(lookback, min_periods=60).median().to_numpy()

    events = []
    last = -horizon
    for t in range(lookback, n - horizon):
        if (y[t] > thresh_mult * med[t]
                and y[t] == y[max(0, t - 2):t + 3].max()
                and t - last >= horizon // 2):
            events.append(t)
            last = t
    if len(events) < min_events:              # too few shocks -> safe default
        lam0 = -np.log(0.94)
        return (0.94, np.log(2) / lam0, None, len(events), None,
                (0.0, 1.0, lam0))

    M = np.vstack([y[t:t + horizon + 1] / y[t] for t in events])
    m = np.median(M, axis=0)

    c = float(np.median(m[-6:]))              # asymptotic (structural) floor
    tau = np.arange(1, horizon + 1)
    resid = m[1:] - c
    ok = resid > 1e-4
    if ok.sum() < 5:
        lam, A = -np.log(0.94), max(m[1] - c, 1e-3)
    else:
        # Theil-Sen slope on the log-residual: robust to a few odd events
        x, ylog = tau[ok], np.log(resid[ok])
        slopes = [(ylog[j] - ylog[i]) / (x[j] - x[i])
                  for i in range(len(x)) for j in range(i + 1, len(x))]
        lam = -float(np.median(slopes))
        # Domain constraint: a "shock" that takes >60d to half-decay is not a
        # shock, it is a regime shift; <1d is noise. Without this the slope can
        # collapse to ~0 on early expanding windows and report absurd half-lives.
        lam = float(np.clip(lam, np.log(2) / 60.0, np.log(2) / 1.0))
        A = float(np.exp(np.median(ylog + lam * x)))   # matching intercept

    a = float(np.clip(np.exp(-lam), 0.80, 0.995))
    return a, float(np.log(2) / lam), m, len(events), M, (c, A, lam)


def slow_recession_constant(y: np.ndarray, med_win: int = 22,
                            clip: tuple = (0.90, 0.995)) -> float:
    """BASEFLOW recession constant `a` for the Eckhardt filter.

    IMPORTANT -- this is NOT the post-shock decay rate. Eckhardt's `a` is the
    recession constant of the SLOW store. In hydrology the baseflow constant
    is fitted to extended dry-weather recessions (weeks-months), while storm
    quickflow drains in days; the two differ by an order of magnitude.
    Feeding the *quickflow* decay into `a` makes the filter track the shock it
    is supposed to remove -- the filter cannot separate two components that
    share a decay timescale.

    Estimated as the AR(1) persistence of a median-filtered log RV. The median
    filter annihilates spikes, leaving the regime. Note the rolling median
    induces some autocorrelation of its own, so this is mildly upward-biased;
    `clip` caps it. Do NOT raise med_win far above ~22: as a -> 1 the
    structural state freezes and trivially decorrelates from everything, which
    looks like clean separation but is degenerate.
    """
    lr = np.log(pd.Series(y).rolling(med_win, min_periods=5).median()).dropna()
    v = lr.to_numpy()
    if len(v) < 60:
        return 0.99
    A = np.column_stack([np.ones(len(v) - 1), v[:-1]])
    a = float(np.linalg.lstsq(A, v[1:], rcond=None)[0][1])
    return float(np.clip(a, *clip))


# =============================================================================
# 5. EXTENSION E3 -- REGIME-ADAPTIVE BFImax
# =============================================================================

def dynamic_bfimax(y: np.ndarray, bfi_ref: float, span: int = 250,
                   width: float = 0.30) -> np.ndarray:
    """BFImax_t = floor + (ceil - floor) * regime_percentile_t.
    regime = expanding percentile rank of the 250d median RV. Causal."""
    s = pd.Series(y)
    slow = s.rolling(span, min_periods=60).median()
    rank = slow.expanding(min_periods=250).apply(
        lambda w: (w.iloc[-1] >= w).mean(), raw=False)
    rank = rank.fillna(0.5).to_numpy()
    lo = np.clip(bfi_ref - width / 2, 0.15, 0.85)
    hi = np.clip(bfi_ref + width / 2, 0.20, 0.93)
    return lo + (hi - lo) * rank


# =============================================================================
# 6. THE MODEL  (expanding-window recalibration, no look-ahead)
# =============================================================================

class HydroVol:
    """Separate RV into structural (S) and transient (T) components.

    Parameters a and BFImax are re-estimated every January on an EXPANDING
    window with a 3y burn-in; the filter itself is causal by construction.
    """

    def __init__(self, burn_in_years: int = 4, dynamic_bfi: bool = True):
        self.burn_in_years = burn_in_years
        self.dynamic_bfi = dynamic_bfi
        self.param_log: pd.DataFrame | None = None

    def fit_transform(self, rv: pd.Series) -> pd.DataFrame:
        y = rv.to_numpy(float)
        idx = rv.index
        n = len(y)

        a_arr = np.full(n, 0.94)
        bfi_ref = np.full(n, 0.55)
        log = []

        burn = self.burn_in_years * TRADING_DAYS
        years = pd.Series(idx.year, index=range(n))
        refit_points = [burn] + [i for i in range(burn + 1, n)
                                 if years[i] != years[i - 1]]

        for k, p in enumerate(refit_points):
            hist = y[:p]                                   # expanding, causal
            # E1 gives the QUICKFLOW (shock) timescale -- a desk deliverable,
            # reported but NOT used as the filter's `a`.
            _, hl, _, n_ev, _, _ = master_recession_curve(hist)
            a_hat = slow_recession_constant(hist)     # BASEFLOW constant
            bfi_hat = calibrate_bfimax(hist)                       # E2
            end = refit_points[k + 1] if k + 1 < len(refit_points) else n
            a_arr[p:end] = a_hat
            bfi_ref[p:end] = bfi_hat
            log.append({"date": idx[p], "a": a_hat,
                        "shock_half_life": hl,
                        "regime_half_life": np.log(2) / -np.log(a_hat),
                        "bfimax": bfi_hat, "n_events": n_ev})
        a_arr[:burn] = a_arr[burn]
        bfi_ref[:burn] = bfi_ref[burn]
        self.param_log = pd.DataFrame(log).set_index("date")

        if self.dynamic_bfi:                                       # E3
            bm = np.empty(n)
            for r in np.unique(bfi_ref):
                mask = bfi_ref == r
                bm[mask] = dynamic_bfimax(y, float(r))[mask]
            bm = np.clip(bm, 0.15, 0.93)
        else:
            bm = bfi_ref

        S = eckhardt_filter(y, a_arr, bm)
        T = y - S
        return pd.DataFrame({"RV": y, "S": S, "T": T, "a": a_arr,
                             "BFImax": bm,
                             "TransientRatio": T / np.maximum(y, 1e-12)},
                            index=idx)


# =============================================================================
# 7. FORECAST MODELS + EVALUATION
# =============================================================================

def _ewma(y: np.ndarray, lam: float = 0.94) -> np.ndarray:
    out = np.empty_like(y)
    out[0] = y[0]
    for t in range(1, len(y)):
        out[t] = lam * out[t - 1] + (1 - lam) * y[t]
    return out


def build_features(hv: pd.DataFrame) -> pd.DataFrame:
    """Features are pre-transformed here (regression is plain OLS on them).

    Levels enter in LOGS -- variance is right-skewed over orders of magnitude.
    The transient component enters as a BOUNDED SHARE T/RV, never as log(T):
    the b_t <= y_t constraint makes T exactly zero on ~5% of days, and
    log(0) would hand the OLS a cluster of ~18-sigma outliers. The share is
    also the economically meaningful object -- 'what fraction of today's
    variance is froth' is scale-free and comparable across assets.
    """
    rv, S, T = hv["RV"], hv["S"], hv["T"]
    lg = lambda x: np.log(np.maximum(x, 1e-10))
    f = pd.DataFrame(index=hv.index)
    f["l_ewma"] = lg(pd.Series(_ewma(rv.to_numpy()), index=rv.index))
    f["l_rv_d"] = lg(rv)
    f["l_rv_w"] = lg(rv.rolling(5).mean())
    f["l_rv_m"] = lg(rv.rolling(22).mean())
    f["l_s_d"] = lg(S)
    f["l_s_w"] = lg(S.rolling(5).mean())
    f["l_s_m"] = lg(S.rolling(22).mean())
    tr = (T / np.maximum(rv, 1e-12)).clip(0, 1)
    f["tr_d"] = tr
    f["tr_w"] = tr.rolling(5).mean()
    return f


MODELS = {
    "EWMA (RiskMetrics)": ["l_ewma"],
    "HAR-RV (Corsi 2009)": ["l_rv_d", "l_rv_w", "l_rv_m"],
    "Hydro-HAR (E4)": ["l_s_d", "l_s_w", "l_s_m", "tr_d", "tr_w"],
    "Structural-only (E5)": ["l_s_d", "l_s_w", "l_s_m"],
}


def expanding_ols_forecast(X: pd.DataFrame, target: pd.Series,
                           cols, burn: int = 750, step: int = 21) -> pd.Series:
    """Expanding-window OLS predicting LOG future variance (keeps forecasts
    positive, stabilises the heavy right tail). Refit monthly. Causal."""
    Xv = X[cols].to_numpy(float)                    # already transformed
    yv = np.log(np.maximum(target.to_numpy(float), 1e-12))
    n = len(yv)
    out = np.full(n, np.nan)
    valid = ~np.isnan(Xv).any(1)
    beta = None
    for t in range(burn, n):
        if (t - burn) % step == 0:
            m = valid[:t] & ~np.isnan(yv[:t])
            if m.sum() > 100:
                A = np.column_stack([np.ones(m.sum()), Xv[:t][m]])
                beta = np.linalg.lstsq(A, yv[:t][m], rcond=None)[0]
        if beta is not None and valid[t]:
            out[t] = np.exp(np.r_[1.0, Xv[t]] @ beta)
    return pd.Series(out, index=X.index)


def qlike(actual: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """QLIKE loss -- robust to noise in the variance proxy (Patton 2011)."""
    r = actual / np.maximum(pred, 1e-14)
    return r - np.log(np.maximum(r, 1e-14)) - 1.0


def diebold_mariano(l1: np.ndarray, l2: np.ndarray, lag: int = 20):
    """DM stat with Newey-West HAC variance. Negative => model 1 better."""
    d = l1 - l2
    d = d[np.isfinite(d)]
    n = len(d)
    dm_ = d.mean()
    g0 = np.var(d, ddof=1)
    v = g0
    for k in range(1, lag + 1):
        g = np.cov(d[k:], d[:-k], ddof=1)[0, 1]
        v += 2 * (1 - k / (lag + 1)) * g
    se = np.sqrt(max(v, 1e-16) / n)
    stat = dm_ / se
    from scipy import stats as st
    return float(stat), float(2 * (1 - st.norm.cdf(abs(stat))))


# =============================================================================
# 8. DESK APPLICATION -- VOL-TARGETED SIZING
# =============================================================================

def vol_target_backtest(ret: pd.Series, var_fcst: pd.Series,
                        target_vol: float = 0.10, max_lev: float = 3.0,
                        cost_bps: float = 1.0) -> dict:
    """Size 1/sigma_hat, trade next day, charge linear cost on |dw|."""
    sig = np.sqrt(np.maximum(var_fcst, 1e-12) * TRADING_DAYS)
    w = (target_vol / sig).clip(upper=max_lev).shift(1)
    df = pd.concat([w.rename("w"), ret.rename("r")], axis=1).dropna()
    turn = df["w"].diff().abs().fillna(0.0)
    pnl = df["w"] * df["r"] - turn * cost_bps / 1e4
    eq = (1 + pnl).cumprod()
    ann = pnl.mean() * TRADING_DAYS
    vol = pnl.std() * np.sqrt(TRADING_DAYS)
    dd = (eq / eq.cummax() - 1).min()
    return {"equity": eq, "weights": df["w"], "pnl": pnl,
            "Ann.Return": ann, "Ann.Vol": vol,
            "Sharpe": ann / vol if vol > 0 else np.nan,
            "MaxDD": dd, "Turnover": turn.mean() * TRADING_DAYS,
            "VolTargetErr": abs(vol - target_vol) / target_vol}