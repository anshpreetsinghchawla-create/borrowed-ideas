"""Ten US sector ETFs placed by how closely they move: calm 2017 against the 2020 crash."""
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf

SECTORS = "XLK XLV XLF XLE XLI XLY XLP XLU XLB XLRE".split()
px = yf.download(SECTORS, start="2016-01-01", end="2021-01-01", auto_adjust=True, progress=False)["Close"]
ret = np.log(px).diff().dropna()


def layout(start, end):
    """Correlation distance, then classical multidimensional scaling to two dimensions."""
    dist = np.sqrt(2 * (1 - ret.loc[start:end].corr().values))
    n = len(dist)
    centre = np.eye(n) - 1 / n
    val, vec = np.linalg.eigh(-0.5 * centre @ dist**2 @ centre)
    return vec[:, -2:] * np.sqrt(np.maximum(val[-2:], 0)), dist


fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), sharex=True, sharey=True)
for ax, (name, a, b) in zip(axes, [("2017", "2017-01-01", "2017-12-31"), ("March 2020", "2020-02-20", "2020-04-15")]):
    pts, dist = layout(a, b)
    off = dist[~np.eye(len(dist), dtype=bool)]
    ax.scatter(*pts.T)
    ax.set_title(f"{name}, mean distance {off.mean():.2f}")
plt.savefig("sectors.png", dpi=150)
