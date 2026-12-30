"""The 18 types as 18 assets. Return is damage dealt against each defending type, minus one."""
import csv
import numpy as np
from scipy.optimize import minimize

rows = lambda f: list(csv.DictReader(open(f)))
names = [t["identifier"] for t in rows("types.csv") if int(t["id"]) <= 18]
hit = np.zeros((18, 18))
for e in rows("type_efficacy.csv"):
    hit[int(e["damage_type_id"]) - 1, int(e["target_type_id"]) - 1] = int(e["damage_factor"]) / 100
mu, cov = (hit - 1).mean(1), np.cov(hit, ddof=0)


def min_risk(target=None):
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    if target is not None:
        cons.append({"type": "eq", "fun": lambda w: w @ mu - target})
    return minimize(lambda w: w @ cov @ w, np.ones(18) / 18, bounds=[(0, 1)] * 18,
                    constraints=cons, method="SLSQP", options={"maxiter": 500, "ftol": 1e-12}).x


frontier = [(m, min_risk(m)) for m in np.linspace(min_risk() @ mu, mu.max(), 70)]
edge, best = max(frontier, key=lambda f: f[0] / np.sqrt(f[1] @ cov @ f[1]))
print(f"edge {edge:.3f}, risk {np.sqrt(best @ cov @ best):.3f}, average single-type risk {np.sqrt(cov.diagonal()).mean():.3f}")
for i in np.argsort(-best):
    if best[i] > 0.01:
        print(f"{names[i]:10s} {best[i]:.1%}")
