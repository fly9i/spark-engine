# Fits the acceptance model of the DSpark draft-count choice (serve.rs choose_drafts) from DS41_SPEC_LOG lines
# {t, conf: [every draft's confidence], d: verified, k: accepted}. Draft j (0-based) of a round is an observation when
# all drafts before it were accepted and it was verified (j < d, j <= k): accepted iff j < k.
# The engine's model is P(accept_j | the earlier ones accepted) = sigmoid(conf_j); this fits sigmoid(a * conf_j + b)
# per temperature class (T = 0 / T > 0) by logistic regression, and prints the calibration table (by confidence bin,
# predicted vs observed) before / after, and the log loss.
# usage: python3 spec_calib.py LOG [LOG ...]   (rounds logged with every draft verified, e.g. DS41_SPEC_COST=1,0,0.01,
#        give unbiased observations at every depth)
import json, math, sys
from collections import defaultdict

obs = defaultdict(list)   # class -> [(conf, depth, accepted)]
for path in sys.argv[1:]:
    for line in open(path):
        r = json.loads(line)
        cls = "T0" if r["t"] <= 0 else "T>0"
        for j in range(min(r["d"], r["k"] + 1, len(r["conf"]))):
            obs[cls].append((r["conf"][j], j, j < r["k"]))

sig = lambda x: 1 / (1 + math.exp(-max(-60, min(60, x))))
def nll(data, a, b):
    s = 0.0
    for c, _, y in data:
        p = min(max(sig(a * c + b), 1e-9), 1 - 1e-9)
        s -= math.log(p if y else 1 - p)
    return s / len(data)
def fit(data):
    a, b = 1.0, 0.0
    for _ in range(200):   # Newton steps
        ga = gb = haa = hab = hbb = 0.0
        for c, _, y in data:
            p = sig(a * c + b); e = p - y; w = p * (1 - p)
            ga += e * c; gb += e; haa += w * c * c; hab += w * c; hbb += w
        det = haa * hbb - hab * hab
        if abs(det) < 1e-12: break
        da = (hbb * ga - hab * gb) / det; db = (haa * gb - hab * ga) / det
        a -= da; b -= db
        if abs(da) + abs(db) < 1e-9: break
    return a, b
def table(data, a, b, label):
    bins = defaultdict(lambda: [0, 0.0, 0.0])
    for c, _, y in data:
        p = sig(a * c + b); k = min(int(p * 10), 9)
        bins[k][0] += 1; bins[k][1] += p; bins[k][2] += y
    print(f"  {label}: " + "  ".join(f"[{k/10:.1f},{(k+1)/10:.1f}) n={n} pred {sp/n:.2f} obs {sy/n:.2f}" for k, (n, sp, sy) in sorted(bins.items())))
for cls, data in sorted(obs.items()):
    a, b = fit(data)
    print(f"{cls}: {len(data)} observations, accept rate {sum(y for *_, y in data) / len(data):.3f}")
    print(f"  log loss: engine model {nll(data, 1, 0):.4f}, fitted a={a:.3f} b={b:.3f}: {nll(data, a, b):.4f}")
    table(data, 1, 0, "engine")
    table(data, a, b, "fitted")
    by_d = defaultdict(lambda: [0, 0.0, 0.0])
    for c, j, y in data:
        by_d[j][0] += 1; by_d[j][1] += sig(c); by_d[j][2] += y
    print("  by depth (engine pred / obs): " + "  ".join(f"d{j}: n={n} {sp/n:.2f}/{sy/n:.2f}" for j, (n, sp, sy) in sorted(by_d.items())))
