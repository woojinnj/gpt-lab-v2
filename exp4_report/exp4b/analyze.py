import json, statistics as st
from pathlib import Path
import matplotlib.pyplot as plt
D = Path(__file__).resolve().parent
R = json.loads((D / "exp4b_results.json").read_text(encoding="utf-8"))
def ms(v): return st.mean(v), st.stdev(v)
cond = {}
for r in R:
    cond.setdefault((r["norm"], r["warmup"]), []).append(r)
print("조건 | 최종 val (평균±sd) | 각 seed | 최소 val | 마지막10 train")
summary = {}
for k in sorted(cond):
    rs = cond[k]
    fv = [r["val"][-1][1] for r in rs]
    mv = [min(v for _, v in r["val"]) for r in rs]
    tr = [sum(r["train"][-10:]) / 10 for r in rs]
    summary[k] = ms(fv)
    print(k, "%.3f±%.3f" % ms(fv), [round(x, 3) for x in fv], "%.3f" % st.mean(mv), "%.3f±%.3f" % ms(tr))
print("\n val 곡선(평균) step:", [s for s, _ in cond[k][0]["val"]][::3])
for k in sorted(cond):
    curves = [[v for _, v in r["val"]] for r in cond[k]]
    avg = [st.mean(c) for c in zip(*curves)]
    print(k, [round(a, 2) for a in avg][::3])
print("\n판정 (차이 > sd 합)")
def cmp(a, b):
    (ma, sa), (mb, sb) = summary[a], summary[b]
    print(a, "vs", b, "diff %.3f, sd합 %.3f ->" % (ma - mb, sa + sb), "차이 있음" if abs(ma - mb) > sa + sb else "차이 없음")
cmp(("Post-LN", 0), ("Pre-LN", 0)); cmp(("Post-LN", 30), ("Pre-LN", 30))
cmp(("Post-LN", 0), ("Post-LN", 30)); cmp(("Pre-LN", 0), ("Pre-LN", 30))
print("\n기울기: 1층/12층 비율 (seed 평균), step별")
for k in sorted(cond):
    rows = []
    for i, (step, _) in enumerate(cond[k][0]["grad"]):
        ratios = [r["grad"][i][1][0] / r["grad"][i][1][-1] for r in cond[k]]
        rows.append((step, round(st.mean(ratios), 2)))
    print(k, rows[::3])
print("\n기울기: 12개 블록 중 최대/최소 (seed 평균)")
for k in sorted(cond):
    rows = []
    for i, (step, _) in enumerate(cond[k][0]["grad"]):
        ratios = [max(r["grad"][i][1]) / min(r["grad"][i][1]) for r in cond[k]]
        rows.append((step, round(st.mean(ratios), 1)))
    print(k, rows[::3])
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
col = {"Post-LN": "#b74030", "Pre-LN": "#17699a"}
for (n, w), rs in sorted(cond.items()):
    for r in rs:
        s = [a for a, _ in r["val"]]; v = [b for _, b in r["val"]]
        ax[0 if w == 0 else 1].plot(s, v, color=col[n], alpha=.8, label=n if r["seed"] == 0 else None)
for a, t in zip(ax, ["No warm-up", "Warm-up 30 steps"]):
    a.set(title=t + " (3 seeds each)", xlabel="Training step", ylabel="Validation loss")
    a.grid(axis="y", alpha=.25); a.legend(frameon=False)
lo = min(a.get_ylim()[0] for a in ax); hi = max(a.get_ylim()[1] for a in ax)
for a in ax: a.set_ylim(lo, hi)
fig.savefig(D / "exp4b_val_loss.png", dpi=170)
print("saved")
