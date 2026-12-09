import json, statistics as st
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = Path(__file__).resolve().parent
d = json.loads((D / "exp4c_results.json").read_text(encoding="utf-8"))
runs = d["runs"]; print("unigram entropy", round(d["uni_H"], 4), "runs", len(runs))
def grp(lr, norm, wu, key):
    v = [r[key] if key != "val" else r["val"][-1][1] for r in runs
         if r["lr"] == lr and r["norm"] == norm and r["warmup"] == wu]
    return st.mean(v), st.stdev(v), v
LRS = sorted({r["lr"] for r in runs})
print("\n== 최종 검증 손실 / KL(unigram||모델) / 출력 엔트로피 (평균±표준편차, seed 3) ==")
for lr in LRS:
    for norm in ("Post-LN", "Pre-LN"):
        for wu in (0, 30):
            m, s, v = grp(lr, norm, wu, "val"); km, ks, _ = grp(lr, norm, wu, "kl"); em, es, _ = grp(lr, norm, wu, "ent")
            print(f"lr={lr:.0e} {norm:7} wu={wu:>2}: val {m:.3f}±{s:.3f}  KL {km:.4f}±{ks:.4f}  H {em:.3f}  seeds {[round(x,3) for x in v]}")
def cmp(a, b, label):
    d_ = abs(a[0] - b[0]); s = a[1] + b[1]
    print(f"  {label}: 차이 {d_:.3f} vs 표준편차합 {s:.3f} -> {'차이 있음' if d_ > s else '구분 불가'}")
print("\n== 판정 (|평균차| > 표준편차합) ==")
for lr in LRS:
    print(f"lr={lr:.0e}")
    for wu in (0, 30):
        cmp(grp(lr, "Post-LN", wu, "val"), grp(lr, "Pre-LN", wu, "val"), f"Post vs Pre (wu={wu})")
    for norm in ("Post-LN", "Pre-LN"):
        cmp(grp(lr, norm, 0, "val"), grp(lr, norm, 30, "val"), f"{norm} warm-up 0 vs 30")
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
for ax, lr in zip(axes, LRS):
    for norm, c in (("Post-LN", "tab:red"), ("Pre-LN", "tab:blue")):
        for wu, ls in ((0, "-"), (30, "--")):
            for i, r in enumerate([r for r in runs if r["lr"] == lr and r["norm"] == norm and r["warmup"] == wu]):
                s, l = zip(*r["val"])
                ax.plot(s, l, color=c, ls=ls, alpha=.6, label=f"{norm} wu={wu}" if i == 0 else None)
    ax.axhline(4.398, color="gray", lw=1, ls=":", label="unigram 4.398")
    ax.set_title(f"lr = {lr:.0e}"); ax.set_xlabel("step")
axes[0].set_ylabel("validation loss"); axes[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(D / "exp4c_val_loss.png", dpi=110)
