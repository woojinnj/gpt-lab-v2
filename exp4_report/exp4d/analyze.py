import json, statistics as st
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = Path(__file__).resolve().parent
runs = json.loads((D / "exp4d_results.json").read_text(encoding="utf-8"))
DEPTHS = sorted({r["layers"] for r in runs})
def sel(L, n): return [r for r in runs if r["layers"] == L and r["norm"] == n]
def ms(v): return st.mean(v), st.stdev(v)
print("== 층수별 (평균±표준편차, seed 3) ==")
for L in DEPTHS:
    for n in ("Post-LN", "Pre-LN"):
        rs = sel(L, n)
        v = ms([r["val"][-1][1] for r in rs]); k = ms([r["kl"] for r in rs])
        g30 = st.mean([dict(r["grad"])[30][0] for r in rs]); g150 = st.mean([dict(r["grad"])[150][0] for r in rs])
        ratio = st.mean([max(dict(r["grad"])[150]) / min(dict(r["grad"])[150]) for r in rs])
        verdict = "문맥 학습" if k[0] >= 0.05 else "빈도에 멈춤"
        print(f"L={L:>2} {n:7}: val {v[0]:.3f}±{v[1]:.3f}  KL {k[0]:.4f}±{k[1]:.4f} [{verdict}]  "
              f"블록1 기울기 @30 {g30:.1e} @150 {g150:.1e}  블록간 max/min@150 {ratio:.1e}  seeds {[round(r['val'][-1][1],3) for r in rs]}")
    a = ms([r["val"][-1][1] for r in sel(L, "Post-LN")]); b = ms([r["val"][-1][1] for r in sel(L, "Pre-LN")])
    print(f"   Post vs Pre: 차이 {abs(a[0]-b[0]):.3f} vs 표준편차합 {a[1]+b[1]:.3f} -> {'차이 있음' if abs(a[0]-b[0]) > a[1]+b[1] else '구분 불가'}")
fig, axes = plt.subplots(1, len(DEPTHS), figsize=(4*len(DEPTHS), 4), sharey=True)
for ax, L in zip(axes, DEPTHS):
    for n, c in (("Post-LN", "tab:red"), ("Pre-LN", "tab:blue")):
        for i, r in enumerate(sel(L, n)):
            s, l = zip(*r["val"]); ax.plot(s, l, color=c, alpha=.6, label=n if i == 0 else None)
    ax.axhline(4.398, color="gray", ls=":", lw=1, label="unigram 4.398")
    ax.set_title(f"{L} layers (lr 3e-3, warm-up 30)"); ax.set_xlabel("step")
axes[0].set_ylabel("validation loss"); axes[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(D / "exp4d_val_loss.png", dpi=110)
