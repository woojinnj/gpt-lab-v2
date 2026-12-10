"""실험 6. 블록 개수(깊이)에 따른 Post-LN vs Pre-LN 기울기 소실과 훈련 손실 비교.

실험 5는 12층 단일 깊이에서 1~150스텝 변화를 봤기 때문에,
"정말 블록을 많이 쌓을수록 Post-LN만 무너지는가?"를 직접 보여주지 못했다.
실험 6에서는 동일한 데이터·학습률·Warm-up 없는 조건에서
블록 개수(깊이)를 2층부터 24층까지 늘려가며 각 모델을 독립적으로 학습시키고,
  1) 학습 후반(마지막 10스텝 평균) 맨 앞 1번 블록 입력 기울기 크기 ||∂L/∂x_1||_2
  2) 학습 후반(마지막 10스텝 평균) 훈련 손실 (유니그램 빈도 기준선과 비교)
을 다중 시드(평균 + 최소~최대 범위)로 비교한다.

실행 예:
  # 기본 실행 (2~24층, 시드 3개 평균, 약 1.5~2분)
  python exp6_depth_scaling.py

  # 깊이·시드 변경
  python exp6_depth_scaling.py --depths 2 4 6 8 12 24 48 60 --seeds 42 43 44
"""
import argparse
import csv
import math
import time
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import torch
from torch import nn
import torch.nn.functional as F

from src.bpe import BPETokenizer
from src.dataset import create_dataloader_v1
from src.model import GPTModel


ROOT = Path(__file__).resolve().parent
DEFAULT_DEPTHS = [2, 4, 6, 8, 12, 24]
DEFAULT_SEEDS = [42, 43, 44]
DEFAULT_STEPS = 150
DEFAULT_LR = 3e-3
TAIL_WINDOW = 10
GRAD_FLOOR = 1e-30
COLORS = {"Post-LN": "#b74030", "Pre-LN": "#17699a"}
MARKERS = {"Post-LN": "o", "Pre-LN": "s"}


def configure_korean_font():
    """macOS/Windows/Linux 환경에서 사용 가능한 한글 폰트를 설정한다."""
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    for candidate in ("Apple SD Gothic Neo", "AppleGothic", "Malgun Gothic", "NanumGothic"):
        if candidate in available:
            plt.rcParams["font.family"] = candidate
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"


class PostLNBlock(nn.Module):
    """복사한 블록의 구성 요소를 Post-LN 순서로 적용한다."""

    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x):
        b = self.block
        x = b.norm1(x + b.drop_shortcut(b.att(x)))
        return b.norm2(x + b.drop_shortcut(b.ff(x)))


def compute_unigram_entropy(text, tokenizer):
    """문맥을 무시하고 토큰 빈도만 맞출 때의 이론적 크로스엔트로피(유니그램 엔트로피)."""
    ids = tokenizer.encode(text)
    counts = Counter(ids)
    total = len(ids)
    return -sum((c / total) * math.log(c / total) for c in counts.values())


def prepare_batches(text, tokenizer, context_length, steps, seed):
    """동일 시드에서 두 모델이 공유할 미니배치 순서를 생성한다."""
    loader = create_dataloader_v1(
        text, tokenizer, batch_size=16, max_length=context_length,
        stride=16, shuffle=True, drop_last=True,
    )
    if len(loader) == 0:
        raise ValueError("학습 텍스트가 한 배치를 만들기에 너무 짧습니다.")
    torch.manual_seed(seed)
    batches = []
    while len(batches) < steps:
        for batch in loader:
            batches.append(batch)
            if len(batches) == steps:
                break
    return batches


def build_model_pair(cfg, seed):
    """동일한 Xavier 초기 가중치를 공유하는 (Post-LN, Pre-LN) 모델 쌍을 만든다."""
    torch.manual_seed(seed)
    pre = GPTModel(cfg)
    for module in pre.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    post = deepcopy(pre)
    post.trf_blocks = nn.Sequential(*(PostLNBlock(block) for block in post.trf_blocks))
    post.final_norm = nn.Identity()
    return post, pre


def train_and_measure(model, batches, lr, tail_window=TAIL_WINDOW):
    """모델을 학습시키고 1스텝 및 후반부(마지막 tail_window스텝) 기울기·손실을 집계한다."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    first_block = model.trf_blocks[0]
    last_block = model.trf_blocks[-1]
    measure_steps = {1} | set(range(max(1, len(batches) - tail_window + 1), len(batches) + 1))

    losses = []
    step1_x1 = float("nan")
    step1_xL = float("nan")
    tail_x1 = []
    tail_xL = []
    tail_ratios = []
    diverged_step = None

    for step, (inputs, targets) in enumerate(batches, 1):
        should_measure = step in measure_steps
        captured = {}

        def make_hook(key):
            def retain_input(_block, args):
                x = args[0]
                x.retain_grad()
                captured[key] = x
            return retain_input

        optimizer.zero_grad()
        with ExitStack() as hooks:
            if should_measure:
                hooks.callback(first_block.register_forward_pre_hook(make_hook("x1")).remove)
                if last_block is not first_block:
                    hooks.callback(last_block.register_forward_pre_hook(make_hook("xL")).remove)
            logits = model(inputs)

        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        loss_val = loss.item()
        if not math.isfinite(loss_val):
            diverged_step = step
            break

        loss.backward()
        losses.append(loss_val)

        if should_measure:
            x1_norm = captured["x1"].grad.norm().item()
            xL_tensor = captured["xL"] if "xL" in captured else captured["x1"]
            xL_norm = xL_tensor.grad.norm().item()
            ratio = (x1_norm / xL_norm) if (math.isfinite(xL_norm) and xL_norm > 0) else 0.0

            if step == 1:
                step1_x1 = x1_norm
                step1_xL = xL_norm
            if step > len(batches) - tail_window:
                tail_x1.append(x1_norm)
                tail_xL.append(xL_norm)
                tail_ratios.append(ratio)

        optimizer.step()

    if diverged_step is not None or not tail_ratios:
        return {
            "final_loss": float("nan"),
            "final_x1": float("nan"),
            "final_xL": float("nan"),
            "final_ratio": float("nan"),
            "step1_x1": step1_x1,
            "step1_xL": step1_xL,
            "diverged_step": diverged_step,
        }

    return {
        "final_loss": sum(losses[-tail_window:]) / len(losses[-tail_window:]),
        "final_x1": sum(tail_x1) / len(tail_x1),
        "final_xL": sum(tail_xL) / len(tail_xL),
        "final_ratio": sum(tail_ratios) / len(tail_ratios),
        "step1_x1": step1_x1,
        "step1_xL": step1_xL,
        "diverged_step": None,
    }


def style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25)


def format_log_tick(value, _pos):
    if value <= 0:
        return ""
    exp = round(math.log10(value))
    if not math.isclose(math.log10(value), exp, abs_tol=1e-6):
        return ""
    return rf"$\mathsf{{10^{{{exp}}}}}$"


def save_csv(rows, out_path):
    fieldnames = [
        "depth", "seed", "model",
        "final_loss", "final_x1", "final_xL", "final_ratio",
        "step1_x1", "step1_xL", "diverged_step",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV 저장: {out_path}")


def aggregate_by_depth(rows, depths, model_name, key, *, log_stats=False):
    """깊이별 평균과 최소/최대 범위를 계산한다(로그 지표는 기하평균 사용)."""
    means, lows, highs, underflow_flags = [], [], [], []
    for depth in depths:
        vals = [
            r[key] for r in rows
            if r["depth"] == depth and r["model"] == model_name and math.isfinite(r[key])
        ]
        if not vals:
            means.append(float("nan"))
            lows.append(float("nan"))
            highs.append(float("nan"))
            underflow_flags.append(False)
            continue

        if log_stats:
            clamped = [max(v, GRAD_FLOOR) for v in vals]
            underflow_flags.append(all(v <= GRAD_FLOOR for v in vals))
            mean_v = math.exp(sum(math.log(v) for v in clamped) / len(clamped))
            means.append(mean_v)
            lows.append(min(clamped))
            highs.append(max(clamped))
        else:
            underflow_flags.append(False)
            means.append(sum(vals) / len(vals))
            lows.append(min(vals))
            highs.append(max(vals))
    return means, lows, highs, underflow_flags


def save_figure(rows, depths, seeds, unigram_entropy, steps, lr, out_path):
    """발표용 2패널: 블록 개수별 맨 앞 1번 블록 기울기 크기(로그) + 최종 훈련 손실."""
    x_pos = list(range(len(depths)))
    fig, (grad_ax, loss_ax) = plt.subplots(1, 2, figsize=(11.8, 4.4), constrained_layout=True)

    for name in ("Post-LN", "Pre-LN"):
        color = COLORS[name]
        marker = MARKERS[name]

        g_mean, g_low, g_high, g_uf = aggregate_by_depth(
            rows, depths, name, "final_x1", log_stats=True,
        )
        l_mean, l_low, l_high, _ = aggregate_by_depth(
            rows, depths, name, "final_loss", log_stats=False,
        )

        grad_ax.plot(
            x_pos, g_mean, color=color, marker=marker, markersize=6,
            linewidth=2.2, label=name,
        )
        loss_ax.plot(
            x_pos, l_mean, color=color, marker=marker, markersize=6,
            linewidth=2.2, label=name,
        )

        if len(seeds) > 1:
            grad_ax.fill_between(x_pos, g_low, g_high, color=color, alpha=0.16)
            loss_ax.fill_between(x_pos, l_low, l_high, color=color, alpha=0.16)

        # float32 언더플로우(0.0)가 발생한 지점은 표기
        for idx, is_uf in enumerate(g_uf):
            if is_uf:
                grad_ax.annotate(
                    "0 (언더플로우)",
                    xy=(x_pos[idx], g_mean[idx]),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color=color,
                )

    grad_ax.set_yscale("log")
    grad_ax.yaxis.set_major_formatter(FuncFormatter(format_log_tick))
    grad_ax.set(
        title="맨 앞 1번 블록까지 도달한 기울기 크기",
        xlabel="블록 개수 (모델 깊이)",
        ylabel="1번 블록 기울기 크기 (로그 눈금)",
        xticks=x_pos,
        xticklabels=[str(d) for d in depths],
    )

    loss_ax.axhline(
        unigram_entropy, color="#666666", linestyle="--", linewidth=1.3, alpha=0.8,
        label=f"단순 빈도 예측 기준선 ({unigram_entropy:.2f})",
    )
    loss_ax.set(
        title="최종 훈련 손실",
        xlabel="블록 개수 (모델 깊이)",
        ylabel="최종 훈련 손실",
        xticks=x_pos,
        xticklabels=[str(d) for d in depths],
    )

    for ax in (grad_ax, loss_ax):
        style_axis(ax)
        ax.legend(frameon=False, fontsize=10)

    seed_desc = f"시드 {len(seeds)}개 평균·범위" if len(seeds) > 1 else f"시드 {seeds[0]}"
    fig.suptitle(
        f"블록 개수에 따른 Post-LN vs Pre-LN 비교  ({steps}스텝, 고정 학습률 {lr}, {seed_desc})",
        fontsize=12.0, fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"그래프 저장: {out_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="실험 6: 블록 개수(깊이)에 따른 Post-LN vs Pre-LN 기울기 소실 및 훈련 손실 비교",
    )
    parser.add_argument("--depths", type=int, nargs="+", default=DEFAULT_DEPTHS)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    return parser.parse_args()


def main():
    args = parse_args()
    configure_korean_font()

    tokenizer = BPETokenizer().load(str(ROOT / "data/nsmc_bpe_vocab_smoke.json"))
    text = (ROOT / "data/nsmc_lm_train.txt").read_text(encoding="utf-8")[:20_000]
    unigram_entropy = compute_unigram_entropy(text, tokenizer)

    base_cfg = dict(
        vocab_size=tokenizer.vocab_size, context_length=32, emb_dim=64,
        n_heads=4, drop_rate=0.0, qkv_bias=False,
    )

    print("=" * 88)
    print(
        f"[실험 6] 블록 개수별 비교 | depths={args.depths} | seeds={args.seeds} | "
        f"steps={args.steps} | lr={args.lr} | unigram H={unigram_entropy:.4f}",
        flush=True,
    )
    print("=" * 88)
    print(
        f"{'Depth':>5} | {'Seed':>4} | {'Model':>7} | {'Loss':>7} | "
        f"{'x1 (tail)':>10} | {'xL (tail)':>10} | {'x1/xL':>10} | {'Time':>6}",
        flush=True,
    )
    print("-" * 88, flush=True)

    rows = []
    total_t0 = time.time()

    for seed in args.seeds:
        batches = prepare_batches(text, tokenizer, base_cfg["context_length"], args.steps, seed)
        for depth in args.depths:
            cfg = {**base_cfg, "n_layers": depth}
            post, pre = build_model_pair(cfg, seed)

            for name, model in (("Post-LN", post), ("Pre-LN", pre)):
                t0 = time.time()
                metrics = train_and_measure(model, batches, lr=args.lr)
                elapsed = time.time() - t0

                row = {"depth": depth, "seed": seed, "model": name, **metrics}
                rows.append(row)

                if metrics["diverged_step"] is not None:
                    print(
                        f"{depth:>5} | {seed:>4} | {name:>7} | "
                        f"{'NaN@' + str(metrics['diverged_step']):>7} | "
                        f"{'-':>10} | {'-':>10} | {'-':>10} | {elapsed:>5.1f}s",
                        flush=True,
                    )
                else:
                    print(
                        f"{depth:>5} | {seed:>4} | {name:>7} | {metrics['final_loss']:>7.4f} | "
                        f"{metrics['final_x1']:>10.2e} | {metrics['final_xL']:>10.2e} | "
                        f"{metrics['final_ratio']:>10.2e} | {elapsed:>5.1f}s",
                        flush=True,
                    )

    print("-" * 88)
    print(f"전체 완료 (총 {time.time() - total_t0:.1f}초)", flush=True)

    save_csv(rows, ROOT / "exp6_depth_scaling.csv")
    save_figure(
        rows, args.depths, args.seeds, unigram_entropy, args.steps, args.lr,
        ROOT / "exp6_depth_scaling.png",
    )


if __name__ == "__main__":
    main()
