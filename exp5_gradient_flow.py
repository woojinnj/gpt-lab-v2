"""실험 5. 1~150스텝 전체에서 블록 입력 x의 기울기 흐름과 훈련 손실을 비교한다.

실험 4에서는 1스텝(가중치 업데이트 전)의 블록 입력 기울기만 측정해
훈련 도중 발생하는 앞쪽 층 기울기 소실이 보이지 않았다.
실험 5에서는 동일한 12층 GPT·NSMC 훈련 조건에서 1~150스텝 전체의
블록 입력 기울기 ||∂L / ∂x_ℓ||_2 와 훈련 손실을 함께 기록한다.

실행: python exp5_gradient_flow.py
"""
import csv
import math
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
SEED = 42
STEPS = 150
LEARNING_RATE = 3e-3
COLORS = {"Post-LN": "#b74030", "Pre-LN": "#17699a"}


def configure_korean_font():
    """macOS/Windows/Linux 환경에서 사용 가능한 한글 폰트를 설정한다."""
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    for candidate in ("AppleGothic", "Apple SD Gothic Neo", "Malgun Gothic", "NanumGothic"):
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


def prepare_batches(tokenizer, context_length):
    """실험 4와 동일한 배치 순서를 두 모델이 공유한다."""
    text = (ROOT / "data/nsmc_lm_train.txt").read_text(encoding="utf-8")[:20_000]
    loader = create_dataloader_v1(
        text, tokenizer, batch_size=16, max_length=context_length,
        stride=16, shuffle=True, drop_last=True,
    )
    if len(loader) == 0:
        raise ValueError("학습 텍스트가 한 배치를 만들기에 너무 짧습니다.")
    torch.manual_seed(SEED)
    batches = []
    while len(batches) < STEPS:
        for batch in loader:
            batches.append(batch)
            if len(batches) == STEPS:
                break
    return batches


def train_step(model, optimizer, inputs, targets):
    """한 스텝을 학습하고 모든 블록 입력 x의 기울기 L2 노름을 반환한다."""
    block_inputs = []

    def retain_input(_block, args):
        x = args[0]
        x.retain_grad()
        block_inputs.append(x)

    optimizer.zero_grad()
    with ExitStack() as hooks:
        for block in model.trf_blocks:
            hooks.callback(block.register_forward_pre_hook(retain_input).remove)
        logits = model(inputs)
    loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
    loss.backward()
    norms = [x.grad.norm().item() for x in block_inputs]
    optimizer.step()
    return loss.item(), norms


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


def save_csv(records):
    csv_path = ROOT / "exp5_block_input_gradients.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["step", "model", "block", "input_grad_norm", "train_loss"])
        writer.writerows(records)
    print(f"CSV 저장: {csv_path}")


def save_flow_figure(all_grads, losses):
    """발표용 2패널: 1번 블록 입력 x 기울기(로그 눈금) + 훈련 손실."""
    steps = list(range(1, STEPS + 1))
    fig, (grad_ax, loss_ax) = plt.subplots(1, 2, figsize=(11.5, 4.3), constrained_layout=True)

    for name in ("Post-LN", "Pre-LN"):
        color = COLORS[name]
        block1_grads = [step_norms[0] for step_norms in all_grads[name]]
        grad_ax.plot(steps, block1_grads, color=color, linewidth=2.0, label=name)
        loss_ax.plot(steps, losses[name], color=color, linewidth=2.0, label=name)

    grad_ax.set_yscale("log")
    grad_ax.yaxis.set_major_formatter(FuncFormatter(format_log_tick))
    grad_ax.set(
        title="맨 앞 1번 블록까지 도달한 기울기 크기",
        xlabel="학습 스텝",
        ylabel="기울기 크기 (로그 눈금)",
        xlim=(1, STEPS),
        xticks=[1, 25, 50, 75, 100, 125, 150],
    )
    loss_ax.set(
        title="훈련 손실 변화",
        xlabel="학습 스텝",
        ylabel="훈련 손실",
        xlim=(1, STEPS),
        xticks=[1, 25, 50, 75, 100, 125, 150],
    )

    for ax in (grad_ax, loss_ax):
        style_axis(ax)
        ax.legend(frameon=False, fontsize=10.5)

    out_path = ROOT / "exp5_gradient_flow.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"그래프 저장: {out_path}")


def save_layer_profile_figure(all_grads):
    """보조 2패널: 스텝 진행(1, 10, 150)에 따른 1~12블록 입력 기울기 분포."""
    blocks = list(range(1, 13))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True, constrained_layout=True)

    snapshot_styles = [
        (1, "1스텝 (업데이트 전)", "-", "o", 1.0),
        (10, "10스텝", "--", "s", 0.85),
        (150, "150스텝", ":", "^", 0.85),
    ]

    for ax, name in zip(axes, ("Post-LN", "Pre-LN")):
        color = COLORS[name]
        for step, label, ls, marker, alpha in snapshot_styles:
            profile = all_grads[name][step - 1]
            ax.plot(
                blocks, profile,
                color=color, linestyle=ls, marker=marker, markersize=5,
                linewidth=2.0, alpha=alpha, label=label,
            )
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(format_log_tick))
        ax.set(
            title=f"{name} · 각 블록까지 도달한 기울기",
            xlabel="블록 번호 (앞쪽 1 → 출력 12)",
            xticks=blocks,
        )
        style_axis(ax)
        ax.legend(frameon=False, fontsize=10)

    axes[0].set_ylabel("기울기 크기 (로그 눈금)")

    out_path = ROOT / "exp5_layer_profile.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"그래프 저장: {out_path}")


def main():
    configure_korean_font()
    tokenizer = BPETokenizer().load(str(ROOT / "data/nsmc_bpe_vocab_smoke.json"))
    cfg = dict(
        vocab_size=tokenizer.vocab_size, context_length=32, emb_dim=64,
        n_heads=4, n_layers=12, drop_rate=0.0, qkv_bias=False,
    )
    batches = prepare_batches(tokenizer, cfg["context_length"])

    torch.manual_seed(SEED)
    pre = GPTModel(cfg)
    for module in pre.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    post = deepcopy(pre)
    post.trf_blocks = nn.Sequential(*(PostLNBlock(block) for block in post.trf_blocks))
    post.final_norm = nn.Identity()

    all_grads = {}
    losses = {}
    records = []

    for name, model in (("Post-LN", post), ("Pre-LN", pre)):
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0)
        all_grads[name] = []
        losses[name] = []
        for step, (inputs, targets) in enumerate(batches, 1):
            loss, norms = train_step(model, optimizer, inputs, targets)
            losses[name].append(loss)
            all_grads[name].append(norms)
            for block_idx, grad_norm in enumerate(norms, 1):
                records.append((step, name, block_idx, grad_norm, loss))

        avg_last10 = sum(losses[name][-10:]) / 10
        print(f"\n[{name}] 마지막 10스텝 평균 손실: {avg_last10:.4f}")
        for s in (1, 5, 10, 15, 50, 150):
            g1 = all_grads[name][s - 1][0]
            g12 = all_grads[name][s - 1][-1]
            print(f"  step {s:3d} | loss={losses[name][s - 1]:.4f} | x1={g1:.3e} | x12={g12:.3e} | x12/x1={g12 / g1:,.1f}x")

    save_csv(records)
    save_flow_figure(all_grads, losses)
    save_layer_profile_figure(all_grads)


if __name__ == "__main__":
    main()
