"""실험 4. 첫 배치의 블록 입력 기울기와 150스텝의 훈련 손실을 비교한다.

실행: python exp4_training_dynamics.py
"""
import csv
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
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
    """실험 3과 같은 배치 순서를 두 모델이 공유한다."""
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


def train_step(model, optimizer, inputs, targets, *, measure_inputs):
    block_inputs = []

    def retain_input(block, args):
        x = args[0]
        x.retain_grad()
        block_inputs.append(x)

    optimizer.zero_grad()
    with ExitStack() as hooks:
        if measure_inputs:
            for block in model.trf_blocks:
                hooks.callback(block.register_forward_pre_hook(retain_input).remove)
        logits = model(inputs)
    loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
    loss.backward()
    # x는 [배치, 토큰 위치, 은닉 차원]. 첫 배치 전체의 기울기 L2 노름을 기록한다.
    norms = [x.grad.norm().item() for x in block_inputs]
    optimizer.step()
    return loss.item(), norms


def save_results(gradients, losses):
    for filename, axis_name, series in [
        ("exp4_block_input_gradients.csv", "block", gradients),
        ("exp4_train_losses.csv", "step", losses),
    ]:
        with (ROOT / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow([axis_name, *series])
            for index, values in enumerate(zip(*series.values(), strict=True), 1):
                writer.writerow([index, *values])

    fig, (grad_ax, loss_ax) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for name, color in [("Post-LN", "#b74030"), ("Pre-LN", "#17699a")]:
        profile = gradients[name]
        grad_ax.plot(range(1, len(profile) + 1), profile, marker="o", color=color, label=name)
        loss_ax.plot(range(1, len(losses[name]) + 1), losses[name], color=color, label=name)
    grad_ax.set(title="Before the first update", xlabel="Block number (input to output)",
                ylabel=r"Block input gradient  $\|\partial L / \partial x_\ell\|_2$",
                xticks=range(1, len(gradients["Pre-LN"]) + 1), ylim=(0, None))
    loss_ax.set(title="Next-token prediction", xlabel="Training step", ylabel="Training loss")
    for ax in (grad_ax, loss_ax):
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
    figure = ROOT / "exp4_training_dynamics.png"
    fig.savefig(figure, dpi=180)
    plt.close(fig)
    print(f"그래프 저장: {figure}")


def main():
    tokenizer = BPETokenizer().load(str(ROOT / "data/nsmc_bpe_vocab_smoke.json"))
    cfg = dict(vocab_size=tokenizer.vocab_size, context_length=32, emb_dim=64,
               n_heads=4, n_layers=12, drop_rate=0.0, qkv_bias=False)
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

    gradients, losses = {}, {}
    for name, model in [("Post-LN", post), ("Pre-LN", pre)]:
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0)
        losses[name] = []
        for step, (inputs, targets) in enumerate(batches, 1):
            loss, norms = train_step(model, optimizer, inputs, targets, measure_inputs=(step == 1))
            losses[name].append(loss)
            if step == 1:
                gradients[name] = norms
                print(f"{name} 첫 배치 입력 기울기: {norms}")
        print(f"{name} 마지막 10스텝 평균 손실: {sum(losses[name][-10:]) / 10:.4f}")
    save_results(gradients, losses)


if __name__ == "__main__":
    main()
