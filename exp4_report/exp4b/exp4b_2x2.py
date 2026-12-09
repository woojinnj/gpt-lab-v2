"""실험 4b. 정규화 위치(Post/Pre) x warm-up(없음/30스텝) x seed 3개.
판정 기준(실행 전 고정): 마지막 검증 손실의 평균 차이 > 두 조건 표준편차의 합 이면 '차이 있음'.
"""
import csv, json, sys, time
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]  # 저장소 루트
sys.path.insert(0, str(ROOT))
from src.bpe import BPETokenizer
from src.dataset import create_dataloader_v1
from src.model import GPTModel

OUT = Path(__file__).resolve().parent
SEEDS = [0, 1, 2]
STEPS = 150
LR = 3e-3
WARMUP = 30
EVAL_EVERY = 10
LOG_GRAD_EVERY = 10


class PostLNBlock(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x):
        b = self.block
        x = b.norm1(x + b.drop_shortcut(b.att(x)))
        return b.norm2(x + b.drop_shortcut(b.ff(x)))


def make_models(cfg, seed):
    torch.manual_seed(seed)
    pre = GPTModel(cfg)
    for m in pre.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    post = deepcopy(pre)
    post.trf_blocks = nn.Sequential(*(PostLNBlock(b) for b in post.trf_blocks))
    post.final_norm = nn.Identity()
    return {"Post-LN": post, "Pre-LN": pre}


def train_batches(text, tok, ctx, seed):
    loader = create_dataloader_v1(text, tok, batch_size=16, max_length=ctx,
                                  stride=16, shuffle=True, drop_last=True)
    torch.manual_seed(seed)
    out = []
    while len(out) < STEPS:
        for b in loader:
            out.append(b)
            if len(out) == STEPS:
                break
    return out


@torch.no_grad()
def evaluate(model, val):
    model.eval()
    tot = 0.0
    for x, y in val:
        tot += F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
    model.train()
    return tot / len(val)


def run(model, batches, val, warmup):
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) if warmup else 1.0)
    rec = {"train": [], "val": [(0, evaluate(model, val))], "grad": []}
    for step, (x, y) in enumerate(batches, 1):
        measure = step == 1 or step % LOG_GRAD_EVERY == 0
        inputs = []

        def hook(_, args):
            args[0].retain_grad()
            inputs.append(args[0])

        opt.zero_grad()
        with ExitStack() as hs:
            if measure:
                for blk in model.trf_blocks:
                    hs.callback(blk.register_forward_pre_hook(hook).remove)
            logits = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        loss.backward()
        if measure:
            rec["grad"].append((step, [t.grad.norm().item() for t in inputs]))
        opt.step()
        sched.step()
        rec["train"].append(loss.item())
        if step % EVAL_EVERY == 0:
            rec["val"].append((step, evaluate(model, val)))
    return rec


def main():
    tok = BPETokenizer().load(str(ROOT / "data/nsmc_bpe_vocab_smoke.json"))
    cfg = dict(vocab_size=tok.vocab_size, context_length=32, emb_dim=64,
               n_heads=4, n_layers=12, drop_rate=0.0, qkv_bias=False)
    full = (ROOT / "data/nsmc_lm_train.txt").read_text(encoding="utf-8")
    train_text, val_text = full[:20_000], full[20_000:25_000]
    val = list(create_dataloader_v1(val_text, tok, batch_size=16, max_length=32,
                                    stride=32, shuffle=False, drop_last=True))
    print("val batches:", len(val), flush=True)
    results = []
    for seed in SEEDS:
        batches = train_batches(train_text, tok, 32, seed)
        for warmup in (0, WARMUP):
            models = make_models(cfg, seed)
            for name, model in models.items():
                t = time.time()
                rec = run(model, batches, val, warmup)
                rec.update(seed=seed, warmup=warmup, norm=name)
                results.append(rec)
                print(f"seed={seed} warmup={warmup:>2} {name}: "
                      f"val {rec['val'][-1][1]:.4f} train10 {sum(rec['train'][-10:])/10:.4f} "
                      f"({time.time()-t:.0f}s)", flush=True)
    (OUT / "exp4b_results.json").write_text(json.dumps(results), encoding="utf-8")


if __name__ == "__main__":
    main()
