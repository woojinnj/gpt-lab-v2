"""실험 4c. 학습률 {1e-3, 3e-3, 1e-2} x 정규화(Post/Pre) x warm-up(0/30) x seed 3개 = 36회.
추가 측정: 학습 끝난 모델의 출력 분포와 학습 데이터 토큰 빈도(unigram) 분포의 KL.
판정 기준(실행 전 고정, exp4b와 동일): |평균 차이| > 두 조건 표준편차의 합 -> '차이 있음'.
KL 판정(실행 전 고정): 평균 KL(unigram || 모델출력) < 0.05 nat 이면 '빈도 분포와 사실상 같음'.
"""
import json, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "exp4b"))
import exp4b_2x2 as base
from exp4b_2x2 import ROOT, make_models, train_batches, evaluate, run
from src.bpe import BPETokenizer
from src.dataset import create_dataloader_v1

OUT = Path(__file__).resolve().parent
LRS = [1e-3, 3e-3, 1e-2]


@torch.no_grad()
def kl_to_unigram(model, val, uni_log):
    """위치마다 KL(unigram || 모델 예측)을 구해 평균. 모델 예측 엔트로피 평균도 반환."""
    model.eval()
    kls, ents = [], []
    for x, _ in val:
        logp = F.log_softmax(model(x), dim=-1)          # (B,T,V)
        p = logp.exp()
        kls.append((uni_log.exp() * (uni_log - logp)).sum(-1).flatten())
        ents.append(-(p * logp).sum(-1).flatten())
    model.train()
    return torch.cat(kls).mean().item(), torch.cat(ents).mean().item()


def main():
    tok = BPETokenizer().load(str(ROOT / "data/nsmc_bpe_vocab_smoke.json"))
    cfg = dict(vocab_size=tok.vocab_size, context_length=32, emb_dim=64,
               n_heads=4, n_layers=12, drop_rate=0.0, qkv_bias=False)
    full = (ROOT / "data/nsmc_lm_train.txt").read_text(encoding="utf-8")
    train_text, val_text = full[:20_000], full[20_000:25_000]
    val = list(create_dataloader_v1(val_text, tok, batch_size=16, max_length=32,
                                    stride=32, shuffle=False, drop_last=True))
    ids = torch.tensor(tok.encode(train_text))
    counts = torch.bincount(ids, minlength=tok.vocab_size).double() + 1e-3
    uni = counts / counts.sum()
    uni_log = uni.log().float()
    uni_H = -(uni * uni.log()).sum().item()
    print(f"val batches {len(val)}, unigram entropy {uni_H:.4f}", flush=True)

    results = []
    for lr in LRS:
        base.LR = lr
        for seed in base.SEEDS:
            batches = train_batches(train_text, tok, 32, seed)
            for warmup in (0, base.WARMUP):
                models = make_models(cfg, seed)
                for name, model in models.items():
                    t = time.time()
                    rec = run(model, batches, val, warmup)
                    kl, ent = kl_to_unigram(model, val, uni_log)
                    rec.update(lr=lr, seed=seed, warmup=warmup, norm=name, kl=kl, ent=ent)
                    results.append(rec)
                    print(f"lr={lr:.0e} seed={seed} wu={warmup:>2} {name}: "
                          f"val {rec['val'][-1][1]:.4f} KL {kl:.4f} H {ent:.3f} "
                          f"({time.time()-t:.0f}s)", flush=True)
            (OUT / "exp4c_results.json").write_text(
                json.dumps({"uni_H": uni_H, "runs": results}), encoding="utf-8")


if __name__ == "__main__":
    main()
