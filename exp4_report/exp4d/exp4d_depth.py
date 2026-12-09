"""실험 4d. 층 수 {2,4,6,12} x 정규화(Post/Pre) x seed 3개, 학습률 3e-3, warm-up 30 고정 = 24회.
판정 기준(실행 전 고정): 평균 KL(unigram||모델) >= 0.05 -> '문맥 학습', < 0.05 -> '빈도에 멈춤'.
조건 간 손실 비교: |평균 차이| > 표준편차 합 -> '차이 있음'.
"""
import json, sys, time
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp4b")); sys.path.insert(0, str(HERE.parent / "exp4c"))
import exp4b_2x2 as base
from exp4b_2x2 import ROOT, make_models, train_batches, run
from exp4c_lr import kl_to_unigram
from src.bpe import BPETokenizer
from src.dataset import create_dataloader_v1

DEPTHS = [2, 4, 6, 12]

def main():
    base.LR = 3e-3
    tok = BPETokenizer().load(str(ROOT / "data/nsmc_bpe_vocab_smoke.json"))
    full = (ROOT / "data/nsmc_lm_train.txt").read_text(encoding="utf-8")
    train_text, val_text = full[:20_000], full[20_000:25_000]
    val = list(create_dataloader_v1(val_text, tok, batch_size=16, max_length=32,
                                    stride=32, shuffle=False, drop_last=True))
    ids = torch.tensor(tok.encode(train_text))
    counts = torch.bincount(ids, minlength=tok.vocab_size).double() + 1e-3
    uni_log = (counts / counts.sum()).log().float()
    results = []
    for L in DEPTHS:
        cfg = dict(vocab_size=tok.vocab_size, context_length=32, emb_dim=64,
                   n_heads=4, n_layers=L, drop_rate=0.0, qkv_bias=False)
        for seed in base.SEEDS:
            batches = train_batches(train_text, tok, 32, seed)
            for name, model in make_models(cfg, seed).items():
                t = time.time()
                rec = run(model, batches, val, 30)
                kl, ent = kl_to_unigram(model, val, uni_log)
                rec.update(layers=L, seed=seed, norm=name, kl=kl, ent=ent)
                results.append(rec)
                g = dict(rec["grad"])
                print(f"L={L:>2} seed={seed} {name}: val {rec['val'][-1][1]:.4f} KL {kl:.4f} "
                      f"g1@30 {g[30][0]:.1e} g1@150 {g[150][0]:.1e} ({time.time()-t:.0f}s)", flush=True)
        (HERE / "exp4d_results.json").write_text(json.dumps(results), encoding="utf-8")

if __name__ == "__main__":
    main()
