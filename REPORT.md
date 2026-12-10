# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 301호 | 2팀 | 김우진, 이도영, 박재윤 | 각자 브랜치에서 Day별 TODO 구현 후 개념 질문 공유 및 코드 리뷰 |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

`SMOKE_CONFIG` (`batch=2, seq_len=8`) 기준 실제 `shape_trace` 결과:
- `input ids (2, 8)` -> `tok_emb (2, 8, 64)` + `pos_emb (8, 64)` -> `tok + pos (2, 8, 64)` -> `trf_blocks[0..1] (2, 8, 64)` -> `final_norm (2, 8, 64)` -> `out_head(logits) (2, 8, 300)` (파라미터 `140,160`개)

설명:

1. **Q. 사전 학습과 미세 튜닝은 각각 어떤 데이터로 무엇을 학습하는가?**
   - **사전 학습(Pre-training)**: 레이블이 없는 방대한 일반 텍스트 데이터(`nsmc_lm_*.txt`)로 다음 토큰 예측을 학습해 언어의 일반적인 문맥과 패턴을 익힌다.
   - **미세 튜닝(Fine-tuning)**: 특정 목적에 맞게 정답 레이블이 붙은 비교적 소량의 데이터(`nsmc_sentiment_*.jsonl`)로 추가 학습해 긍정/부정 분류나 지시 수행 등 원하는 특정 작업에 맞게 모델을 조정한다.

2. **Q. 레이블 없는 텍스트만으로 사전 학습할 수 있는 이유는 무엇인가?**
   - 텍스트 자체에서 앞부분을 입력(`input`)으로, 바로 다음 토큰(한 칸 뒤로 민 토큰)을 정답(`target`)으로 삼아 문맥을 보고 다음 토큰을 예측할 수 있기 때문이다. 사람이 별도로 정답을 달지 않아도 데이터 자체에서 `(입력, 정답)` 쌍을 자동으로 만들어 학습하는 **자기 지도 학습(Self-supervised Learning)** 방식이다.

3. **Q. 인코더 기반 모델(BERT)과 디코더 기반 모델(GPT)은 무엇이 다른가?**
   - 가장 결정적인 차이는 Attention이 문맥을 참조하는 방향이다. **인코더 기반(BERT)**은 양방향으로 문장 전체(앞·뒤 문맥)를 모두 참조해 문장 이해·분류·빈칸 맞추기에 강하고, **디코더 기반(GPT)**은 `causal mask`로 미래 토큰을 가리고 현재와 이전 토큰만 **인과적(Causal)**으로 참조해 다음 토큰 예측과 텍스트 생성에 특화되어 있다.

4. **Q. GPT는 다음 token 예측만 학습하는데 어떻게 긴 문장을 생성하는가?**
   - 한 번에 다음 토큰 1개를 예측한 뒤, 예측한 토큰을 기존 입력 문장 뒤에 이어 붙여 다시 모델의 입력으로 넣는 과정을 반복한다. 이처럼 자신이 생성한 출력을 다음 단계의 입력으로 되먹이는 **자기 회귀(Autoregressive) 생성** 방식으로 긴 문장을 만든다.

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)
- **`get_pair_counts`**: `zip(ids, ids[1:])`로 인접 쌍을 순회해 빈도를 집계하며, 길이가 0~1인 입력에서도 빈 딕셔너리를 반환하도록 처리했다.
- **`merge_pair`**: 입력 리스트를 제자리에서 수정하지 않고 새 리스트를 생성해 반환한다. 왼쪽부터 스캔하며 매칭 시 `i += 2`로 두 칸을 건너뛰어 `[5, 5, 5]`가 `[99, 5]`로만 병합되게(겹침 치환 방지) 구현했다.
- **`BPETokenizer.train`**: 동률 처리 규칙 `key=lambda p: (counts[p], -p[0], -p[1])`을 지켜 제공 vocabulary와 동일한 병합 순서를 보장했고, `counts`가 비거나 최고 빈도가 2 미만이면 중단한다. 새 토큰 ID(`len(self.id_to_token)`)를 `id_to_token`, `token_to_id`, `merges` 세 곳에 동기화해 `encode`의 `260 + rank` 규칙과 어긋나지 않도록 했다.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding
- **`GPTDatasetV1.__init__`**: `range(0, len(token_ids) - max_length, stride)`로 순회해 `input_chunk = token_ids[i : i + max_length]`, `target_chunk = token_ids[i + 1 : i + max_length + 1]`을 만든다. 끝 범위를 `len(token_ids) - max_length`로 두어 target이 한 칸 뒤로 밀려도 길이가 짧아지거나 인덱스 오류가 나지 않게 했다.
- **Embedding**: `GPTModel.forward`에서 `tok_emb(in_idx)` `(B, T, C)`와 `pos_emb(torch.arange(seq_len, device=in_idx.device))` `(T, C)`를 브로드캐스팅으로 더한다. 위치 인덱스를 반드시 입력과 같은 `device`에 생성해야 MPS/CUDA 환경에서 디바이스 불일치 오류가 나지 않는다.

### 2.3 Attention (single-head, causal multi-head)
- **`scaled_dot_product_attention`**: `(B, T, D)`와 `(B, H, T, D)`에서 공용으로 동작하도록 마지막 두 축만 사용하는 `keys.transpose(-2, -1)`, `keys.shape[-1]`, `dim=-1`을 사용했다. `mask`가 주어지면 softmax 전에 `True` 위치(미래 토큰)를 `-inf`로 채워 softmax 후 가중치가 정확히 `0`이 되게 하고, `sqrt(d_k)`로 스케일링해 내적 분산 증가로 인한 softmax 포화를 막았다. 또한 `dropout`은 `values` 가중합에 쓰는 가중치에만 적용하고, 반환하는 `attn_weights`는 행 합 1을 유지하는 softmax 직후 값을 반환했다.
- **`MultiHeadAttention.forward`**: `(B, T, d_out)`을 곧바로 `(B, H, T, D)`로 `view`하면 토큰과 헤드 차원이 섞이므로, 먼저 `view(B, T, num_heads, head_dim)`으로 나눈 뒤 `transpose(1, 2)`로 `(B, H, T, D)`를 만들었다. `causal_mask=True`일 때는 등록된 `self.mask` 버퍼를 `self.mask.bool()[:T, :T]`로 입력 길이에 맞게 잘라 넘겼다. 결합 시에는 `transpose(1, 2)` 후 메모리 배치를 연속화하는 `contiguous()`를 호출한 뒤 `view(B, T, d_out)`하고 `out_proj`를 통과시켰다.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
- **`LayerNorm.forward`**: 배치 축이 아니라 마지막 feature 축(`dim=-1, keepdim=True`)에 대해 평균과 편향 분산(`unbiased=False`)을 구해 정규화한 뒤 학습 가능한 `scale`, `shift`를 적용했다.
- **`FeedForward`**: `emb_dim -> 4 * emb_dim -> GELU -> emb_dim` 순서의 `nn.Sequential`로 토큰별 독립 비선형 변환을 구성했다.
- **`TransformerBlock.forward`**: `norm1 -> att -> drop_shortcut -> (+ shortcut)`과 `norm2 -> ff -> drop_shortcut -> (+ shortcut)`의 **Pre-LN + Residual** 구조로 구현했다. (별도 심화 실험을 통해 깊은 층에서 Post-LN 대비 Pre-LN이 1번 블록 입력 기울기를 안정적으로 보존함을 확인했다.)
- **`GPTModel.forward` & `calc_loss_batch`**: 모델은 softmax 전 점수인 `logits (B, T, V)`를 그대로 반환하고, `calc_loss_batch`에서 `logits.flatten(0, 1)` `(B*T, V)`와 `target_batch.flatten()` `(B*T,)`로 같은 순서로 펼쳐 `F.cross_entropy`에 전달했다.
- **`generate_text_simple`**: 매 스텝 `idx[:, -context_size:]`로 컨텍스트 길이를 초과하지 않게 자른 뒤 `torch.no_grad()` 안에서 마지막 위치 `logits[:, -1, :]`의 `argmax(..., keepdim=True)`를 구해 `torch.cat(..., dim=1)`로 이어 붙였다.

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)
- **`prepare_for_classification`**: 먼저 모델 전체 파라미터를 `requires_grad = False`로 동결하고, 기존 `out_head.in_features` 크기를 사용해 `out_head`를 `nn.Linear(emb_dim, num_classes)`로 교체했다(기존 weight의 `device`/`dtype` 유지). 그다음 마지막 블록(`trf_blocks[-1]`)과 `final_norm` 파라미터만 `requires_grad = True`로 풀어 분류 태스크에 필요한 상위 표현과 헤드만 학습하게 했다.
- **`last_token_logits`**: GPT는 causal 모델이므로 문장 전체를 참조한 유일한 위치는 마지막 유효 토큰이다. 교재처럼 `logits[:, -1, :]`를 쓰면 오른쪽에 붙은 `<pad>` 위치를 읽어 패딩 길이에 따라 결과가 달라진다. 따라서 `((input_batch != pad_token_id).sum(dim=1) - 1).clamp(min=0)`으로 각 샘플의 마지막 non-pad 인덱스를 계산하고(전부 pad인 샘플은 `0`번 위치로 안전 처리), `logits[torch.arange(B, device=logits.device), last]`로 `(B, num_classes)`를 추출했다.

---

## 3. 검증 결과

- **전체 테스트 결과 (`python tools/selfcheck.py --all`)**: `84 passed in 1.40s` (Day 1~8 전체 통과)
- **초기 loss와 `ln(vocab_size)` 비교**: `5.7639` vs `5.7038` (`SMOKE_CONFIG`, `vocab_size=300`, 무작위 초기화 시 균등 확률에 가까워 이론값 `ln(300)` 부근에서 시작함 확인)
- **causal mask 확인** (`MultiHeadAttention(d_in=8, d_out=8, context_length=16, dropout=0.0, num_heads=2)`, `eval()`):
  - `causal_mask=True` (head 0, `T=5`): 대각선 위쪽(미래 위치)이 모두 `0.000`, 각 행 합 `1.000`
    ```text
    [[1.000, 0.000, 0.000, 0.000, 0.000],
     [0.444, 0.556, 0.000, 0.000, 0.000],
     [0.316, 0.302, 0.382, 0.000, 0.000],
     [0.214, 0.242, 0.352, 0.192, 0.000],
     [0.099, 0.226, 0.242, 0.369, 0.065]]
    ```
  - `causal_mask=False` (head 0, `T=5`): 0번 행이 `[0.198, 0.171, 0.219, 0.165, 0.247]`처럼 미래 위치에도 가중치를 분배함
  - **미래 token 변경 실험**: `(1, 8, 8)` 입력에서 위치 `5..7`을 난수로 변경했을 때 과거 위치 `0..4` 출력이 완전히 동일 (`torch.allclose(..., atol=1e-5) == True`, 최대 오차 `0.00e+00`)
- **tiny-batch overfit**: 초기 loss `5.8503` -> 최종 loss `0.0030` (`200` step, `SMOKE_CONFIG`, batch `(2, 8)`, `AdamW lr=3e-3` — 초기 대비 0.05% 수준으로 수렴하여 forward/backward 및 파라미터 업데이트 정상 확인)

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 (1 ep) | BPE 학습(5천 자) + 사전 학습 + 생성 + 감성 분류 완료 | 5.750 -> 4.556 | 5.802 -> 4.434 |
| Light | 1000 | 64 | 660,224 | 800 (5 ep) | 제공 vocab(10만 자) + 사전 학습 + 생성 + 감성 분류 완료 | 7.094 -> 5.458 | 7.063 -> 5.633 |
| Basic | 3000 | 128 | - | - | 미실행 (Light까지 전체 파이프라인 검증 완료, Python 단순 BPE 150만 자 학습 시간 여건으로 생략) | - | - |

- **실행 환경**: 로컬 macOS (Apple Silicon GPU, `device=mps`), Python `3.12.16` (`conda` `gpt-lab`), PyTorch `2.15.0` (Smoke 4.8초, Light 인코딩 7.7초 + 학습 11.5초)
- **loss curve**:

  ![Smoke loss curve](docs/images/loss_smoke.png)
  ![Light loss curve](docs/images/loss_light.png)

- **완료한 가장 큰 규모(Light)의 생성 예시** (`prompt="이 영화는"`, `max_new_tokens=40`):
  - `greedy (temperature=0.0)`:
    `이 영화는건가 있는 ㅇ 정말 개도 아쉬이 없는거지않는 OOO이 있는 OOO이 없는건 정말`
  - `T=0.8`:
    `이 영화는 이해 보고작.. 붘우고 금리픬기게 돈실우이유적 어로 비은 시나는성한 인에 대 성인`
  - `T=0.8, top-k=20`:
    `이 영화는요?..... 연기는 어떴도 영화.... OO 시는게 어떸이 있는 어로는 지리는는 발에 대한....`
  - 관찰: 소규모 데이터(10만 자)와 작은 모델이라 유창한 문장은 아니지만 `영화`, `연기는`, `정말` 등 리뷰 도메인 어휘가 생성되며, greedy에서 나타나는 구절 반복이 `temperature=0.8, top_k=20`에서 완화됨.
- **감성 분류 실행 조건**:
  - **Smoke 검증**: `data/smoke_ckpt.pth`, train 2,000 / val 500, `max_length=32`, 2 epochs, `lr=5e-4`, 학습 파라미터 `50,050 / 121,090` (전체 val loss `0.705`, val acc `50.20%`). 패딩 불변성 테스트에서 `last_token_logits`는 `True`, 교재의 `[:, -1, :]`는 `False`임을 확인.
  - **Light 본 실행**: `data/light_ckpt.pth`, train 4,000 / val 800, `max_length=64`, `batch_size=16`, 3 epochs, `AdamW(lr=5e-4, weight_decay=0.1)`, 학습 파라미터 `198,402 / 532,482` (마지막 block + `final_norm` + `out_head`).
- **감성 분류 loss, 관찰 정확도, 예측 예시 (Light)**:
  - Loss 변화: Train `0.730 -> 0.581` / Val `0.761 -> 0.688` (전체 validation 800개 기준 loss `0.684`)
  - 관찰 정확도: Epoch별 Train `65.00% -> 70.00% -> 68.75%`, Val `52.50% -> 59.38% -> 57.50%` (전체 validation 800개 기준 **`59.25%`**)
  - 예측 예시 (`val_rows[:5]`):
    - `정답 부정 | 예측 긍정 | 개재미없다. 감독의 연출력의 한계`
    - `정답 긍정 | 예측 긍정 | 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!!`
    - `정답 부정 | 예측 긍정 | 소주미라클을 만들어라`
    - `정답 긍정 | 예측 긍정 | 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요..`
    - `정답 부정 | 예측 긍정 | 블랙 코미디가 싫어요.`

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| `No module named pytest` / `No module named 'torch'` | `python3 tools/selfcheck.py --all` | 시스템 기본 Python 3.13에서 실행되어 의존성 미인식 | `gpt-lab` conda 환경이 활성화되지 않은 상태에서 실행 | `conda run -n gpt-lab python tools/selfcheck.py --all`로 실행해 84개 테스트 정상 실행 확인 |
| `RuntimeError: view size is not compatible with input tensor's size and stride` | `MultiHeadAttention` 내 `(2, 3, 4, 5).transpose(1, 2).view(2, 4, 15)` | `transpose(1, 2)` 직후 `is_contiguous() == False` | `transpose`가 실제 메모리를 재배열하지 않고 stride만 변경해 `view` 불가 | `context_vec.transpose(1, 2).contiguous().view(B, T, self.d_out)`로 수정 후 `test_attention.py` 통과 |
| 패딩 길이에 따라 분류 logits가 달라짐 (`test_uses_last_non_pad_position` 실패 가능 패턴) | `[[5, 6, 7, 0, 0, 0]]` vs `[[5, 6, 7, 0, 0, 0, 0, 0]]` | `logits[:, -1, :]` 사용 시 뒤쪽 `<pad>` 위치를 읽어 `allclose == False` | 샘플별 유효 길이가 다른데 시퀀스 맨 끝 인덱스 `-1`을 고정 참조 | `last_token_logits`에서 `((input_batch != pad_token_id).sum(dim=1) - 1).clamp(min=0)`으로 마지막 non-pad 위치를 선택해 `test_finetune.py` 및 Smoke 패딩 불변성(`True`) 통과 |
| Post-LN 심화 실험 시 6층 이상에서 손실 정체 (`~4.41`) | 블록 수 6~24층 GPT (`exp6_depth_scaling.py`) | 1번 블록 입력 기울기가 `10^-2`에서 `10^-14` 수준으로 급감 | Post-LN은 잔차 덧셈 뒤에 LayerNorm 미분이 곱해져 깊은 층에서 기울기 전달이 약화 | Pre-LN 구조(`TransformerBlock`)에서는 24층까지 기울기 `10^-2` 유지 및 손실 `3.47` 이하 수렴 확인 |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 『밑바닥부터 만들면서 배우는 LLM』 1~6장 | BPE 개념, 슬라이딩 윈도 Dataset, Causal Multi-Head Attention, LayerNorm/GELU/TransformerBlock, 사전 학습·분류 미세 튜닝 구조, Pre-LN vs Post-LN(153쪽) | 각 Day 시작 전 해당 장을 먼저 읽고 tensor shape 흐름을 정리 | Day별 `tools/selfcheck.py --day N` 테스트 및 개념 질문 점검 |
| `HINTS.md` (필요 시 1~2단계) | `MultiHeadAttention`의 `contiguous()` 필요성, `last_token_logits`의 `clamp(min=0)` 및 고급 인덱싱 방식 확인 | docstring의 기대 shape와 불변조건을 먼저 읽고 수식·shape 검토 | 작은 텐서(`short`/`longer`, all-pad 입력)로 직접 결과 비교 및 `pytest` 통과 확인 |
| AI (Antigravity) | Day 8 `prepare_for_classification`, `last_token_logits` 구현 및 전체 검증/Smoke·Light 실험 실행, `REPORT.md` 수치 정리 | Day 1~7 구현 완료 및 Pre-LN vs Post-LN 심화 실험 완료 후 남은 과제 요구사항 점검 | `conda run -n gpt-lab python tools/selfcheck.py --all` (84 passed), `shape_trace`, Smoke/Light 학습·생성·감성 분류 및 패딩 불변성 직접 실행으로 수치 검증 |
| 논문 (Xiong et al., 2020) | *On Layer Normalization in the Transformer Architecture* Figure 1 및 Pre-LN vs Post-LN 역전파 경로 | 교재 153쪽의 "Post-LN은 종종 훈련 진행을 어렵게 만든다" 문구에 대한 의문 제기 | `exp6_depth_scaling.py`로 2~24층 Post-LN vs Pre-LN 동일 조건 실험 후 기울기·손실 비교 |

---

## 7. 회고

- **이해한 개념**:
  - 문자열이 UTF-8 바이트 → BPE 병합 토큰 → 1칸 밀린 `(input, target)` 쌍 → 임베딩 → Causal Multi-Head Self-Attention → Pre-LN TransformerBlock → `logits` → `cross_entropy`로 이어지는 GPT 전체 파이프라인을 직접 구현하며 각 단계의 shape과 불변조건을 몸으로 이해했다.
  - 특히 Causal Mask가 미래 토큰의 영향을 완전히 차단하는 원리, `LayerNorm`의 위치(Pre-LN vs Post-LN)가 깊은 모델의 역전파 기울기 흐름과 학습 안정성에 미치는 결정적 차이, 그리고 사전 학습 백본을 동결하고 `out_head`와 마지막 유효 토큰 위치만 활용해 감성 분류로 재사용하는 전이 학습 구조를 명확히 체감했다.
- **남은 질문**:
  - Python 단순 루프 기반 BPE를 우선순위 큐나 C/Rust 기반으로 최적화하면 Basic(150만 자) 이상의 대규모 코퍼스에서는 학습·인코딩 속도가 얼마나 단축되는가?
  - 감성 분류에서 모델 크기와 사전 학습 데이터가 커질 때, 마지막 블록만 미세 튜닝하는 방식과 전체 파인튜닝/LoRA 방식의 정확도·과적합 차이는 어떻게 나타나는가?
- **다시 구현할 때 확인할 것**:
  - `MultiHeadAttention`의 head 분리(`view -> transpose`)와 결합(`transpose -> contiguous -> view`) 순서, `mask[:T, :T]` 슬라이싱.
  - `tokenizer` 어휘 수와 모델 `vocab_size` 일치 여부(`assert_vocab_match`) 및 위치 인덱스·교체한 `out_head`의 `device` 일치 여부.
  - 패딩이 포함된 분류 배치에서 마지막 위치 `[:, -1, :]`가 아닌 마지막 non-pad 위치를 안전하게(`clamp(min=0)`) 추출하는지 여부.
