# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 301호 | 2팀 | 김우진, 이도영, 박재윤 | |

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
### 2.2 Dataset (`GPTDatasetV1`)·Embedding
### 2.3 Attention (single-head, causal multi-head)
### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`):
- 초기 loss와 `ln(vocab_size)` 비교: ____ vs ____
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
- tiny-batch overfit: 초기 loss ____ -> 최종 loss ____ (____ step)

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | | | | | |
| Light | 1000 | 64 | | | | | |
| Basic | 3000 | 128 | | | | | |

- 실행 환경 (로컬 CPU / Colab GPU 등):
- loss curve: (이미지 첨부)
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과):
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):
- 감성 분류 loss, 관찰 정확도, 예측 예시:

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| | | | | |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| | | | |

---

## 7. 회고

- 이해한 개념:
- 남은 질문:
- 다시 구현할 때 확인할 것:
