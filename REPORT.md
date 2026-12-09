# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반   | 팀명 | 팀원  | 구현·리뷰 방식 |
|-----|----|-----|----------|
| 303 | 3  | 최무헌 | -        |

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

설명: 텍스트는 BPE로 token ID가 되고, 각 token은 "무슨 token인가"와 "몇 번째 자리인가"를 나타내는 두 벡터를 더한 값으로 바뀐다. TransformerBlock은 attention으로 앞쪽 token의 정보를 모으고 FeedForward로 각 token을 다듬으며, 마지막 층이 다음에 올 수 있는 token마다 점수(logits)를 낸다. 사전 학습은 이 점수로 실제 다음 token을 맞히도록 학습하고, 감성 분류는 마지막 층만 긍정·부정 두 점수를 내도록 바꾼 뒤 padding을 뺀 문장의 마지막 token 출력을 쓴다.

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

- `merge_pair([5, 5, 5], (5, 5), 99)` -> `[99, 5]`: 겹치는 pair는 한 번만 병합.
- toy 입력 `'aaabdaaabac'` merge 순서 `[(101, 101), (101, 102), (260, 261)]`, 새 token `[b'aa', b'ab', b'aaab']`로 손 계산과 일치.
- Smoke vocabulary(5,000자) 학습 0.12초, 어휘 300개 / merge 40개. 한글·영어·숫자 섞인 샘플 3개 round-trip 통과.
- `'한글'` -> UTF-8 bytes `[237, 149, 156, 234, 184, 128]` -> BPE `[296, 238, 188, 132]` (`'한'`은 merge token 하나, `'글'`은 byte 3개로 남음).

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

- 첫 batch에서 `input[1:] == target[:-1]` True.
- stride별 sample 수가 `ceil((n - max_length) / stride)`와 모두 일치 (stride 1: 8,649 / 16: 541 / 32: 271).
- token + position embedding: `(2, 4, 8) + (4, 8)` broadcasting -> `(2, 4, 8)`. 같은 token 7이 위치가 다르면 벡터가 다름(False).
- 같은 문장 `"최고의 영화네요 정말 재밌어요"`(42 byte)가 Smoke vocab에서는 28 token, Light vocab에서는 9 token.

### 2.3 Attention (single-head, causal multi-head)

- `T=3, D=2` 손 계산 예제에서 weight 행 합이 모두 1, 결과가 손 계산과 일치.
- `D=64`에서 scaling 없이 softmax하면 `[0, 0, 0.873, 0, 0.127]`로 한쪽에 쏠리고, `sqrt(D)`로 나누면 `[0.129, 0.102, 0.365, 0.117, 0.287]`.
- multi-head weight shape `(B, H, T, T) = (1, 2, 5, 5)`.
- transpose 후 `view`는 `RuntimeError`, `contiguous()` 후에는 `(2, 4, 15)`로 성공.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

- LayerNorm 출력이 마지막 차원 기준 평균 0, 표준편차 1이고 `nn.LayerNorm`과 일치.
- 위치 0만 바꿨을 때 FFN은 위치 1~3 출력이 같고(True), MHA는 달라짐(False).
- TransformerBlock은 shape를 유지하고, attention(`W_query` grad norm 1.3542)과 FFN(`layers.0` grad norm 5.7125) 양쪽으로 gradient가 흐름.
- greedy 생성: prompt 4 token -> 44 token (`max_new_tokens=40`).

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

- Smoke backbone 기준 학습 parameter 50,050 / 전체 121,090 (마지막 block + final_norm + 새 head만 학습).
- 같은 문장에 pad를 2개 / 8개 붙여 비교: 마지막 non-pad 위치 logits는 같음(True), 교재의 `[:, -1, :]`는 다름(False).

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): **84 passed** (bpe 17, dataset 6, attention_practice 10, attention 12, model·train 28, finetune 11)
- 초기 loss와 `ln(vocab_size)` 비교: **6.012** vs **5.704** (`ln(300)`, Smoke config, random input (4, 16))
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
  - `MultiHeadAttention(d_in=8, d_out=8, num_heads=2)`, T=5, head 0 기준 `causal_mask=True`이면 상삼각이 모두 0, `False`이면 모든 칸에 값이 있음.

    ```text
    causal_mask=True                         causal_mask=False
    [1.000, 0.000, 0.000, 0.000, 0.000]      [0.195, 0.249, 0.189, 0.214, 0.155]
    [0.432, 0.568, 0.000, 0.000, 0.000]      [0.174, 0.228, 0.224, 0.211, 0.164]
    [0.448, 0.283, 0.269, 0.000, 0.000]      [0.218, 0.138, 0.131, 0.161, 0.352]
    [0.228, 0.232, 0.277, 0.263, 0.000]      [0.181, 0.184, 0.220, 0.208, 0.206]
    [0.151, 0.234, 0.270, 0.231, 0.114]      [0.151, 0.234, 0.270, 0.231, 0.114]
    ```

  - 마지막 행은 mask가 있어도 볼 수 있는 위치가 전부라 두 결과가 같음.
  - 미래 token 변경: single-head(T=5, 위치 3~4 변경)에서 위치 0~2 출력 동일 True, MHA(T=8, 위치 5~7 변경)에서 위치 0~4 출력 동일 True.
- tiny-batch overfit: 초기 loss **5.674** -> 최종 loss **0.0030** (**200** step, batch (2, 8), AdamW lr=3e-3)

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 (1 epoch) | 완료 (5,000자, tokens seen 7,808) | 5.750 -> 4.556 | 5.802 -> 4.434 |
| Light | 1000 | 64 | 660,224 | 800 (5 epoch × 160) | 완료 (100,000자, tokens seen 358,912, 약 10초) | 7.094 -> 5.459 | 7.063 -> 5.632 |
| Basic | 3000 | 128 | 2,954,112 | 784 (2 epoch × 392) | 완료 (1,500,000자, tokens seen 1,230,848. BPE 학습 1,908초 + encode 776초 + 학습 46초) | 8.161 -> 6.741 | 8.162 -> 6.805 |

- 실행 환경 (로컬 CPU / Colab GPU 등): 로컬 GPU (NVIDIA GeForce RTX 5070 Laptop GPU, CUDA), Python 3.12.10, torch 2.11.0+cu128
- loss curve:

  | Smoke | Light | Basic |
  |---|---|---|
  | ![Smoke loss](assets/loss_smoke.png) | ![Light loss](assets/loss_light.png) | ![Basic loss](assets/loss_basic.png) |

- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과):
  - Basic, prompt `이 영화는`, greedy(`temperature=0.0`), 40 token
  - 결과: `이 영화는 잘의 미화가 다만이면 이러지게 한다. 이러지지 않는가 나다, 영화.. 이러운영화.. 이러지. / 아가는 드라마. 이`
  - Basic epoch 1 생성은 `가고한가 이해을 너무한가고…`처럼 조각이 반복됐고, epoch 2에서 띄어쓰기·마침표와 `영화`, `드라마`, `정말` 같은 어휘가 나옴.
  - 비교용 Light greedy 결과: `이 영화는는건가 있었다면이 있이거지이 아까가 있는거지 / 작이는건가 있는건가 있는건가 있는건지 / 정말`. Light는 epoch 1~2에서 `이는이는…` 반복만 나왔고, epoch 4~5부터 `정말`, `ㅋㅋ`, `없는` 같은 리뷰 어휘가 나옴.
  - BPE vocabulary 학습이 Basic 전체 시간의 약 70%를 차지했음 (GPU 학습은 46초).
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):

  | backbone | train / val | max_length | epoch | 학습 parameter / 전체 | optimizer |
  |---|---|---:|---:|---|---|
  | Smoke | 2,000 / 500 | 32 | 2 | 50,050 / 121,090 | AdamW lr=5e-4, wd=0.1, batch 16 |
  | Light | 4,000 / 800 | 64 | 3 | 198,402 / 532,482 | AdamW lr=5e-4, wd=0.1, batch 16 |
  | Basic | 4,000 / 800 | 128 | 3 | 445,058 / 2,378,498 | AdamW lr=5e-4, wd=0.1, batch 16 |

- 감성 분류 loss, 관찰 정확도, 예측 예시:
  - Smoke: loss train 0.700 -> 0.691, val 0.732 -> 0.699 / 정확도 train 55.00%, val 49.69% (우연 수준)
  - Light: loss train 0.890 -> 0.562, val 0.825 -> 0.714 (최저 0.678) / 정확도 train 53.75% -> 76.25%, val 53.75% -> 58.75%
  - epoch 3에서 train 정확도는 계속 오르지만 val loss는 0.68~0.73 사이에서 더 내려가지 않음 -> 과적합 시작.
  - Light 예측 예시 (val 앞 5개, 3/5 정답):

    | 정답 | 예측 | 리뷰 |
    |---|---|---|
    | 부정 | 긍정 | 개재미없다. 감독의 연출력의 한계 |
    | 긍정 | 긍정 | 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!! |
    | 부정 | 긍정 | 소주미라클을 만들어라 |
    | 긍정 | 긍정 | 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요.. |
    | 부정 | 부정 | 블랙 코미디가 싫어요. |

  - Basic: loss train 0.872 -> 0.506, val 0.743 -> 0.669 (최저 0.660) / 정확도 train 57.50% -> 76.25%, val 57.81% -> 61.25%
  - Light보다 val loss가 낮고 val 정확도가 2.5%p 높음. 다만 train과 val 정확도 차이(76.25% vs 61.25%)는 여전히 큼.
  - Basic 예측 예시 (같은 val 앞 5개, 4/5 정답):

    | 정답 | 예측 | 리뷰 |
    |---|---|---|
    | 부정 | 부정 | 개재미없다. 감독의 연출력의 한계 |
    | 긍정 | 긍정 | 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!! |
    | 부정 | 부정 | 소주미라클을 만들어라 |
    | 긍정 | 긍정 | 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요.. |
    | 부정 | 긍정 | 블랙 코미디가 싫어요. |

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| dropout을 넘기면 context vector 대신 attention weight가 반환됨 | `scaled_dot_product_attention(q, k, v, dropout=nn.Dropout(...))` | 반환값 shape가 `(B, T, D)`가 아니라 `(B, T, T)` | `dropout(attn_weights) if dropout else attn_weights @ values`에서 `@ values`가 else 쪽에만 걸림 | `(attn_weights if dropout is None else dropout(attn_weights)) @ values`로 수정, `test_attention_practice.py` 10 passed |
| `return_attention_weights=False`인데 tuple이 반환됨 | `mha(x)` | 반환값이 `(context_vec, context_vec)` 형태 tuple | `return a, b if cond else a`가 `(a, (b if cond else a))`로 해석됨 | `return (a, b) if cond else a`로 수정, `test_attention.py` 12 passed |
| greedy 생성이 token을 1개만 붙이고 끝남 | `generate_text_simple(model, idx, max_new_tokens=40, ...)` | 출력 길이가 `T + 40`이 아니라 `T + 1` | `return idx`가 for 루프 안쪽에 들여쓰기됨 | 들여쓰기 수정, prompt 4 token -> 44 token 확인 |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| AI (Claude Code) | REPORT 3~5장 수치를 노트북 출력·`selfcheck --all`·fix commit diff에서 옮겨 정리 | 노트북에서 직접 실행해 결과 출력 | 노트북 셀 출력과 `selfcheck --all` 84 passed 재실행으로 대조 |

---

## 7. 회고

- 이해한 개념: GELU, shortcut 연결, LayerNorm은 층이 깊어져도 학습 신호(기울기)가 앞쪽 층까지 전달되도록 돕는다. 분류에서 "마지막 TransformerBlock만 학습한다"는 어느 층의 가중치를 고칠지에 대한 결정이고, "마지막 token을 쓴다"는 출력 중 어느 위치를 답으로 읽을지에 대한 결정이라 서로 관계가 없다.
- 남은 질문: 직접 학습한 작은 모델로는 감성 분류 정확도가 61%에 머물렀는데, 다시 학습하는 층을 늘리면 정확도가 오를까? 교재는 미리 학습된 GPT-2로 약 97%를 냈으므로, 모델 크기와 다시 학습하는 범위 중 무엇이 이 차이를 만드는지 알고 싶다.
- 다시 구현할 때 확인할 것: 에러 없이 결과만 틀리는 버그는 테스트를 통과하기도 하므로, 작은 입력을 넣고 출력 길이와 값을 직접 확인한다. 예를 들어 `return`이 반복문 안에 있으면 token 40개를 생성하라고 해도 1개만 붙는데, 에러는 나지 않는다.
