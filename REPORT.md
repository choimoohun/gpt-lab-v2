# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 303 | 3팀 | 이현지 | 미정 |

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

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)
- 구현 기록
  - **병합 방식**: 같은 위치를 두 번 쓰지 않도록, 쌍을 합치면 두 칸 건너뛰었다.
  - **동률 처리**: 등장 횟수가 같은 쌍 중 어떤 것을 먼저 고를지 train의 규칙을 적용했다.
    - `key=lambda p: (counts[p], -p[0], -p[1])`
  - **새 토큰 등록**: ID 쌍 자체가 아니라 두 토큰의 byte를 이어 붙여 사전에 넣었다.
    - `new_bytes = self.id_to_token[pair[0]] + self.id_to_token[pair[1]]`
  - **확인 결과**: tests/test_bpe.py의 17개 테스트가 통과했다. 
- 고민 지점
  - 내가 저장해야 하는 데이터는 무엇인지, 어떤 변수에 어떤 데이터를 저장해서 활용할지 등을 고민해야 했다. 
  - ID pair와 새로운 ID, token bytes의 관계를 계속 그려야 했다.
  
### 2.2 Dataset (`GPTDatasetV1`)·Embedding
- 구현 기록
  - **입력·정답 구성**: `max_length`만큼 입력을 자르고, 정답은 한 칸 뒤에서 시작하도록 잘랐다.
  - **마지막 구간 처리**: 정답의 마지막 토큰까지 존재하는 시작 위치에서만 샘플을 만들도록 `start < len(token_ids) - max_length`로 제한했다.
  - **이동 간격**: 샘플을 만든 뒤 시작 위치를 `stride`만큼 옮겼다.
  - **확인 결과**: `tests/test_dataset.py`의 6개 테스트가 통과했고, 노트북에서 `input[1:] == target[:-1]`가 `True`였다.
  - **Embedding 관찰**: 노트북 예제에서 토큰 벡터 `(2, 4, 8)`와 위치 벡터 `(4, 8)`를 더해 `(2, 4, 8)`의 입력 벡터를 만들었다. 같은 토큰도 위치가 다르면 더한 결과가 달랐다.
- 고민 지점
  - `start`(input 시작 인덱스), `max_length`, `len(token_ids)`의 관계를 잘 생각하고, `input`과 `target`의 범위를 명확히 그릴 수 있어야 했다.

### 2.3 Attention (single-head, causal multi-head)
- 구현 기록 
  - **점수 계산**: `keys`의 마지막 두 축만 바꿔 `queries @ keys.transpose(-2, -1)`로 토큰 쌍의 점수를 계산했다.
  - **미래 위치 차단**: 마스크가 주어지면 `True`인 점수를 softmax 전에 `-inf`로 채웠다. 텐서의 참·거짓을 직접 판단하지 않고 `mask is not None`을 확인했다.
  - **가중치 계산**: 점수를 `sqrt(D)`로 나누고 마지막 축에 softmax를 적용해, 각 토큰이 참고할 위치들의 가중치 합이 1이 되게 했다.
  - **출력과 dropout**: dropout이 있으면 가중합에 사용할 가중치에만 적용하고, 반환하는 가중치는 적용 전 값으로 남겼다. `values`는 전치하지 않고 가중치와 곱했다.
  - **head 분리**: Q, K, V를 `(B, T, H, D)`로 나눈 뒤 `(B, H, T, D)`로 축을 바꿔, Day 4의 attention 함수를 모든 head에 한 번에 적용했다.
  - **미래 위치 차단**: 현재 입력 길이 `T`에 맞춰 마스크를 `[:T, :T]`로 자르고, 칸별 bool 텐서로 변환해 전달했다.
  - **head 결합**: head별 문맥 벡터의 축을 다시 바꾼 뒤 `contiguous().view(B, T, d_out)`로 합치고 `out_proj`를 적용했다.
  - **확인 결과**: `tests/test_attention_practice.py`의 10개 테스트와 `tests/test_attention.py`의 12개 테스트가 통과했다.
- 고민 지점
  - transpose의 의미 파라미터를 입력하는 과정에서 시행착오가 있었다. 마지막 두 축을 기준으로 전치하고자 할 때, 음의 인덱스로 표현할 수 있다는 사실을 배웠다.
  - mask의 기본 타입이 True/False로 바로 판단되지 않는다는 사실을 모른 채, `if mask :`와 같은 형태로 None 검사를 하려고 했다. 오류를 경험한 후, `if mask is None :`의 형태로 수정했다.
  - `view(B, T, H, D)`에서 `H`는 head의 수, `D`는 head 하나의 표현 크기다. 어텐션 계산을 위해 `(B, H, T, D)`로 축을 바꿨다가, 계산 후에는 `(B, T, d_out)`으로 다시 합쳐야 했다.
  - **출력 투영의 역할**: 처음에는 head별 문맥 벡터를 합친 뒤 `out_proj`를 적용하는 단계를 빠뜨렸다. head를 이어 붙이는 것과, 합쳐진 결과를 `out_proj`로 변환하는 것은 별개의 단계임을 확인했다.
### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
- 구현 기록
  - **LayerNorm**: 각 토큰의 마지막 차원에서 평균과 분산을 구했다. `keepdim=True`로 계산 결과의 차원을 유지하고, `unbiased=False`와 `self.eps`를 사용해 정규화한 뒤 `scale`과 `shift`를 적용했다.
  - **FeedForward**: `nn.Sequential`에 `Linear(C, 4C) → GELU → Linear(4C, C)`를 순서대로 연결했다. 토큰별 표현을 변환하면서 입력과 출력의 크기는 같게 유지했다.
  - **TransformerBlock**: `norm1 → attention → dropout`의 결과에 블록 입력을 더하고, 이어서 `norm2 → FeedForward → dropout`의 결과에 첫 번째 덧셈 결과를 더했다.
  0 
  - **GPTModel**: 토큰 임베딩과 위치 임베딩을 더해 블록에 입력했다. 블록 출력은 `final_norm`으로 정돈한 뒤 `out_head`를 거쳐, 각 위치의 다음 토큰 후보별 점수인 logits로 바꿨다. 위치 번호는 입력과 같은 device에 만들어 위치 임베딩 조회에 사용했다.
  - **다음 토큰 loss**: `(B, T, V)` 모양의 logits와 `(B, T)` 모양의 정답을 각각 `(B×T, V)`, `(B×T)`로 펼쳐 `cross_entropy`에 전달했다. logits에는 softmax를 미리 적용하지 않았다.
  - **Greedy 생성**: 매번 마지막 위치의 logits에서 가장 점수가 높은 토큰 하나를 골라 입력 뒤에 붙였다. 모델에 다시 넣을 때는 끝의 `context_size`개 토큰만 사용했다.
  - **확인 결과**: Day 6 자가 점검에서 13개 테스트가 통과했다. 노트북에서는 LayerNorm 출력 평균이 0 근처, 표준편차가 1 근처였고, FFN은 다른 위치의 토큰을 바꿔도 나머지 위치의 출력이 같았다. Day 7 자가 점검에서는 모델·학습 관련 28개 테스트가 통과했다. 노트북에서 학습 전 loss는 5.853으로 `ln(300)`인 5.704 근처였고, 같은 작은 배치를 반복 학습했을 때 loss가 5.850에서 0.003으로 줄었다. Smoke 학습과 greedy 생성도 끝까지 실행했다.
- 고민 지점
  - **Sequential의 역할**: 층마다 직접 호출하는 대신, 층 객체를 실행 순서대로 넣으면 앞 층의 출력이 다음 층으로 전달된다는 점을 이해했다.
  - **숏컷에 더할 입력**: 첫 번째 경로에는 블록의 원래 입력을, 두 번째 경로에는 첫 번째 덧셈 결과를 더해야 했다. `shortcut += ...`는 보관한 입력까지 제자리에서 바꿀 수 있어 새 결과를 `x = shortcut + ...`로 받았다.
  - **모델 출력의 의미**: `final_norm`의 출력은 다음 토큰의 점수가 아니라, 각 위치까지의 문맥을 반영한 내부 표현이다. `out_head`를 거쳐야 어휘의 후보별 점수인 logits가 된다.
  - **위치 번호와 device**: 위치 번호는 위치 임베딩 표에서 벡터를 조회하는 인덱스다. 입력 토큰 번호와 직접 계산되는 것은 아니지만, 두 표에서 조회한 벡터를 더하므로 모델과 입력을 옮긴 device에 맞춰 위치 번호도 만들었다.
  - **작은 배치 반복의 한계**: 같은 배치의 loss가 내려가는 것은 손실 계산·역전파·가중치 갱신이 이어진다는 점검이다. 처음 보는 데이터에도 잘 맞는지는 별도 검증 loss로 확인해야 한다.
### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)
- 사전 학습한 GPT의 기존 파라미터를 동결하고, out_head를 긍정·부정 두 점수를 내는 층으로 교체했다. 새 출력층과 마지막 TransformerBlock, final_norm은 학습 가능하게 했다.
- 분류할 때는 각 문장의 마지막 non-pad 토큰 위치에서 점수를 골랐다. padding 길이만 다른 같은 문장의 선택된 점수가 같음을 확인했다. 모든 토큰이 pad인 입력은 위치 0을 사용하도록 처리했다.
- tests/test_finetune.py의 11개 테스트가 노트북 실행에서 통과했다.


---

## 3. 검증 결과

- **전체 테스트:** 프로젝트 가상환경에서 `.venv/bin/python tools/selfcheck.py --all`을 실행해 84개 통과했다. 노트북에 저장된 Day 8 분류 테스트 결과는 11개 통과다.
- **초기 loss:** 노트북에서 Smoke 모델의 학습 전 loss 5.853을 `ln(300) = 5.704`와 비교했다. 초기 예측이 아직 고르게 분포하는 상태와 비슷한 값이었다.
- **causal mask:** 노트북에서 mask 적용 시 미래 위치의 attention 가중치는 0이었고, 미적용 시에는 미래 위치에도 가중치가 있었다. 뒤쪽 토큰을 바꿔도 앞쪽 출력이 같았다(`True`). 이 관찰은 해당 입력에서 미래 정보를 참조하지 않았다는 점검이다.
- **tiny-batch overfit:** 같은 작은 배치를 200번 학습하는 실험에서 표시된 loss가 첫 step 5.8503에서 마지막 0.0030으로 내려갔다. 학습 계산이 이어지는지 확인한 것이며, 처음 보는 데이터에 대한 성능은 보여주지 않는다.

---

## 4. 규모별 실행

| 규모 | vocab | context | parameter 수 | 측정 step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---|---|---|---|
| Smoke | 300 | 32 | 140,160 | 0 → 60 | 사전 학습 1 epoch, 생성·분류 실행 | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1000 | 64 | 660,224 | 0 → 700 | 사전 학습 5 epoch, 생성·분류 실행 | 7.094 → 5.458 | 7.063 → 5.633 |
| Basic | 3000 | 128 | 2,954,112 | 0 → 600 | 사전 학습 2 epoch와 학습 중 생성 실행; 분류는 미실행 | 8.161 → 6.741 | 8.162 → 6.806 |

- **실행 환경:** 노트북 출력 기준 로컬 Mac, Python 3.13.1·PyTorch 2.15.0·MPS. 위의 전체 테스트는 별도로 프로젝트 `.venv`에서 실행했다.
- **loss 곡선:** [Smoke](data/loss_smoke.png) · [Light](data/loss_light.png) · [Basic](data/loss_basic.png). Light의 측정 step 100/300/500/700에서 train/val loss는 각각 6.290/6.307, 6.263/6.247, 5.885/6.004, 5.458/5.633이었다. Basic은 step 200/400/600에서 7.282/7.303, 7.196/7.231, 6.741/6.806이었다.
- **생성 예시:** 가장 큰 규모인 Basic의 2 epoch 종료 시 출력. prompt `이 영화는`, `generate_text_simple`의 greedy 생성: “이 영화는 영화! 아야.. 이러지. 정말.. 정말 잘 보고...” 문장이 일부 이어졌지만 반복도 나타났다. 자연스러운 문장 생성은 완료 기준이 아니다.
- **감성 분류 조건:** Smoke 사전 학습 checkpoint로 학습 2,000개·검증 500개, 최대 길이 32, 2 epoch; Light 사전 학습 checkpoint로 학습 4,000개·검증 800개, 최대 길이 64, 3 epoch. 기존 가중치를 동결한 뒤 출력층·마지막 블록·`final_norm`을 학습했다. Basic 분류는 실행하지 않았다.
- **감성 분류 loss·정확도:** Smoke는 첫/마지막 측정 step의 train/val loss가 0.700/0.732 → 0.691/0.699, 마지막 epoch의 train/val 정확도가 55.00%/49.69%였다. Light는 0.865/0.812 → 0.549/0.690, 마지막 epoch의 정확도가 77.50%/59.69%였다. 정확도는 전체 데이터가 아니라 설정된 일부 평가 배치(`eval_iter=5`)에서 측정했다. Light 검증 loss는 측정 중 오르내렸으므로 학습 정확도의 상승만으로 일반화 개선을 단정하지 않는다.
- **예측 사례와 해석:** Light에서 “이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!!”는 긍정으로 맞혔고, “개재미없다. 감독의 연출력의 한계”는 긍정으로 잘못 예측했다. Smoke와 Light는 데이터·모델 크기 등 여러 조건이 함께 달라, 정확도 차이를 한 변수의 효과로 해석하지 않는다.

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
