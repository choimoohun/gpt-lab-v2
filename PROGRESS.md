# mini GPT 진행 지도

이 문서는 Day 순서대로 **무엇을 읽고, 실행하고, 관찰하고, 기록할지** 찾는 길잡이다. 체크박스는 진행 메모이며 테스트 통과나 실험 완료의 독립적인 증거가 아니다. Day는 날짜가 아니라 학습 순서다.

## 전체 동작 구조

아래는 **구현할 동작의 흐름**이며, 현재 모든 단계가 실행된다는 뜻은 아니다. 큰 상자 세 개는 각 단계가 존재하는 이유를 보여 준다.

```mermaid
flowchart TB
    subgraph PREP["1. 텍스트를 모델의 입력과 정답으로 바꾸기"]
        direction LR
        A["NSMC 사전 학습 텍스트"] --> B["BPE 토큰화<br/>문자열 → 토큰 ID"] --> C["슬라이딩 윈도<br/>입력 X / 한 칸 뒤 정답 Y"]
    end

    subgraph GPT["2. GPT가 다음 토큰 점수를 계산하기"]
        direction LR
        D["토큰 임베딩 + 위치 임베딩"] --> E["TransformerBlock × N<br/>정규화 → 미래를 가리는 어텐션 → 입력 더하기<br/>정규화 → FeedForward → 입력 더하기"]
        E --> F["최종 정규화"] --> G["출력 머리<br/>각 위치의 다음 토큰 점수"]
    end

    subgraph PATHS["3. 세 가지 사용 경로"]
        direction LR
        subgraph TRAIN["사전 학습 · Day 7~8"]
            direction TB
            H["점수와 정답 Y 비교<br/>loss 계산"] --> I["역전파로 가중치 갱신<br/>검증 데이터의 loss도 관찰"] --> J["사전 학습된 GPT"]
        end
        subgraph GENERATE["문장 생성 · Day 7"]
            direction TB
            K["프롬프트 입력"] --> L["사전 학습된 GPT로 매번 점수 계산<br/>마지막 위치에서 선택·붙이기 반복"] --> M["토큰을 글자로 복원"]
        end
        subgraph CLASSIFY["감성 분류 · Day 8"]
            direction TB
            N["출력 머리를 긍정·부정용으로 교체<br/>일부 층만 다시 학습"] --> O["레이블 있는 리뷰 입력<br/>마지막 유효 토큰의 점수 선택"] --> P["분류 loss로 학습<br/>정확도로 평가"]
        end
    end

    C --> D
    G --> H
    C -->|정답 Y| H
    J --> K
    J --> N
```

사전 학습은 모든 위치의 다음 토큰을 맞히며, 검증 데이터는 가중치 갱신에 쓰지 않는다. 생성은 프롬프트를 GPT에 다시 넣어 점수를 계산하고 **마지막 위치**의 예측을 이어 붙이는 과정을 반복한다. 분류는 사전 학습한 GPT의 출력 머리를 바꿔 패딩을 제외한 **마지막 유효 토큰**으로 리뷰를 판별한다. 두 경로는 사전 학습 모델에서 갈라지며, 분류용으로 바꾼 모델을 그대로 다음 토큰 생성에 쓰지는 않는다.

## 지금 위치와 Day별 작업 순서

**현재 위치 — Day 1 노트북 실습 전:** 실행 환경과 데이터는 준비했다. Day 1 개념 학습을 마치고 `selfcheck` 질문의 답을 [1장 학습 노트](study/01-llm-gpt.md)에 정리했다. 노트북 시각화 관찰과 Day 1 마무리 확인은 아직 체크되지 않았다. `src/`의 구현 TODO와 학습·생성·분류 결과 확인은 이후 Day의 작업이다. **Day 1 전체 또는 과제 전체가 완료된 것은 아니다.**

| 순서 | 하는 일 | 볼 자료와 확인할 것 |
| --- | --- | --- |
| 1. 개념 학습 | 이번 Day의 계산이 왜 필요한지 이해하고 예상 질문을 적는다. | 교재가 없으므로 [학습 주제 지도](study/00-overview.md)와 해당 장 학습 노트, [README.md](README.md)의 범위를 본다. 별도 과제 문서가 있다면 해당 Day 지시도 확인한다. |
| 2. 노트북 미리보기 | [gpt-lab.ipynb](gpt-lab.ipynb)의 해당 Day 설명과 예제를 읽고 결과를 예상한다. | `src/` TODO를 호출하는 셀은 **아직 실행할 수 없다.** 독립적인 제공 예제만 먼저 실행할 수 있다. |
| 3. 코드 구현 | 이번 Day의 `src/` TODO를 직접 작성한다. | TODO docstring과 관련 테스트를 본다. **Day 1에는 구현이 없고 Day 2부터 시작한다.** |
| 4. 노트북 실습·검증 | 구현한 코드를 바탕으로 해당 Day의 노트북 셀과 `selfcheck`를 실행한다. | **노트북 실습의 대부분은 이 단계다.** 테스트와 개념 질문을 확인하고 예상·실제를 비교한다. Day 7~8에는 학습·검증 loss와 분류 결과도 관찰한다. |
| 5. 기록·다음 Day | Day별 `selfcheck` 개념 답은 [DAY_CHECKS.md](DAY_CHECKS.md)에, 구현 판단과 실제 관찰·실험 결과는 [REPORT.md](REPORT.md)에 남긴다. | 현재 Day의 TODO·테스트·개념 질문을 확인한 뒤 다음 Day로 간다. |

**자료 역할:** [장별 학습 노트](study/00-overview.md)는 교재 개념을 공부하는 곳, [DAY_CHECKS.md](DAY_CHECKS.md)는 Day별 `selfcheck` 질문과 답을 찾는 곳, `src/`는 구현하는 곳, 노트북은 그 구현을 실행하고 관찰하는 곳, [REPORT.md](REPORT.md)는 실제 결과와 판단을 남기는 곳이다. Day 1 답은 기존 [1장 학습 노트](study/01-llm-gpt.md)에 두고 `DAY_CHECKS.md`에서 연결한다. 노트북 전체를 실행하려면 앞선 Day의 TODO도 필요하다. 막히면 테스트 실패 메시지 → 작은 입력으로 직접 확인 → [HINTS.md](HINTS.md)의 해당 힌트를 1단계부터 본다. README의 완료 기준은 Day 8까지의 구현·검증·실행·보고를 포함한다.

### 실험 기록의 작은 규칙

- **질문부터:** 무엇을 확인하려는지, 어떤 결과를 예상하는지 먼저 적는다.
- **비교는 공정하게:** 핵심 비교에서는 데이터, 실행 조건, 측정 지점을 가능한 한 같게 두고 비교하려는 조건만 바꾼다. 바뀐 조건과 이유를 함께 기록한다.
- **결과는 있는 그대로:** 학습·검증 loss를 측정한 지점마다 살펴보고, 예상과 달랐던 구간도 남긴다. 테스트 통과는 동작 확인이지 학습 결과의 해석을 대신하지 않는다.
- **보고서는 증거로:** 실행하지 않은 실험이나 확인하지 않은 성능을 채우지 않는다. 불가능했던 실행은 이유·환경·마지막 관찰을 적는다.

모든 개념을 비교 실험할 필요는 없다. 아래 **핵심 관찰**에 우선 시간을 쓰고, 하이퍼파라미터 전수 탐색이나 높은 정확도 달성은 목표로 삼지 않는다.

## Day 1 — GPT가 무엇을 학습하는지 잡기

- [x] **개념 학습:** [1장 학습 노트](study/01-llm-gpt.md)와 과제 문서 7.1절(있다면)로 다음 토큰 예측·사전 학습·분류 미세 튜닝의 큰 그림을 잡는다. 아직 Day 2~8의 계산을 모두 알 필요는 없다.
- [ ] **노트북 실습:** [Day 1 안내](gpt-lab.ipynb)에 연결된 외부 시각화에서 다음 토큰 후보·확률 변화를 관찰한다. 이 Day에는 TODO와 테스트가 없다.
- [x] **마무리 확인:** `python tools/selfcheck.py --day 1`의 질문을 코드 없이 설명하고 [DAY_CHECKS.md](DAY_CHECKS.md)에서 연결한 기존 답과 비교한다. 노트북에서 새로 관찰한 점만 필요하면 1장 학습 노트에 덧붙인다. [REPORT.md](REPORT.md)의 ‘전체 흐름’은 이후 구현·실행 결과와 연결할 때 작성한다.

## Day 2 — 글을 BPE 토큰으로 바꾸기

- [x] **개념 학습:** [2장 학습 노트](study/02-text-data.md)의 토큰·ID·BPE(2.1~2.5)를 보고, 병합 규칙이 무엇을 배우는지 설명한다.
- [x] **노트북 미리보기:** Day 2의 작은 문자열과 예상 병합 결과를 읽는다. 병합 함수를 호출하는 셀은 구현 뒤에 실행한다.
- [x] **코드 구현:** [`src/bpe.py`](src/bpe.py)의 `get_pair_counts`, `merge_pair`, `BPETokenizer.train` 병합 루프를 작성한다.
- [ ] **검증·기록:** 노트북 결과와 `python tools/selfcheck.py --day 2`를 확인하고 [REPORT.md](REPORT.md)의 ‘핵심 구현 — BPE’에 판단·근거를 남긴다. 큰 학습 실험은 아직 필요하지 않는다.

## Day 3 — 다음 토큰을 맞히는 데이터 만들기

- [ ] **개념 학습:** [2장 학습 노트](study/02-text-data.md)의 입력·정답 쌍과 토큰/위치 임베딩(2.6~2.8)을 본다.
- [ ] **노트북 미리보기:** Day 3의 짧은 토큰 열에서 입력과 정답이 한 칸 어긋나는 모양을 직접 적어 본다. 배치 확인 셀은 구현 뒤에 실행한다.
- [ ] **코드 구현:** [`src/dataset.py`](src/dataset.py)의 `GPTDatasetV1.__init__` 슬라이딩 윈도 루프를 작성한다.
- [ ] **검증·기록:** 노트북 결과와 `python tools/selfcheck.py --day 3`을 확인하고 [REPORT.md](REPORT.md)의 ‘핵심 구현 — Dataset·Embedding’에는 Dataset의 슬라이딩 윈도 구현 판단을 남긴다. 임베딩은 노트북에서 관찰하고, GPT 모델에 연결하는 구현은 Day 7에 한다.

## Day 4 — 한 번의 어텐션 계산 이해하기

- [ ] **개념 학습:** [3장 학습 노트](study/03-attention.md)에서 어텐션의 점수·가중치와 미래 위치 차단(3.1~3.4, 3.5.1)을 본다.
- [ ] **노트북 미리보기:** Day 4의 작은 행렬 예제에서 점수와 softmax 가중치를 손으로 예상한다. 어텐션 함수를 호출하는 셀은 구현 뒤에 실행한다.
- [ ] **코드 구현:** [`src/attention_practice.py`](src/attention_practice.py)의 `scaled_dot_product_attention`을 작성한다.
- [ ] **검증·기록:** 노트북 결과와 `python tools/selfcheck.py --day 4`를 확인하고 가려진 위치의 가중치와 출력 의미를 [REPORT.md](REPORT.md)의 ‘핵심 구현 — Attention’에 적는다.

## Day 5 — 여러 head와 미래 정보 차단 확인하기

- [ ] **개념 학습:** [3장 학습 노트](study/03-attention.md)에서 dropout과 여러 head(3.5.2~3.6)의 역할을 구분한다.
- [ ] **노트북 미리보기:** Day 5의 head 분리·결합 모양을 따라가고, 미래 토큰만 바꾸면 과거 출력은 같을 것이라는 예상을 적는다. 독립적인 `transpose` 예제는 먼저 실행할 수 있다.
- [ ] **코드 구현:** [`src/attention.py`](src/attention.py)의 `MultiHeadAttention.forward`를 작성한다.
- [ ] **검증·기록:** 미래 토큰 변경 셀과 mask 전·후 가중치, `python tools/selfcheck.py --day 5`를 확인한다. 예상·실제 출력·이유를 [REPORT.md](REPORT.md)의 ‘검증 결과 — causal mask’에 남긴다.

## Day 6 — GPT의 반복 블록 조립하기

- [ ] **개념 학습:** [4장 학습 노트](study/04-gpt-model.md)에서 LayerNorm·FeedForward·shortcut·TransformerBlock(4.1~4.5)의 역할을 본다.
- [ ] **노트북 미리보기:** Day 6의 블록 경로를 따라가며 입력·출력 모양을 예상한다. 블록·정규화 셀은 구현 뒤에 실행한다.
- [ ] **코드 구현:** [`src/model.py`](src/model.py)의 `LayerNorm.forward`, `FeedForward`의 `self.layers`, `TransformerBlock.forward`를 작성한다.
- [ ] **검증·기록:** 노트북 결과와 `python tools/selfcheck.py --day 6`을 확인하고 연결 순서를 [REPORT.md](REPORT.md)의 ‘핵심 구현 — Block·GPT’에 남긴다. 대규모 제거 실험은 필수가 아니다.

## Day 7 — GPT 학습과 생성까지 연결하기

- [ ] **개념 학습:** [4장](study/04-gpt-model.md)의 GPT·생성(4.6~4.7)과 [5장](study/05-training.md)의 loss·사전 학습(5.1.1~5.1.3, 5.2, 5.4)을 본다.
- [ ] **노트북 미리보기:** Day 7의 전체 계산 흐름과 초기 loss·작은 배치 반복·Smoke 셀에서 무엇을 확인할지 예상한다. 모델을 호출하는 셀은 구현 뒤에 실행한다.
- [ ] **코드 구현:** [`src/model.py`](src/model.py)의 `GPTModel.forward`·`generate_text_simple`와 [`src/train.py`](src/train.py)의 `calc_loss_batch`를 작성한다.
- [ ] **실행·검증:** `python tools/selfcheck.py --day 7 --trace` → 초기 loss → 같은 작은 배치 반복(tiny-batch overfit) → Smoke 학습 → greedy 생성 순서로 확인한다.
- [ ] **관찰·기록:** 초기 loss와 `ln(vocab_size)`를 비교하고, Smoke에서 **측정 지점별** 학습·검증 loss와 곡선을 살핀다. 숫자·그래프·생성 예시·설정 선택 이유를 [REPORT.md](REPORT.md)에 남긴다. 학습 여부와 생성 문장의 품질은 다른 질문이다.

## Day 8 — 분류에 재사용하고 실행 규모 넓히기

- [ ] **개념 학습:** [6장 학습 노트](study/06-classification.md)에서 다음 토큰 예측과 감성 분류의 목표·데이터·출력 차이(6.1~6.3, 6.5~6.7)를 본다.
- [ ] **노트북 미리보기:** Day 8의 분류 흐름을 읽고, 마지막 유효 토큰을 선택해야 하는 이유를 예상한다. 모델을 호출하는 셀은 구현 뒤에 실행한다.
- [ ] **코드 구현:** [`src/finetune.py`](src/finetune.py)의 `prepare_for_classification`·`last_token_logits`를 작성한다.
- [ ] **실행·검증:** `python tools/selfcheck.py --day 8` → Smoke 분류 흐름 → Light 사전 학습·분류 → 여건이 되면 Basic 순서로 확인한다. 기본 설정은 [`src/configs.py`](src/configs.py)를 본다.
- [ ] **관찰·기록:** Light의 학습·검증 loss와 분류 결과를 측정 지점별로 살피고 [REPORT.md](REPORT.md)에 조건·관찰 정확도·사례를 남긴다. Smoke와 Light는 여러 조건이 함께 달라지므로 단일 변수 효과로 해석하지 않는다.

## 마무리 — 한 번에 설명할 수 있는지 확인하기

- [ ] **전체 점검:** 프로젝트 루트에서 `python tools/selfcheck.py --all`을 실행하고 결과를 [REPORT.md](REPORT.md)의 ‘검증 결과’에 기록한다.
- [ ] **증거 정리:** 관찰 근거가 있는 그래프·숫자·생성/분류 예시와, 각 설정을 선택한 이유·한계·미해결 질문을 [REPORT.md](REPORT.md)에 정리한다. 힌트와 AI를 썼다면 사용 내용과 직접 검증한 방법도 남긴다.
- [ ] **설명 연습:** text → BPE → Dataset → embedding → attention → GPT → loss/생성 → 분류의 흐름을 코드 없이 설명한다. 자연스러운 문장 생성이나 높은 분류 정확도는 완료 기준이 아니다.
