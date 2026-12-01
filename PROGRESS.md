# mini GPT 진행 지도

이 문서는 Day 순서대로 **무엇을 읽고, 실행하고, 관찰하고, 기록할지** 찾는 길잡이입니다. 체크박스는 시작 상태이며, 기존 코드·학습·실행의 완료 여부를 판정한 결과가 아닙니다. Day는 날짜가 아니라 학습 순서입니다.

## 먼저 볼 자료와 매 Day의 순서

- **과제 기준:** [README.md](README.md)의 직접 구현 범위·완료 기준, 별도 배포된 「과제 - GPT LLM 구현」의 해당 Day 절. 과제 문서는 이 저장소에서 확인되지 않았으므로 세부 지시가 다르면 과제 문서를 우선합니다.
- **실습 위치:** [gpt-lab.ipynb](gpt-lab.ipynb)의 해당 Day 셀과 `src/` TODO의 docstring. 제공된 코드도 호출 흐름을 읽되 다시 구현할 필요는 없습니다.
- **막힐 때:** 테스트 실패 메시지 → 작은 입력으로 직접 확인 → [HINTS.md](HINTS.md)의 해당 힌트를 1단계부터 차례로 확인합니다.
- **기록 위치:** [REPORT.md](REPORT.md)에 실제 관찰과 판단을 그때그때 메모합니다. 이 파일은 길잡이이지 결과 보고서를 대신하지 않습니다.

**반복 순서:** 교재·과제 문서 읽기 → 예상과 질문 한 줄 적기 → 노트북의 작은 예제 확인 → 해당 TODO 직접 구현 → 현재 Day 테스트·개념 질문 확인 → 관찰과 해석 기록. 코드 없이 답할 수 있는지도 확인한 뒤 다음 Day로 갑니다.

### 실험 기록의 작은 규칙

- **질문부터:** 무엇을 확인하려는지, 어떤 결과를 예상하는지 먼저 적습니다.
- **비교는 공정하게:** 핵심 비교에서는 데이터, 실행 조건, 측정 지점을 가능한 한 같게 두고 비교하려는 조건만 바꿉니다. 바뀐 조건과 이유를 함께 기록합니다.
- **결과는 있는 그대로:** 학습·검증 loss를 측정한 지점마다 살펴보고, 예상과 달랐던 구간도 남깁니다. 테스트 통과는 동작 확인이지 학습 결과의 해석을 대신하지 않습니다.
- **보고서는 증거로:** 실행하지 않은 실험이나 확인하지 않은 성능을 채우지 않습니다. 불가능했던 실행은 이유·환경·마지막 관찰을 적습니다.

모든 개념을 비교 실험할 필요는 없습니다. 아래 **핵심 관찰**에 우선 시간을 쓰고, 하이퍼파라미터 전수 탐색이나 높은 정확도 달성은 목표로 삼지 않습니다.

## Day 1 — GPT가 무엇을 학습하는지 잡기

- [ ] **읽기:** 교재 1장(1.1~1.8), 과제 문서 7.1절, [노트북](gpt-lab.ipynb)의 Day 1. 환경과 데이터 준비는 [README.md](README.md)의 빠른 시작을 따릅니다.
- [ ] **확인:** `python tools/selfcheck.py --day 1`의 질문을 코드 없이 설명해 봅니다. 이 Day에는 TODO와 테스트가 없습니다. 노트북이 안내하는 시각화에서 다음 토큰 후보·확률 변화를 관찰할 수 있습니다.
- [ ] **생각·기록:** 레이블 없는 텍스트로 어떻게 다음 토큰을 학습하는지, 한 토큰씩 이어서 문장을 만드는 흐름을 자신의 말로 설명하고 [REPORT.md](REPORT.md)의 ‘전체 흐름’에 첫 메모를 남깁니다. 처음부터 Day 2~8의 계산을 모두 이해할 필요는 없습니다.

## Day 2 — 글을 BPE 토큰으로 바꾸기

- [ ] **읽기·구현:** 교재 2.1~2.5, 과제 문서 Day 2, 노트북 Day 2, [`src/bpe.py`](src/bpe.py)의 TODO (`get_pair_counts`, `merge_pair`, `BPETokenizer.train` 병합 루프).
- [ ] **확인:** 작은 문자열에서 병합 전·후 토큰이 어떻게 바뀌는지 예상한 뒤 `python tools/selfcheck.py --day 2`를 실행합니다.
- [ ] **생각·기록:** 왜 문자열을 그대로 모델에 넣지 않는지, 병합 규칙이 무엇을 배우는지 [REPORT.md](REPORT.md)의 ‘핵심 구현 — BPE’에 판단과 검증 근거를 남깁니다. 큰 학습 실험은 아직 필요하지 않습니다.

## Day 3 — 다음 토큰을 맞히는 데이터 만들기

- [ ] **읽기·구현:** 교재 2.6~2.8, 과제 문서 Day 3, 노트북 Day 3, [`src/dataset.py`](src/dataset.py)의 `GPTDatasetV1.__init__` 슬라이딩 윈도 루프.
- [ ] **확인:** 짧은 토큰 열에서 입력과 정답이 한 칸 어긋나는지 직접 적어 보고 `python tools/selfcheck.py --day 3`을 실행합니다.
- [ ] **생각·기록:** 입력·정답의 짝과 토큰/위치 임베딩의 역할을 [REPORT.md](REPORT.md)의 ‘핵심 구현 — Dataset·Embedding’에 설명합니다.

## Day 4 — 한 번의 어텐션 계산 이해하기

- [ ] **읽기·구현:** 교재 3.1~3.4, 3.5.1, 과제 문서 Day 4, 노트북 Day 4, [`src/attention_practice.py`](src/attention_practice.py)의 `scaled_dot_product_attention`.
- [ ] **확인:** 노트북의 작은 예제에서 점수·가중치가 의미하는 바를 계산해 보고 `python tools/selfcheck.py --day 4`를 실행합니다.
- [ ] **생각·기록:** 어떤 토큰을 얼마나 참고하는지, 가려진 위치의 가중치는 어떻게 되는지 [REPORT.md](REPORT.md)의 ‘핵심 구현 — Attention’에 메모합니다. Day 5의 여러 head 실험과 연결해 봅니다.

## Day 5 — 여러 head와 미래 정보 차단 확인하기

- [ ] **읽기·구현:** 교재 3.5.2~3.5.3, 3.6, 과제 문서 Day 5, 노트북 Day 5, [`src/attention.py`](src/attention.py)의 `MultiHeadAttention.forward`.
- [ ] **핵심 관찰:** 미래 토큰만 바꾸면 과거 위치의 출력은 같을 것이라고 예상하고, 노트북의 ‘미래 token을 바꿔도 과거 출력이 불변인가’ 셀과 mask 전·후 가중치를 확인합니다. `python tools/selfcheck.py --day 5`도 실행합니다.
- [ ] **생각·기록:** 예상·실제 출력·그 이유를 [REPORT.md](REPORT.md)의 ‘검증 결과 — causal mask’와 ‘핵심 구현 — Attention’에 적습니다. 이 확인은 생성 시 미래 정보를 몰래 보지 않는다는 주장에 대한 근거입니다.

## Day 6 — GPT의 반복 블록 조립하기

- [ ] **읽기·구현:** 교재 4.1~4.5, 과제 문서 Day 6, 노트북 Day 6, [`src/model.py`](src/model.py)의 `LayerNorm.forward`, `FeedForward`의 `self.layers`, `TransformerBlock.forward`.
- [ ] **확인:** 블록 안의 정규화·어텐션·FeedForward·shortcut을 입력에서 출력까지 따라가고 `python tools/selfcheck.py --day 6`을 실행합니다.
- [ ] **생각·기록:** 각 부분의 역할과 연결 순서를 [REPORT.md](REPORT.md)의 ‘핵심 구현 — Block·GPT’에 남깁니다. 별도의 대규모 제거 실험을 필수로 만들지 않습니다.

## Day 7 — GPT 학습과 생성까지 연결하기

- [ ] **읽기·구현:** 교재 4.6~4.7, 5.1.1~5.1.3, 5.2, 5.4, 과제 문서 Day 7, 노트북 Day 7, [`src/model.py`](src/model.py)의 `GPTModel.forward`·`generate_text_simple`와 [`src/train.py`](src/train.py)의 `calc_loss_batch`.
- [ ] **검증 순서:** `python tools/selfcheck.py --day 7 --trace`로 형태를 확인하고, 노트북 순서대로 초기 loss → 같은 작은 배치 반복 학습(tiny-batch overfit) → Smoke 학습 → greedy 생성으로 진행합니다.
- [ ] **핵심 관찰:** 초기 loss와 `ln(vocab_size)`를 비교하고, 작은 배치의 loss가 줄어드는지 확인합니다. Smoke에서는 측정 지점마다 학습·검증 loss와 곡선을 살피고, 내려감·정체·벌어짐을 그대로 기록합니다. 설정을 바꾸고 싶다면 먼저 관찰한 문제와 바꿀 이유를 적습니다.
- [ ] **생각·기록:** [REPORT.md](REPORT.md)의 ‘전체 흐름’, ‘검증 결과’, ‘규모별 실행 — Smoke’에 실제 숫자·그래프·생성 예시와 해석을 남깁니다. 학습이 되는지와 생성 문장의 품질은 다른 질문입니다.

## Day 8 — 분류에 재사용하고 실행 규모 넓히기

- [ ] **읽기·구현:** 교재 6.1~6.3, 6.5~6.7, 과제 문서 Day 8, 노트북 Day 8, [`src/finetune.py`](src/finetune.py)의 `prepare_for_classification`·`last_token_logits`.
- [ ] **검증 순서:** `python tools/selfcheck.py --day 8` → Smoke 모델로 분류 흐름 확인 → Light 사전 학습·분류 → 여건이 되면 Basic. 규모와 기본 학습 설정은 [`src/configs.py`](src/configs.py)에 있습니다.
- [ ] **핵심 관찰:** 사전 학습에서 무엇을 맞히고 분류에서 무엇을 맞히는지 구분합니다. Light 학습의 학습·검증 loss를 측정 지점별로 확인하고 Smoke와 차이를 말할 때는 데이터·어휘·모델·학습 설정이 함께 달라졌음을 명시합니다. 이를 단일 하이퍼파라미터의 효과로 해석하지 않습니다.
- [ ] **생각·기록:** [REPORT.md](REPORT.md)의 ‘핵심 구현 — 분류’와 ‘규모별 실행’에 실제 조건, loss 변화, 분류 예시·관찰 정확도, 실행하지 못한 규모의 이유를 적습니다. 정확도를 높이기 위한 무제한 조정은 필수가 아닙니다.

## 마무리 — 한 번에 설명할 수 있는지 확인하기

- [ ] **전체 점검:** 프로젝트 루트에서 `python tools/selfcheck.py --all`을 실행하고 결과를 [REPORT.md](REPORT.md)의 ‘검증 결과’에 기록합니다.
- [ ] **증거 정리:** 관찰 근거가 있는 그래프·숫자·생성/분류 예시와, 각 설정을 선택한 이유·한계·미해결 질문을 [REPORT.md](REPORT.md)에 정리합니다. 힌트와 AI를 썼다면 사용 내용과 직접 검증한 방법도 남깁니다.
- [ ] **설명 연습:** text → BPE → Dataset → embedding → attention → GPT → loss/생성 → 분류의 흐름을 코드 없이 설명합니다. 자연스러운 문장 생성이나 높은 분류 정확도는 완료 기준이 아닙니다.
