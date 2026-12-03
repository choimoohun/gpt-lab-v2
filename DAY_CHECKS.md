# Day별 selfcheck 답변

[진행 지도](PROGRESS.md)의 각 Day를 마칠 때 `python tools/selfcheck.py --day N`에 나오는 질문을 **코드를 보지 않고 자기 말로 설명**하고 답을 적는다. 질문은 [`tools/selfcheck.py`](tools/selfcheck.py)의 문구를 그대로 옮겼다. 교재 개념은 [장별 학습 노트](study/00-overview.md)에, 구현 판단과 실제 검증·실험 결과는 [REPORT.md](REPORT.md)에 남긴다. 여기의 빈 답은 아직 확인하거나 작성하지 않은 상태다.

## Day 1 — LLM과 GPT 기본 개념

1. 사전 학습과 미세 튜닝은 각각 어떤 데이터로 무엇을 학습하는가?
  - **내 답:** 사전 학습은 레이블이 없는 대량의 데이터로, 미세 튜닝은 관심 항목에 대한 레이블이 있는 데이터로 진행하며, 사전 학습은 LLM의 기본적인 언어 구조(다음 토큰 예측)를 학습하는 데 목적이 있고, 미세 튜닝은 사전 학습으로 기대하기 어려운 추가적인 관심사에 대한 학습을 목적으로 한다.
2. 레이블 없는 텍스트만으로 사전 학습할 수 있는 이유는 무엇인가?
  - **내 답:** LLM은 현재 위치의 다음 토큰을 예측하는 것을 목표로 한다. 레이블 없는 텍스트는 문장 데이터 내부에 현재 위치 다음의 토큰에 해당하는 정답이 모두 포함되어 있다. 따라서 별다른 정답 데이터 없이 학습을 진행할 수 있다.
3. 인코더 기반 모델(BERT)과 디코더 기반 모델(GPT)은 무엇이 다른가?
  - **내 답:** 인코더 기반 모델은 예측하는 위치 양쪽의 토큰을 모두 참고하고, 디코더 기반의 모델은 예측하는 위치 왼쪽의 토큰들만 참고하여 오른쪽 토큰을 생성한다. 따라서 인코더 기반 모델은 전체 문장을 참고하여 분류 및 해석을 할 때 강점이 드러나고, 디코더 기반 모델은 글쓰기와 같은 다음의 토큰을 예측하고 생성하는 데 유리하다.
4. GPT는 다음 token 예측만 학습하는데 어떻게 긴 문장을 생성하는가?
  - **내 답:** GPT는 input 토큰에 대해 다음 토큰을 예측하여 생성하고, 이전의 input과 새로 생성한 토큰을 새로운 input으로 활용하여 그 다음 토큰을 생성한다. 결과적으로 전체 맥락에서 적합한 다음 토큰이 계속해서 만들어지는데, 이것이 글쓰기와 같은 효과를 낳는다.

## Day 2 — byte-level BPE

1. byte token과 BPE merge token의 차이는 무엇인가?
   - **내 답:** byte token은 0~255 바이트 값을 토큰 ID에 매핑시킨 것이고, BPE merge token은 input의 토큰 중 가장 자주 사용되는 연속된 쌍을 새로운 ID에 매핑시킨 것이다.
2. 한글 한 글자가 3 byte인데 decode 후 원문이 복원되는 이유는 무엇인가?
   - **내 답:** ID들을 바이트로 변환 후, 연속된 세 바이트를 하나의 문자로 디코딩하기 때문이다.
3. BPE 학습은 한 번 반복할 때 무엇을 고르고 어디에 기록하며, 언제 멈추는가?
   - **내 답:** 가장 자주 등장하는 토큰 쌍을 고르고, `merges`에 쌍을 기록하며, 이 쌍의 새로운 ID와 연속된 바이트값을 `id_to_token`과 `token_to_id`에 업데이트한다. 반복은 목표하는 `vocab_size`만큼 어휘가 가득 차거나, 가장 자주 등장하는 토큰의 등장 횟수가 2 미만일 때 멈춘다.

## Day 3 — Next-token Dataset과 Embedding

1. input과 target이 한 칸 차이인 이유는 무엇인가?
   - **내 답:** 모델은 추론을 통해 input의 각 위치 다음에 올 토큰을 예측하고, target은 이러한 예측에 대한 정답을 모아둔 것이다. 따라서 target은 input의 각 토큰들의 다음 위치(한 칸 뒤)를 담고 있어야 한다.
2. stride를 max_length보다 작게 하면 샘플 수와 겹침이 어떻게 달라지는가?
   - **내 답:** stride를 max_length보다 작게 하면 중복으로 포함되는 구간(겹침)이 늘어나고, 이에 따라 샘플 수는 늘어나게 된다.
3. token embedding과 position embedding은 각각 무엇을 표현하는가?
   - **내 답:** token embedding은 ID로 구성된 샘플에서 각 ID의 값을 실질적 의미를 가진 실수 모음인 임베딩 벡터로 변경하는 작업이며, position embedding은 토큰 임베딩으로 만든 데이터에 위치 임베딩 테이블의 벡터들을 더해서 입력값이 위치 정보까지 포함할 수 있도록 하는 것이다.

## Day 4 — Single-head scaled dot-product attention

1. attention score의 (i, j)는 무엇을 뜻하는가?
   - **내 답:** (작성 전)
2. score를 sqrt(head_dim)으로 나누는 이유는 무엇인가?
   - **내 답:** (작성 전)
3. causal mask의 대각선을 가리면 안 되는 이유는 무엇인가?
   - **내 답:** (작성 전)

## Day 5 — Causal Multi-Head Attention

1. Day 4의 attention 함수를 head마다 반복 호출하지 않고 한 번에 쓸 수 있는 이유는 무엇인가?
   - **내 답:** (작성 전)
2. multi-head attention은 Q, K, V를 여러 head로 나누고 다시 합쳐 무엇을 얻으려 하는가?
   - **내 답:** (작성 전)
3. 미래 token을 바꿔도 과거 출력이 변하지 않는다는 검증은 무엇을 보장하는가?
   - **내 답:** (작성 전)
4. transpose 후 view 전에 contiguous()가 필요한 이유는 무엇인가?
   - **내 답:** (작성 전)

## Day 6 — LayerNorm, FeedForward, TransformerBlock

1. LayerNorm은 어떤 값들을 묶어 평균과 분산을 계산하며, 그 이유는 무엇인가?
   - **내 답:** (작성 전)
2. attention과 FeedForward 중 token 사이 정보를 섞는 모듈은 무엇인가?
   - **내 답:** (작성 전)
3. shortcut(residual) 연결에서 입력과 변환 결과가 같은 표현 크기를 가져야 하는 이유는 무엇인가?
   - **내 답:** (작성 전)

## Day 7 — GPTModel, language modeling loss, greedy generation

1. final_norm 출력과 out_head의 logits는 각각 무엇을 표현하는가?
   - **내 답:** (작성 전)
2. position index가 input과 같은 device에 있어야 하는 이유는 무엇인가?
   - **내 답:** (작성 전)
3. 학습 전 loss가 ln(vocab_size) 근처인 이유는 무엇인가?
   - **내 답:** (작성 전)
4. tiny-batch overfit이 확인하는 것과 확인하지 못하는 것은 무엇인가?
   - **내 답:** (작성 전)

## Day 8 — 감성 분류 head와 작은 통합 실행

1. 문장 분류에서 마지막 non-pad token을 사용하는 이유는 무엇인가?
   - **내 답:** (작성 전)
2. out_head를 분류용 Linear로 바꾼 뒤 일부 층만 학습하는 이유는 무엇인가?
   - **내 답:** (작성 전)
3. 사전 학습 loss와 감성 분류 loss의 목적은 어떻게 다른가?
   - **내 답:** (작성 전)
