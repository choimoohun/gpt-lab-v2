[⬅ overview](./00-overview.md)

---
# 6장 분류를 위해 미세 튜닝하기

``` mermaid
flowchart LR
    subgraph PRE["사전 학습 · Day 7 · 5장"]
        direction TB
        A1[/"입력: 텍스트 조각<br/>32토큰씩 자른 것"/] --> A2["GPT 본체<br/>임베딩 → 블록 2개 → final_norm"]
        A2 --> A3["out_head<br/>64칸 → 300칸"]
        A3 --> A4(["logits (B, T, 300)<br/>위치마다 다음 토큰 점수"])
        A4 --> A5["손실: T개 위치 전부<br/>정답 = 한 칸 밀린 토큰 T개"]
    end

    CK[("smoke_ckpt.pth<br/>Day 7에서 학습한 가중치")]

    subgraph CLS["분류 미세 튜닝 · Day 8 · 6장"]
        direction TB
        B1[/"② 입력: 리뷰 + 레이블 0 또는 1<br/>③ 길이 맞추기: 자르기·패딩"/] --> B2["① GPT 본체 재사용<br/>⑤ 대부분 동결"]
        B2 --> B3["⑤ 새 out_head<br/>64칸 → 2칸"]
        B3 --> B4(["logits (B, T, 2)"])
        B4 --> B5["⑥ 마지막 유효 토큰 한 줄만<br/>(B, 2)"]
        B5 --> B6["⑥ 손실·정확도<br/>정답 = 리뷰마다 레이블 1개"]
        B6 --> B7["⑦ 학습 루프·검증"]
    end

    A2 -. "5.4 저장" .-> CK
    CK -. "6.4 자리: 불러오기" .-> B2

    classDef now fill:#fde68a,stroke:#b45309,color:#111
    classDef past fill:#e5e7eb,stroke:#6b7280,color:#111
    classDef data fill:#fff,stroke:#6b7280,color:#111
    class B1,B2,B3,B4,B5,B6,B7 now
    class A1,A2,A3,A4,A5 past
    class CK data
```
- 동결 : 가중치의 `requires_grad`를 False로 두는 것
- 패딩 : 짧은 리뷰 뒤에 빈칸용 토큰 (pad, ID 0)을 붙여 배치 길이 맞추기
- 마지막 유효 토큰 : 패딩을 뺀 실제 토큰 가운데 가장 뒤의 것. 

## 6.1 여러 가지 미세 튜닝 방법
> 다음 토큰 예측과 분류는 목표가 어떻게 다른가? 
> <br/>사전 학습 모델의 어느 부분을 재사용하고 학습시킬 수 있는가?

- 사전 학습과 분류 미세 튜닝은 동일한 본체를 사용함
  ``` mermaid
  flowchart LR
      IN[/"리뷰 토큰 ID (B, T)"/] --> BODY["본체: tok_emb + pos_emb → 블록 1 → 블록 2 → final_norm"]
      BODY --> H[("위치마다 64칸 벡터 (B, T, 64)")]

      H --> P1["사전 학습 out_head<br/>64칸 → 300칸"]
      P1 --> P2["T개 위치 전부 사용<br/>(B, T, 300)"]
      P2 --> P3(["정답 T개 = 한 칸 밀린 토큰<br/>후보 300개"])

      H --> C1["새 out_head<br/>64칸 → 2칸"]
      C1 --> C2["마지막 유효 위치 한 줄만<br/>(B, 2)"]
      C2 --> C3(["정답 1개 = 레이블 0 또는 1<br/>후보 2개"])
  ```
- 목표 차이 
  - **사전 학습** : 글의 모든 자리에서 바로 다음에 올 토큰이 어휘 전체 중 무엇인지 맞히는 연습
  - **분류** : 입력 하나를 끝까지 본 뒤 한 번, 그 입력이 미리 정한 몇 개의 클래스 중 무엇인지 맞히는 일
- 재사용과 학습 범위
  - out_head는 종류를 바꾸고 새롭게 만들어 다시 학습함
  - 마지막 블록, final_norm은 그대로 두고 다시 학습함
  - out_head만 재학습하지 않는 이유
    ![out_head](./references/out_head_finetune.png)
    - out_head만 학습하면 학습 비용이 줄지만, out_head로 들어오는 입력이 선형적 기준으로 구분 불가능할 경우 통하지 않음
    - 마지막 블록은 GELU 같은 비선형적 기준이 포함되어 있고, 학습되는 가중치도 훨씬 큼 → out_head에서 구분된 입력을 제공할 수 있음

---

## 6.2 데이터셋 준비
> 긍정/부정 레이블이 있는 리뷰를 학습·검증·테스트용으로 구분하는 이유는 무엇인가?
``` mermaid
flowchart LR
    R1[/"ratings_train.txt<br/>149,995개"/] --> S["섞기<br/>seed 42"]
    S --> TR[("train<br/>137,996개")]
    S --> VA[("val<br/>앞 8% · 11,999개")]
    R2[/"ratings_test.txt<br/>49,997개"/] --> TE[("test<br/>49,997개")]

    TR --> D1["① 가중치 결정<br/>손실 → backward → step"]
    VA --> D2["② 설정 결정<br/>에폭 · 학습률 · 학습 범위"]
    D1 --> M(["최종 모델"])
    D2 --> M
    M --> D3["③ 측정만<br/>결정에 쓰지 않음"]
    TE --> D3
    D3 --> OUT(["보고하는 정확도"])

    classDef now fill:#fde68a,stroke:#b45309,color:#111
    class D1,D2,D3 now
```
- 데이터 셋의 구분
  - 우리가 알고 싶은 값 : 처음 보는 리뷰에서 모델이 얼마나 맞히는지
  - 어떤 리뷰 묶음으로 잰 정확도가 이 값을 치우침 없이 알려줘야 함
  - 그러기 위해서는, 정확도를 잰 묶음은 **모델을 학습하는 데 쓰이지 않았어야** 한다.
- 정확도의 구분
  - 일반화 정확도 : 학습에 쓴 데이터와 같은 방식으로 수집된 새 데이터를 무한히 많이 넣었을 때 모델이 맞히는 비율 (무한히 많은 데이터가 없으므로 직접 계산할 수 없음)
  - 표본 정확도 : 유한한 데이터 묶음에서 **맞힌 개수 ÷ 묶음의 데이터 수**. 일반화 정확도를 추정하는 데 사용됨. 
  - 표본 정확도를 잴 때, 그 평균이 일반화 정확도와 같아야 함. 그러기 위해서는 **모델이 그 묶음과 무관하게 먼저 정해져 있어야 함**
  - 모델의 정확도를 위해 **서로 다른 종류의 데이터 종류**를 사용함
- `train` : 가중치 결정
  - 쓰임 : 손실을 계산하고 backward로 기울기를 구한 뒤, step으로 가중치를 바꿈
  - train 점수는 일반화 정확도의 추정값이 되지 못함. 모델이 특정 데이터 묶음에 맞춰 정해졌으므로, 편향 없는 추정의 조건이 가장 크게 깨지고, 점수는 실제보다 좋게(낙관적으로) 나옴
- `val` : 설정 결정
  - 쓰임 : 가중치를 바꾸지 않음. 사람이 후보 설정 여러 개를 비교해 val 점수가 가장 높은 것을 고르는 데 사용됨.
  - val의 점수 또한 일반화 정확도의 추정값이 되지 못함. 후보 모델 하나하나의 val 점수는 편향 없는 추정값이지만, val 점수가 가장 높은 후보라는 기준으로 고르는 순간, **고른 후보의 val 점수는 평균적으로 그 후보의 일반화 정확도보다 높아짐.**
- `test` : 측정
  - 쓰임 : 모든 가중치와 설정이 끝난 뒤, 한 번만 정확도를 잼
  - test의 점수는 편향이 없음. 최종 모델은 test를 보기 전에 이미 정해졌고, 따라서 test의 각 리뷰를 맞힐 확률은 정확히 그 모델의 일반화 정확도임.
  - test 결과를 보고 에폭이나 설정을 다시 바꾸면, test도 선택에 쓰인 묶음이 되어 문제가 됨. 따라서 "마지막 한 번"이라는 규칙을 지켜야 함.

---

## 6.3 데이터 로더 만들기
> 길이가 다른 리뷰를 묶어 배치로 만들 때 패딩과 마지막 유효 토큰 위치를 어떻게 다뤄야 하는가?
- **자르기와 패딩** : 길이가 다르면 토큰들이 묶이지 않음. 텐서는 직사각형이어야 함. 행마다 길이가 다른 텐서는 만들 수 없음
  ``` mermaid
  flowchart LR
    A[/"리뷰 리스트<br/>train · val<br/>(6.2에서 나눈 데이터)"/] --> B["① 토큰화<br/>tokenizer.encode"]
    B --> C["② 자르기<br/>max_length 넘으면 뒤를 버림"]
    C --> D["③ 패딩<br/>모자란 칸을 0으로 채움"]
    D --> E["④ 묶기<br/>DataLoader"]
    E --> F[("입력 배치 (B, T)<br/>정답 배치 (B,)")]
    F --> G["⑤ 모델<br/>(B, T, 2)"]
    G --> H["⑥ 마지막 유효 위치 고르기<br/>(B, 2)"]
    H --> I(["손실 · 정확도"])

    classDef now fill:#fde68a,stroke:#b45309,color:#111
    classDef next fill:#e5e7eb,stroke:#6b7280,color:#111
    class B,C,D,E now
    class H next
  ```
  - `NSMDataset` : 모든 리뷰 길이를 `max_length`로 맞춤
    - `max_length`보다 길면 자름 (truncate)
    - 짧으면 뒤에 0을 붙임 : `t + [0] * (max_length - len(t))`
    - max_length=None이면, 그 데이터셋에서 가장 긴 데이터 길이를 `max_length`로 사용
- **마지막 유효 위치** : 데이터마다 마지막 실제 토큰 위치. (실제 토큰 수 - 1)
  ``` mermaid
  flowchart LR
    X[("입력 배치 (B, T)<br/>오른쪽에 pad 0")] --> M["⑤ 모델<br/>logits (B, T, 2)"]
    X --> C["⑥-1 실제 토큰 수 세기<br/>0이 아닌 칸 수 (B,)"]
    C --> L["⑥-2 마지막 위치<br/>개수 − 1, 최소 0 (B,)"]
    M --> S["⑥-3 행마다 그 위치의 줄 하나 고르기"]
    L --> S
    S --> O(["분류 logits (B, 2)<br/>→ 손실 · 정확도"])

    classDef now fill:#fde68a,stroke:#b45309,color:#111
    class C,L,S now
  ```
  - 패딩을 붙이면 데이터마다 위치가 달라짐 → 모든 행에서 같은 칸을 읽는 [:, -1]로는 안 됨
  - "마지막 위치"의 중요성 
    - causal 성질에 의해 위치 i의 출력은 입력 위치 0부터 i까지의 토큰에만 의존하고, i보다 뒤에 있는 토큰과는 무관함
    - **리뷰 전체를 반영한 위치는 마지막 실제 토큰의 위치 뿐**. 그보다 앞의 위치는 리뷰의 앞부분만 봄
    - 오른쪽에 붙은 **pad** 는 실제 토큰 위치의 출력을 바꾸지 못함 → 고려 x
- **위치 찾기**
  - 실제 토큰 수 세기 : pad는 오른쪽에 붙어있기 때문에, 0이 아닌 칸까지만 세면 됨
  - 마지막 위치 : `개수 - 1` (모든 칸이 pad라면, 위치는 -1 → 그냥 제일 끝을 읽음)
  - 행마다 다른 위치 고르기

---

## 6.4 사전 훈련된 가중치로 모델 초기화하기 *(과제 필수 밖)*
- 책에서는 외부의 사전 훈련 가중치를 불러오는 단계다. 이 프로젝트의 필수 구현 범위와 혼동하지 않는다.

---

## 6.5 분류 헤드 추가하기
> 다음 토큰용 출력 머리를 두 클래스의 점수로 바꾸면 출력이 어떻게 달라지는가? 
> <br/>어느 층을 학습할지 확인한다.
> <br/>**Day 8 구현:** `src/finetune.py`의 `prepare_for_classification`과 `last_token_logits` TODO를 확인한다.

- **out_head 교체**
  ``` mermaid
  flowchart LR
    IN[/"'정말 재미있는 영화'<br/>토큰 ID 14개 (1, 14)"/] --> BODY["① 본체 (그대로)<br/>임베딩 → 블록 2개 → final_norm"]
    BODY --> H[("마지막 위치 벡터 h<br/>64칸<br/>| -1.440,<br/>1.135,<br/>-0.167,<br/>... |")]
    H --> OLD["② 기존 out_head<br/>Linear(64 → 300), bias 없음"]
    OLD --> O1(["점수 300개<br/>239번 2.742<br/>240번 2.387 ..."])
    H --> NEW["③ 새 out_head<br/>Linear(64 → 2), bias 있음"]
    NEW --> O2(["점수 2개<br/>| -0.2828,<br/>0.6878 |"])

    classDef now fill:#fde68a,stroke:#b45309,color:#111
    class NEW,O2 now
  ```
  - 출력 칸 수가 클래스 수로 변경됨. weight도 (V, C) → (class, C)
  - bias도 class 수만큼 생김
  - 이렇게 변경하게 되면 새 head는 무작위 값으로 시작
  - 이 모델로는 더이상 생성할 수 없음
- **학습 범위와 동결**
  ``` mermaid
  flowchart LR
    IN[/"리뷰 토큰 ID (B, T)"/] --> E1["tok_emb<br/>19,200 · 동결"]
    E1 --> E2["pos_emb<br/>2,048 · 동결"]
    E2 --> B0["블록 0 = trf_blocks[0]<br/>49,792 · 동결"]
    B0 --> B1["블록 1 = trf_blocks[-1]<br/>49,792 · 학습"]
    B1 --> FN["final_norm<br/>128 · 학습"]
    FN --> OH["새 out_head<br/>130 · 학습"]
    OH --> L(["점수 (B, T, 2)<br/>→ 마지막 유효 위치 → 손실"])

    classDef train fill:#fde68a,stroke:#b45309,color:#111
    classDef frozen fill:#e5e7eb,stroke:#6b7280,color:#111
    class B1,FN,OH train
    class E1,E2,B0 frozen
  ```
  - `requires_grad`가 끼어드는 지점 : backward, step 단계

---

## 6.6 분류 손실과 정확도 계산하기
> 손실과 정확도가 각각 무엇을 측정하는가? 
> <br/>패딩 위치가 아닌 마지막 유효 토큰의 점수를 써야 하는 이유를 설명한다.
``` mermaid
flowchart LR
    X[/"입력 배치 (B, T)<br/>정답 레이블 (B,)"/] --> M["모델 + 마지막 유효 위치 고르기<br/>last_token_logits"]
    M --> LG[("점수 (B, 2)")]
    LG --> S["① softmax<br/>행마다 확률로"]
    S --> P["② 정답 칸 확률만 꺼냄"]
    P --> N["③ -ln 후 평균"]
    N --> LOSS(["손실<br/>→ backward에 사용"])
    LG --> A["④ argmax<br/>행마다 1등 칸 번호"]
    A --> C["⑤ 정답과 같은지 비교"]
    C --> ACC(["정확도 = 맞힌 수 ÷ 전체<br/>→ 보고 · 선택에 사용"])

    classDef now fill:#fde68a,stroke:#b45309,color:#111
    class S,P,N,A,C now
```
- 손실 : `calc_loss_batch`에서 교차 엔트로피 계산. 
- 정확도 : `calc_accuracy_loader`에서 가장 높은 확률의 정답 구함

---

## 6.7 지도 학습 데이터로 모델 미세 튜닝하기
> 레이블을 사용한 가중치 갱신과 검증을 구분한다. 
> <br/>학습·검증 결과의 차이를 해석할 때 데이터와 실행 조건을 기록한다.
> <br/>**Day 8 실습:** Smoke 분류 흐름을 확인하고 Light로 확장한다. 실행한 조건과 결과만 [REPORT.md](../REPORT.md)에 쓴다.

- 갱신과 검증
  ``` mermaid
  flowchart TB
    subgraph EP["에폭 반복 (2번)"]
        direction TB
        T0["model.train()"] --> U1
        subgraph STEP["걸음 반복 (에폭마다 125번)"]
            direction TB
            U1[/"train 배치 16개 + 레이블"/] --> U2["① 갱신<br/>zero_grad → 손실 → backward → step"]
            U2 --> Q{"② 걸음 번호가<br/>50의 배수?"}
            Q -- 예 --> V1["③ 검증: 손실<br/>evaluate_model<br/>eval · no_grad<br/>train 5배치 · val 5배치"]
            V1 --> V2["model.train()으로 되돌림"]
            V2 --> U1
            Q -- 아니오 --> U1
        end
        U2 -. "125걸음 끝" .-> A1["④ 검증: 정확도<br/>calc_accuracy_loader<br/>train 5배치 · val 5배치"]
        A1 --> T0
    end
    V1 --> LOG1(["로그: Train loss · Val loss"])
    A1 --> LOG2(["로그: Training · Validation accuracy"])

    classDef upd fill:#fde68a,stroke:#b45309,color:#111
    classDef val fill:#dbeafe,stroke:#1d4ed8,color:#111
    class U2 upd
    class V1,A1 val
  ```
  - 갱신 : 기울기를 계산하고 가중치를 바꿈
  - 검증 : 기울기 계산 없기, 로그만 찍음

---

## 6.8 LLM을 스팸 분류기로 사용하기 *(책의 예시)*
- 이 절의 적용 사례를 읽더라도 과제의 대상 데이터와 레이블은 스팸이 아니라 NSMC 감성이다.

---

## 6.9 요약
- 사전 학습의 정답·출력·손실과 분류 미세 튜닝의 정답·출력·손실을 나란히 비교한다.

---

<p align="right">
  <a href="./05-training.md">⬅ 이전 페이지</a>
  &nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;
  <a href="./07-instruction-tuning.md">다음 페이지 ➡</a>
</p>
