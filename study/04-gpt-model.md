[⬅ overview](./00-overview.md)

---
# 4장 밑바닥부터 GPT 모델 구현하기

*(4장의 위치)*
``` mermaid
flowchart LR
    C2[/"2장 결과<br/>토큰 ID (B, T)"/]
    C3["3장 결과<br/>MultiHeadAttention"]
    C4["4장<br/>GPTModel 조립"]
    OUT(["logits<br/>(B, T, vocab_size)"])
    C5["5장<br/>logits와 정답 비교 → 학습"]
    C2 --> C4
    C3 -.->|"부품으로 들어감"| C4
    C4 --> OUT --> C5
    classDef now fill:#f6d365,stroke:#b8860b,color:#000
    class C4 now
```
---


## 4.1 LLM 구조 구현하기
> 입력 임베딩부터 반복 블록과 출력 점수까지 전체 경로를 그려 본다.

``` mermaid
flowchart TB
    IN[/"① 토큰 ID<br/>(2, 4)"/]
    TE["② tok_emb 조회<br/>(2, 4, 64)"]
    PE["③ pos_emb 조회<br/>위치 0~3 → (4, 64)"]
    ADD["④ 더하기 → drop_emb<br/>(2, 4, 64)"]
    subgraph BLK["⑤ TransformerBlock × n_layers (Smoke 2번)"]
        B1["norm1 → att → + 입력<br/>norm2 → ff → + 입력<br/>(2, 4, 64) → (2, 4, 64)"]
    end
    FN["⑥ final_norm<br/>(2, 4, 64)"]
    OH["⑦ out_head<br/>64 → 300"]
    OUT(["logits<br/>(2, 4, 300)"])
    IN --> TE --> ADD
    PE --> ADD
    ADD --> B1
    B1 -->|"출력이 다음 블록의 입력"| B1
    B1 --> FN --> OH --> OUT
    classDef done fill:#cfe8cf,stroke:#4a7c4a,color:#000
    classDef now fill:#f6d365,stroke:#b8860b,color:#000
    class TE,PE,ADD done
    class B1,FN,OH now
```
- `trf_blocks` : 블록을 n_layers번 지남. 블록 하나 안에는 층 정규화(norm1, norm2), 어텐션(att), 피드포워드(ff), 입력 더하기(숏컷)가 들어 있음
  - **블록 반복** : 블록의 입력과 출력의 모양이 같기 때문에 여러 번 이어 붙일 수 있음 (B, T, C)
- `final_norm` : 마지막 블록의 출력을 한 번 더 층 정규화 함
- `out_head` : 위치마다 C(emb_dim) 칸짜리 벡터를 어휘 300개 각각의 점수로 바꿈
  - **logits** : out_head가 내놓는 (B, T, vocab_size) 텐서. 이 위치 다음에 어휘의 각 토큰이 올 점수를 모은 것

---

## 4.2 층 정규화로 활성화 정규화하기
> 정규화가 어느 축의 값들을 다루는지, 텐서 모양은 유지되는지 확인한다.
> <br/>**Day 6 구현:** `src/model.py`의 `LayerNorm.forward` TODO를 확인한다.

- 층 정규화(Layer Normalization) : 토큰 하나의 벡터(C칸)를 받아 그 C개 값의 평균이 0, 분산이 1이 되도록 다시 맞추는 단계
  - 입력 모양 (B, T, C)는 그대로 유지됨.
  - 값이 커졌는지 작아졌는지와 상관 없이, 다음 층이 늘 비슷한 범위의 값을 받도록 만들어줌.
- 정규화의 사용 위치
  ``` mermaid
  flowchart LR
    IN[/"블록 입력<br/>(B, T, C)"/]
    N1["① norm1"]
    AT["어텐션 att"]
    S1["+ 입력"]
    N2["② norm2"]
    FF["피드 포워드 ff"]
    S2["+ 입력"]
    FN["③ final_norm<br/>마지막 블록 뒤 한 번"]
    OH["out_head"]
    IN --> N1 --> AT --> S1 --> N2 --> FF --> S2 --> FN --> OH
    classDef now fill:#f6d365,stroke:#b8860b,color:#000
    class N1,N2,FN now
  ```
  - 층 정규화는 항상 어텐션, 피드 포워드, out_head 앞에 놓임 (층에 넣기 전에 정돈)
  - 구현상 세 정규화는 모두 같은 `LayerNorm` 클래스를 사용
- 계산
  - 평균 : C개 값을 모두 더한 뒤 C로 나눈 값
  - 분산 : 각 값이 평균에서 떨어진 거리를 제곱하고, 그 제곱들의 평균을 낸 값. 값들이 얼마나 퍼져 있는지를 나타냄
  - 표준편차 : 분산의 제곱근
    $$
    \underbrace{\begin{bmatrix} x_1 & x_2 & \cdots & x_C \end{bmatrix}}_{\text{토큰 벡터 하나 }(C)}
    \;\longrightarrow\;
    \mu = \frac{1}{C}\sum_{i=1}^{C} x_i,\qquad
    \sigma^2 = \frac{1}{C}\sum_{i=1}^{C} (x_i-\mu)^2
    \;\longrightarrow\;
    \underbrace{\begin{bmatrix} \dfrac{x_1-\mu}{\sigma} & \dfrac{x_2-\mu}{\sigma} & \cdots & \dfrac{x_C-\mu}{\sigma} \end{bmatrix}}_{(C)}
    $$
  - 값에서 평균을 빼면 중심이 0으로 옮겨짐
  - 표준편차로 나누면 퍼진 정도가 1이 됨
  - 계산은 토큰마다 따로 이루어짐
- 정규화 축
  - 평균과 분산은 마지막 축(C) 방향으로 구함 → 토큰마다 자기 값만 씀
  - 토큰 하나의 C개 값만으로 계산함
- 정규화 과정 (토큰 벡터 한 칸 기준)
  ``` mermaid
  flowchart TB
    X[/"입력 x<br/>(B, T, C)"/]
    M["① 평균 · 마지막 축<br/>(B, T, 1)"]
    V["② 분산 · 마지막 축, C로 나눔<br/>(B, T, 1)"]
    N["③ (x − 평균) ÷ √(분산 + eps)<br/>(B, T, C)"]
    P[("scale (C), shift (C)<br/>학습 파라미터")]
    O["④ scale × ③ + shift"]
    OUT(["출력<br/>(B, T, C)"])
    X --> M --> N
    X --> V --> N
    X --> N
    N --> O
    P --> O
    O --> OUT
  ```
  - eps : 분산이 0일 때 0으로 나누는 것을 막는 작은 수. (1e-5 사용)
  - 분산을 C로 나누기 : 
    - `unbiased` : 분산을 구할 때 편차 제곱의 합을 C로 나눌지, C-1로 나눌지 정하는 옵션.
    - unbiased가 False이면 C로 나누고, True이면 C-1로 나눔.
  - scale·shift : 곱셈값과 덧셈값 (칸마다 있는 값, 각각 C개)
    - 학습되는 파라미터임 → 칸마다 크기와 중심을 다시 정할 수 있음
    - scale은 모두 1, shift는 모두 0에서 시작 (순수 정규화에서 시작 → 학습 결과 손실을 줄이도록)
    - 정규화가 평균 0, 분산 1을 모든 칸에 강제 → 시그모이드는 0 근처에서 거의 직선이라, 입력이 그 범위에 갇히면 곡선(비선형) 성질을 거의 쓰지 못함
    - 정규화를 끼워넣었을 때, 모델이 원래 할 수 있던 표현을 잃을 수도 있게 됨 → 새로운 손잡이를 추가
    - 조절 가능한 손잡이를 하나 달아두고, 값은 학습에 맡기는 구조. 
  - keepdim : 평균·분산 텐서의 모양을 맞추는 옵션
    - 평균과 분산을 마지막 축으로 구하면, 그 축의 C개 값이 하나로 합쳐짐 
    - `x - 평균` 계산을 하는 과정에서 서로 모양이 다른 두 텐서를 계산하게 됨
    - (B, T, C)형태의 x를 (B, T)로 빼게 됨. → 브로드케스팅을 뒤로 기준으로 맞춰 (1, B, T)로 빼게 되는 문제
    - shape를 보존하면 평균이 애초에 (B, T, 1)로 유지됨 → 브로드케스팅을 할 때 마지막 차원인 1만 C로 늘어남
  $$
  \text{out}_i \;=\; \text{scale}_i \cdot \frac{x_i-\mu}{\sqrt{\sigma^2+\varepsilon}} \;+\; \text{shift}_i,
  \qquad i = 1,\dots,C
  $$

---

## 4.3 GELU 활성화 함수를 사용하는 피드 포워드 네트워크 구현하기
> 선형 변환과 GELU가 토큰별 표현을 어떻게 바꾸는가? 어텐션처럼 토큰 사이를 직접 섞는가?
> <br/>**Day 6 구현:** `FeedForward`의 `self.layers`를 연결한다. GELU 자체는 프로젝트에 제공되는 코드다.

- 피드 포워드 네트워크 (FFN) : 값이 앞으로만 흘러가는 작은 신경망
  - 입력은 norm2의 출력 (B, T, C)
  - 출력은 새로운 (B, T, C). 이 텐서는 어텐션 레이어의 출력과 같이 입력에 더해짐 (숏컷 연결)
  - 어텐션과 달리 토큰 간의 계산이 없음 
- 구조
  ``` mermaid
  flowchart LR
    X[/"토큰 벡터 한 줄<br/>C칸"/]
    L1["① 첫 Linear<br/>C → 4C 넓히기"]
    G["② GELU<br/>칸마다 따로 적용"]
    L2["③ 둘째 Linear<br/>4C → C 줄이기"]
    Y([출력 한 줄<br/>C칸])
    X --> L1 --> G --> L2 --> Y
  ```
  - **Linear(선형 층)** : 입력 줄에 학습되는 행렬 W를 곱하고 bias b를 더하는 층 (x × W + b)
  - **GELU** : 칸 하나의 값을 받아 값 하나를 돌려주는 함수. 양수는 거의 그대로 두고, 음수는 0 가까이로 줄임
- GELU vs ReLU
  - 두 함수 모두 칸 하나의 값을 받아 하나를 돌려줌.
  - ReLU : 음수는 0으로, 양수는 그대로. max(0, x)
  - GELU : 입력 x에 "표준정규분포에서 뽑은 값이 x보다 작을 확률"을 곱함.
    - 표준정규분포 : 평균이 0이고 표준편차가 1인 종 모양 분포. 여기서 무작위로 뽑으면 0 근처 값이 가장 많이 나옴.
    - 이 확률을 Φ(x)라고 쓰면 GELU(x) = x × Φ(x)
    - 큰 양수는 확률이 1에 가까워 거의 그대로 남고, 큰 음수는 확률이 0에 가까워 0 근처로 줄어듦
    - 단, 0 근처에서는 일부만 통과함. ReLU처럼 **0에서 뾰족하게 꺾이지 않고 부드럽게 휘어짐**
    - 대체로 ReLU보다 정확도가 높아서 사용. 기울기가 부드럽게 바뀌고, 음수 쪽에도 기울기가 조금 남는다는 장점이 있음.
- 두 번의 linear trf를 거침. 첫 번째 변환은 행렬 크기를 늘리고, 두 번째 변환은 행렬 크기를 다시 줄임 
  - **첫 번째 변환** : 입력 x에 칸마다 다른 가중치를 곱하고 더한 뒤 bias를 더함 → 칸마다 x를 서로 다르게 바꾼 값이 만들어짐
  - **GELU** : 모든 칸에 같은 함수를 적용함. 다만 칸마다 들어오는 값이 다르기 때문에, 입력 x를 기준으로 보면 같은 곡선이 칸마다 다른 위치·폭으로 휘어짐 (아래 그림 예시 참고)
  - **두 번째 변환** : GELU 이후 휜 값(조각)을 섞어서 출력을 만듦. **휜 조각이 많을수록 섞어서 만들 수 있는 모양이 다양해짐**
  - 크기 규칙 : 관례로 첫 번째 변환 결과가 (B, T, 4C)가 되도록하고, 두 번째 변환 결과는 반드시 (B, T, C)가 되도록 한다.
  $$
  \text{출력}(x) \;=\; \sum_{k=1}^{H} \underbrace{v_k}_{\text{둘째 Linear 가중치}} \cdot \text{GELU}\big(\underbrace{w_k}_{\text{첫 Linear 가중치}}\, x + \underbrace{b_k}_{\text{첫 Linear bias}}\big)
  $$
  ![GeLU와 FFN 결과](./references/GeLU_and_FFN_output.png)

---

## 4.4 숏컷 연결 추가하기
> 변환 전 입력을 출력에 더하는 경로가 왜 필요한가? 입력과 출력의 모양이 맞아야 하는 이유는 무엇인가?
``` mermaid
flowchart TD
  X[/"블록 입력<br/>(B, T, C)"/]
  N1["norm1"] --> A["att"] --> D1["drop_shortcut"]
  P1["① 더하기<br/>블록 입력 + 어텐션 경로 결과"]
  N2["norm2"] --> F["ff"] --> D2["drop_shortcut"]
  P2["② 더하기<br/>① 결과 + FF 경로 결과"]
  Y(["블록 출력<br/>(B, T, C)"])
  X --> N1
  D1 --> P1
  X -. "① 숏컷: 아무것도 안 거치고 그대로" .-> P1
  P1 --> N2
  D2 --> P2
  P1 -. "② 숏컷: 그대로" .-> P2
  P2 --> Y
  classDef sc fill:#fde68a,stroke:#b45309,color:#000
  class P1,P2 sc
```
- **숏컷 연결(shortcut connection)** : 어떤 경로의 출력에 그 경로에 들어가기 전의 입력을 그대로 더하는 연결
  - 잔차 연결(residual connection)이라고도 부름
  - 출력 = 입력 + 경로가 계산한 값. (같은 자리끼리 더하기)
  - 경로는 입력을 처음부터 새로 만드는 게 아니라, 입력에 더할 값만 만들면 됨 (더할 값 = 잔차)
  - **drop_shortcut** : 더하기 직전에 경로 결과에 거는 dropout
- 숏컷의 필요성
  - 역전파 → 학습할 때 손실에서 출발한 기울기가 뒤쭉 블록부터 앞쪽 블록으로 거꾸로 전달됨
  - 기울기 소실 : 앞쪽 블록의 가중치는 자기 위치까지 도착한 기울기로만 고쳐질 수 있음 → 도중에 기울기가 0에 가깝게 줄어들면 앞쪽 블록은 거의 학습이 안 됨
  - 숏컷의 역할 : 블록 하나의 미분이 "경로의 미분"에서 "1 + 경로의 미분"으로 바뀜 
    ``` mermaid
    flowchart LR
      H0[/"블록1 입력"/]
      S1["① 숏컷<br/>미분 1"]
      F1["블록1 경로<br/>미분 0.1"]
      H1["블록1 출력"]
      S2["② 숏컷<br/>미분 1"]
      F2["블록2 경로<br/>미분 0.1"]
      H2(["블록2 출력 → 손실"])
      H0 --> S1 --> H1
      H0 --> F1 --> H1
      H1 --> S2 --> H2
      H1 --> F2 --> H2
      classDef sc fill:#fde68a,stroke:#b45309,color:#000
      class S1,S2 sc
    ```
    - 입력 + 경로 결과 → 합이기 때문
      ``` mermaid
      flowchart LR
        I[/"블록1 입력<br/>+0.01"/]
        S["숏컷<br/>그대로 복사"]
        F["블록1 경로<br/>미분 0.1"]
        P["더하기"]
        O(["블록1 출력<br/>+0.011"])
        I -->|"+0.01"| S -->|"+0.01"| P
        I -->|"+0.01"| F -->|"+0.001"| P
        P --> O
        classDef sc fill:#fde68a,stroke:#b45309,color:#000
        class S sc
      ```
  - LayerNorm이 있는 구조에서 숏컷만 빼면, 입력의 평균과 크기에 따라 달라지는 출력은 만들 수 없게 됨.
    - 블록 안의 경로(어텐션, FF)는 입력을 직접 받지 않고, LayerNorm을 거친 값을 받음
    - LayerNorm은 평균을 빼고 표준편차로 나눔 → 평균과 표준편차만 다른 두 입력은 LayerNorm 결과가 똑같음
    - 경로는 똑같은 값을 받으니 똑같은 결과를 냄
    - 숏컷이 없으면 블록 출력 = 경로 결과이므로, 블록 출력도 똑같아짐.

---

## 4.5 어텐션과 선형 층을 트랜스포머 블록에 연결하기
> 정규화 → 어텐션 → 입력 더하기 → 정규화 → 피드 포워드 → 입력 더하기의 흐름을 따라간다.
> <br/>**Day 6 구현:** `TransformerBlock.forward` TODO에서 두 shortcut이 각각 어느 입력을 더하는지 확인한다.

- 네 가지 부품을 순서대로 연결
  - 정규화(LayerNorm) : 토큰마다 평균을 빼고 표준편차로 나누는 연산 (경로 앞 → pre-LN)
  - 멀티헤드 어텐션 : 토큰끼리 정보를 섞는 부품
  - 피드 포워드 : 토큰 하나 안에서 칸끼리 섞는 부품
  - 숏컷 : 경로 결과에 경로에 들어가기 전 값을 더하는 연결
  ``` mermaid
  flowchart TD
    X[/"블록 입력<br/>(B, T, C)<br/>정규화 전 값"/]
    N1["norm1"] --> A["att"] --> D1["drop_shortcut"]
    P1["① 더하기<br/>블록 입력 + 어텐션 경로 결과"]
    N2["norm2"] --> F["ff"] --> D2["drop_shortcut"]
    P2["② 더하기<br/>① 결과 + FF 경로 결과"]
    Y(["블록 출력<br/>(B, T, C)"])
    X -->|"복사본"| N1
    X -. "① 숏컷: 정규화 안 거친 블록 입력" .-> P1
    D1 --> P1
    P1 -->|"복사본"| N2
    P1 -. "② 숏컷: 정규화 안 거친 ① 결과" .-> P2
    D2 --> P2
    P2 --> Y
    classDef sc fill:#fde68a,stroke:#b45309,color:#000
    class P1,P2 sc
  ```
  $$
  \begin{aligned}
  \text{①} &= \text{블록 입력} + \text{drop}\big(\text{att}(\text{norm1}(\text{블록 입력}))\big) \\
  \text{②} &= \text{①} + \text{drop}\big(\text{ff}(\text{norm2}(\text{①}))\big)
  \end{aligned}
  $$
  - 정규화된 값은 경로 안에서만 쓰임
  - 토큰끼리 섞이는 곳은 att 하나 뿐임
  - post-LN → pre-LN 바뀐 이유 : post-LN은 학습 시작 시점에 출력층에 가까운 파라미터의 기울기가 큼. 그래서 큰 학습률을 쓰면 학습이 불안정해짐.

---

## 4.6 GPT 모델 만들기
- 토큰·위치 임베딩, 여러 블록, 최종 정규화, 출력 머리를 지나면 출력 텐서의 축들은 무엇을 뜻하는가?
- **Day 7 구현:** `GPTModel.forward` TODO를 확인한다.

## 4.7 텍스트 생성하기
- 마지막 위치에서 다음 토큰을 선택하고 입력에 붙여 반복하는 흐름을 설명한다. 학습 중 모든 위치의 점수를 계산하는 것과 비교한다.
- **Day 7 구현:** `generate_text_simple` TODO를 확인한다.

## 4.8 요약
- 한 블록의 두 shortcut과 GPT 전체의 반복 구조를 구분해 설명한다. 실제 텐서 모양은 노트북과 `selfcheck --day 7 --trace`에서 확인한다.

---

<p align="right">
  <a href="./03-attention.md">⬅ 이전 페이지</a>
  &nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;
  <a href="./05-training.md">다음 페이지 ➡</a>
</p>
