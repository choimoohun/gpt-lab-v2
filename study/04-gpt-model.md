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
> 토큰·위치 임베딩, 여러 블록, 최종 정규화, 출력 머리를 지나면 출력 텐서의 축들은 무엇을 뜻하는가?
> <br/>>**Day 7 구현:** `GPTModel.forward` TODO를 확인한다.

- 블록의 입구와 출구 다듬기
  ``` mermaid
  flowchart LR
    A[/"① 토큰 ID<br/>(B, T)"/] --> B["② tok_emb 조회<br/>(B, T, C)"]
    P[/"위치 번호 0 … T-1"/] --> Q["③ pos_emb 조회<br/>(T, C)"]
    B --> S["④ 더하기 → drop_emb<br/>(B, T, C)"]
    Q --> S
    S --> R["⑤ 트랜스포머 블록 × n_layers<br/>(B, T, C)"]
    R --> N["⑥ final_norm<br/>(B, T, C)"]
    N --> O["⑦ out_head<br/>(B, T, V)"]
    O --> L(["logits<br/>(B, T, V)"])
    classDef new fill:#fde68a,stroke:#b45309,color:#000
    classDef done fill:#e5e7eb,stroke:#6b7280,color:#000
    class B,Q,S,N,O new
    class R done
  ```
- **입구 : 토큰 임베딩 + 위치 임베딩**
  $$
  \underbrace{x_{b,t}}_{(C)} \;=\; \underbrace{\text{tok\_emb}\big[\,\text{id}_{b,t}\,\big]}_{\text{토큰 ID 번째 행, (C)}} \;+\; \underbrace{\text{pos\_emb}\big[\,t\,\big]}_{\text{t 번째 행, (C)}}
  $$
  - 위치 행렬은 서로 다른 샘플에 똑같이 더해짐 (토큰 행렬은 조회된 내용으로 구성됨)
  - 위치는 0~T-1까지만 사용됨. 위치 테이블 전체는 context_length까지 존재. 실제 T는 이보다 작을 수 있음
  - 같은 토큰도 위치가 다르면 다른 벡터가 됨 (서로 다른 위치 벡터가 더해지기 때문)
  - `tok_emb` : 토큰 임베딩 테이블. 크기 (V, C)
  - `pos_emb` : 위치 임베딩 테이블. 크기 (context_length, C)
  - 각 임베딩 벡터는 무작위 값에서 시작 → 학습하면서 바뀌는 파라미터
  - 둘의 합산 후, `drop_emb`를 거침(dropout)
- **블록 반복**
  - nn.Sequential의 반복 : norm1 → att → dropout → shortcut → norm2 → ff → dropout → shortcut
  - 각 블록은 (B, T, C) 형태의 행렬을 입력받아 동일한 형태로 출력
  - 각 블록은 자기만의 가중치를 따로 가짐
- **출구 : final_norm → out_head**
  - `final_norm` : LayerNorm 하나. 마지막 블록 출력을 정규화 함 (B, T, C 그대로)
  - `out_head` : `nn.Linear(C, V, bias=False)`. 저장된 가중치는 (V, C)
  - 한 칸의 점수 **logit**(out_head 결과)은 "위치의 최종 벡터"와 "토큰 v의 행"을 내적한 값 (softmax 거치기 전)
- **final_norm**
  - 이 모델은 정규화를 각 경로의 입구에서만 하는 방식(pre-LN) → 마지막 블록이 내보내는 값은 한 번도 정규화되지 않은 합
    ``` mermaid
    flowchart LR
      subgraph PRE["Pre-LN · 이 프로젝트, GPT-2"]
          direction LR
          A1[/"블록 입력"/] --> N1["norm"] --> F1["어텐션 또는 FF"] --> P1["+ 블록 입력"]
          A1 -->|정규화 전 값| P1
          P1 --> O1(["블록 출력<br/>정규화 안 됨"])
      end
      subgraph POST["Post-LN · 원조 Transformer 2017"]
          direction LR
          A2[/"블록 입력"/] --> F2["어텐션 또는 FF"] --> P2["+ 블록 입력"]
          A2 --> P2
          P2 --> N2["norm"] --> O2(["블록 출력<br/>정규화됨"])
      end
      classDef key fill:#fde68a,stroke:#b45309,color:#000
      class O1 key
    ```
    - 숏컷은 정규화힉 전 값을 그대로 더함
    - 블록 출력 = 정규화 안 된 입력 + 경로 결과 → 출력이 정규화 안 됨
    - 정규화가 없으면? out_head는 bias가 없는 선형 변환 → 입력 벡터 전체를 s배 하면 logits 300 개가 모두 s배 됨 → softmax 결과가 높은 값 위주로 튀게 됨
- **가중치 공유**
  - `tok_emb.weight`와 `out_head.weight`의 크기가 둘 다 V x C 
  - 두 행렬에서 **v번째 행은 모두 토큰 v 전용 벡터**
  - 모양이 같기 때문에 하나의 행렬을 두 곳에서 같이 쓸 수 있음 → "가중치 공유"
  - 어휘 수 V가 클수록 이 두 행렬이 전체에서 차지하는 비율이 커져서 절약 효과도 커짐

---

## 4.7 텍스트 생성하기
> 마지막 위치에서 다음 토큰을 선택하고 입력에 붙여 반복하는 흐름을 설명한다. 학습 중 모든 위치의 점수를 계산하는 것과 비교한다.
> <br/>**Day 7 구현:** `generate_text_simple` TODO를 확인한다.

- 텍스트 생성의 과정
  ``` mermaid
  flowchart TB
    P[/"프롬프트 토큰 ID<br/>(B, T)"/] --> C1
    subgraph LOOP["max_new_tokens번 반복"]
        direction TB
        C1["① 뒤쪽 context_size개만 자르기<br/>(B, T) 또는 (B, context_size)"] --> C2["② 모델 호출<br/>logits (B, T, V)"]
        C2 --> C3["③ 마지막 위치 줄만 꺼내기<br/>(B, V)"]
        C3 --> C4["④ 점수 1위 토큰 고르기<br/>(B, 1)"]
        C4 --> C5["⑤ 입력 뒤에 붙이기<br/>(B, T+1)"]
        C5 -->|다음 바퀴| C1
    end
    C5 --> R(["결과<br/>(B, T + max_new_tokens)"])
  ```
  - 모델 호출 → 마지막 위치에서 1위 토큰 고르기 → 입력 뒤에 붙이기
    - 입력의 마지막 위치 다음은 아직 아무도 정하지 않은 칸 
    - `logits[b, t, :]`는 위치 t 다음에 올 토큰들의 점수 → 마지막 줄의 점수로 그 칸에 올 토큰을 정하고, 정한 토큰을 입력에 붙여 다시 모델에 넣음
  - **프롬프트(prompt)** : 생성을 시작할 때 주는 앞부분 글 (토큰 ID로 바꿔서 넣음)
  - `max_new_tokens` : 새로 붙일 토큰의 수 (= 반복 횟수)
  - `context_size` : 모델에 한 번 넣을 수 있는 최대 토큰 수 (보통 `context_length`를 넘김)
  - **greedy** : 매번 점수 1위 토큰만 고르는 방식 (무작위성을 섞는 temperature 반영하지 않을 때)
- 학습과 생성의 차이
  - 같은 모델과 같은 forward를 사용
  - 하지만 **다음 토큰을 미리 알고 있느냐**에서 갈림
    | | 학습 | 생성 |
    | --- | --- | --- |
    | 입력 | 정답 문장 전체가 이미 있음 | 프롬프트만 있음 |
    | 모델 호출 | 샘플 당 1번 | 새 토큰마다 1 번 |
    | 쓰는 logits | T 줄 전부 (위치마다 정답과 비교) | 마지막 줄만 |
    | 결과 | loss (5장) | 붙여질 토큰 열 |
- 단계별 살펴보기
  - **단계 1 : 자르기**
    - 입력이 `context_size`보다 길면 **뒤쪽** `context_size`개만 남김 (`idx[:, -context_size]`)
    - 첫 축(샘플)은 전부 두고, 둘째 축(위치)에서 끝에서부터 `context_size`개를 가져옴
    - 기준이 뒤쪽인 이유 : 다음 토큰을 정하는 데 가장 가까운 문맥이 필요 & 마지막 토큰이 남아있어야 함
  - **단계 2 : 모델 호출과 `torch.no_grad()`**
    - 자른 입력을 `model(...)`에 넣어 logits (B, T, V)를 받음 (이전까지 구현한 `forward` 호출)
    - `torch.no_grad()`는 이 블록 안에서 일어난 계산의 기울기 정보를 기록하지 않게 하는 장치 (`requires_grad=False`)
    - 기울기 정보는 역전파(학습)할 때만 필요하고, 생성은 가중치를 바꾸지 않으므로 기록할 이유가 없음
    - dropout으로 인해 `model.eval()`은 결과가 달라질 수 있음
  - **단계 3 : 마지막 줄 꺼내기**
    - logits (B, T, V)에서 위치 축의 마지막만 꺼내 **(B, V)** 를 만듦
    - 쓰는 법 : `logits[:, -1, :]` 또는 `logits[:, -1]`
  - **단계 4 : 1위 고르기 argmax**
    - (B, V)에서 샘플마다 점수가 가장 큰 칸의 번호를 고름 (= 토큰 ID)
    - 뽑힌 토큰 ID를 **argmax**라고 부름 (argmax는 토큰값이 아닌 자리, ID를 의미)
    - softmax 전후에서 점수의 순서는 달라지지 않음 → 확률값이 필요 없는 greedy 방식에서는 softmax를 건너뛰어도 됨 (무작위 선택은 확률이 필요함)
  - **단계 5 : 붙이기**
    - 원래 `idx` (B, T) 뒤에 4단계에서 뽑은 결과 (B, 1)을 위치 축 방향으로 이어붙여 (B, T+1)을 만듦 
    - `torch.cat` 함수 → 텐서 여러 개를 한 축 방향으로 이어붙여줌

---

## 4.8 요약
> 한 블록의 두 shortcut과 GPT 전체의 반복 구조를 구분해 설명한다. 실제 텐서 모양은 노트북과 `selfcheck --day 7 --trace`에서 확인한다.
- 전체 구조 보기 (Smoke 설정 블록 2 개 기준)
  ``` mermaid
  flowchart TB
    E[/"임베딩 합 tok + pos<br/>(B, T, C)"/] --> B1N1
    subgraph BLK1["trf_blocks[0]"]
        direction TB
        B1N1["norm1 → att → drop"] --> B1A["① + 블록 입력"]
        B1A --> B1N2["norm2 → ff → drop"] --> B1B["② + ① 결과"]
    end
    E -.->|숏컷 ①| B1A
    B1A -.->|숏컷 ②| B1B
    B1B -->|반복: 출력 = 다음 입력| B2N1
    subgraph BLK2["trf_blocks[1]"]
        direction TB
        B2N1["norm1 → att → drop"] --> B2A["① + 블록 입력"]
        B2A --> B2N2["norm2 → ff → drop"] --> B2B["② + ① 결과"]
    end
    B1B -.->|숏컷 ①| B2A
    B2A -.->|숏컷 ②| B2B
    B2B --> F["final_norm → out_head"] --> L(["logits (B, T, V)"])
    classDef add fill:#fde68a,stroke:#b45309,color:#000
    class B1A,B1B,B2A,B2B add
  ```
- 4장 전체 정리
  | 절 | 부품 | 입력 → 출력 | 핵심 |
  | --- | --- | --- | --- |
  | 4.1 | 전체 구조 | ID (B,T) → logits (B,T,V) | 블록이 모양을 유지해서 반복할 수 있음 |
  | 4.2 | LayerNorm | (B,T,C) → (B,T,C) | 토큰마다 칸들을 평균 0·분산 1로 맞춘 뒤 scale·shift |
  | 4.3 | FeedForward | C → 4C → GELU → C | 토큰끼리는 안 섞고 칸끼리 섞음. 비선형 |
  | 4.4 | 숏컷 | 경로 결과 + 입력 | 경로가 0이어도 입력이 남음. 기울기 1 + ... |
  | 4.5 | TransformerBlock | (B,T,C) → (B,T,C) | pre-LN, 두 숏컷 모두 정규화 전 값을 더함 |
  | 4.6 | GPTModel | (B,T) → (B,T,V) | 입구 tok+pos, 출구 final_norm→out_head |
  | 4.7 | 생성 | (B,T) → (B,T+n) | 마지막 줄 argmax를 붙여 반복 |

---

<p align="right">
  <a href="./03-attention.md">⬅ 이전 페이지</a>
  &nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;
  <a href="./05-training.md">다음 페이지 ➡</a>
</p>
