[⬅ overview](./00-overview.md)

---
# 3장 어텐션 메커니즘 구현하기

> - 3.1 긴 시퀀스 모델링의 문제점
> - 3.2 어텐션 메커니즘으로 데이터 의존성 포착하기
> - 3.3 셀프 어텐션으로 입력의 서로 다른 부분에 주의 기울이기
>   - 3.3.1 훈련 가능한 가중치가 없는 간단한 셀프 어텐션 메커니즘
>   - 3.3.2 모든 입력 토큰에 대해 어텐션 가중치 계산하기
> - 3.4 훈련 가능한 가중치를 가진 셀프 어텐션 구현하기
>   - 3.4.1 단계별로 어텐션 가중치 계산하기
>   - 3.4.2 셀프 어텐션 파이썬 클래스 구현하기
> - 3.5 코잘 어텐션으로 미래의 단어를 감추기
>   - 3.5.1 코잘 어텐션 마스크 적용하기
>   - 3.5.2 드롭아웃으로 어텐션 가중치에 추가적으로 마스킹하기
>   - 3.5.3 코잘 어텐션 클래스 구현하기
> - 3.6 싱글 헤드 어텐션을 멀티 헤드 어텐션으로 확장하기
>   - 3.6.1 여러 개의 싱글 헤드 어텐션 층 쌓기
>   - 3.6.2 가중치 분할로 멀티 헤드 어텐션 구현하기
> - 3.7 요약

## 토큰 간의 정보 교환
``` mermaid
flowchart LR
    IN[/"2장 결과<br/>토큰 임베딩 + 위치 임베딩<br/>(B, T, D)"/]
    QKV["3.4 학습되는 변환 3개<br/>질문·열쇠·내용 만들기"]
    SC["3.3 점수 계산<br/>토큰끼리 얼마나 관련 있나"]
    MASK["3.5 미래 가리기<br/>오른쪽 토큰 점수 제거"]
    SM["3.3 softmax<br/>점수를 합 1 가중치로"]
    SUM["3.3 가중합<br/>가중치대로 내용 섞기"]
    HEAD["3.6 여러 head<br/>이 과정을 나눠서 동시에"]
    OUT([" 어텐션 출력<br/>(B, T, D)<br/>다음 부품(4장)으로"])
    IN --> QKV --> SC --> MASK --> SM --> SUM --> OUT
    HEAD -.->|"위 과정을 head 수만큼 복제"| SC
```

---

## 3.1 긴 시퀀스 모델링의 문제점
> 길어진 입력에서 멀리 떨어진 단어의 관계를 다뤄야 하는 이유는 무엇인가?
- **장면** : `철수가 책을 읽었다. 시간이 많이 지나서 비가 그쳤다. 그는` 다음에 올 토큰 → "그" ?
  ``` mermaid
  flowchart LR
    T0(["0번 철수가"]) --- T1(["1번 책을"]) --- T2(["2번 읽었다"]) --- T3(["3번 시간이"]) --- T4(["4번 많이"]) --- T5(["5번 지나서"]) --- T6(["6번 비가"]) --- T7(["7번 그쳤다"]) --- T8(["8번 그는"])
    T8 -. "필요한 정보: 0번 철수 (거리 8)" .-> T0
  ```
- 문제점 : FeedForward 층은 토큰마다 따로 계산함. **각 계산을 독립적으로 진행** 
  - 토큰 사이에 정보를 옮기는 새 장치 필요
- 요구사항 :
  - **거리에 상관 없이** 필요한 토큰을 직접 볼 수 있어야 함. (8번-0번 사이에 바로 소통 가능해야 함)
  - 필요한 토큰이 **어느 위치에 있는지는 문장마다 다름** → 위치만으로 관계를 고정해둘 수 없음

---

## 3.2 어텐션 메커니즘으로 데이터 의존성 포착하기
> 현재 위치가 참고할 다른 위치의 중요도를 입력에 따라 바꾸는 것이 어떤 의미인가?
- **어텐션** : 현재 위치의 출력을 만들 때 다른 위치마다 중요도 숫자(가중치)를 매기고 그 비율대로 정보를 섞는 방식
- 어텐션의 가중치는 **입력에 따라 바뀌는 가중치**임
  ``` mermaid
  flowchart TB
    subgraph FIX["방식 A: 고정 가중치 (MNIST Affine과 같은 성질)"]
        FA[/"문장 1: 철수가 / 책을 / 읽었다 / 그는"/]
        FB[/"문장 2: 책이 / 철수에게 / 왔다 / 그는"/]
        FW[("가중치 고정<br/>0.25 / 0.25 / 0.25 / 0.25")]
        FA --> FW
        FB --> FW
        FR1(["문장 1 결과: 철수 25%"])
        FR2(["문장 2 결과: 철수 25%"])
        FW --> FR1
        FW --> FR2
    end
    subgraph ATT["방식 B: 어텐션 (가중치를 입력에서 계산)"]
        AA[/"문장 1: 철수가 / 책을 / 읽었다 / 그는"/]
        AB[/"문장 2: 책이 / 철수에게 / 왔다 / 그는"/]
        AC1["그는 ↔ 앞 토큰들 관련도 계산"]
        AC2["그는 ↔ 앞 토큰들 관련도 계산"]
        AW1(["문장 1 가중치<br/>0.70 / 0.10 / 0.10 / 0.10"])
        AW2(["문장 2 가중치<br/>0.10 / 0.60 / 0.10 / 0.20"])
        AA --> AC1 --> AW1
        AB --> AC2 --> AW2
    end
  ```
  - 공통점 : 두 방식 모두 가중치를 "학습"함
  - 차이점 :
    - 고정 가중치 방식은 학습이 끝나면 값이 굳음 → 추론에 쓰일 때 어떤 입력이 들어와도 같은 가중치 사용
    - 어텐션에서 학습하는 것은 가중치 자체가 아니라 **가중치를 만들어내는 규칙**임
- 어텐션과 고정 가중치의 관계
  - 어텐션은 가중치를 만드는 "규칙"을 학습하는 동시에, 고정된 위치 관계를 다루는 일도 할 수 있는 더 넓은 방식임.
  - 한국어 조사 "가/을"은 바로 앞 명사에 붙고, 영어에서 관사 "the"는 뒤에 오는 명사와 이어짐
  - 이런 국소 관계에는 고정 가중치가 잘 맞음.
  - 어텐션도 학습 결과로 "바로 앞 토큰만 크게 보는" head를 만들어내는 경우가 많다고 알려져 있음
  - 즉, 어텐션은 고정 패턴을 포함할 수 있는 더 일반적인 방식임

---

## 3.3 셀프 어텐션으로 입력의 서로 다른 부분에 주의 기울이기
> ‘셀프’는 무엇을 가리키며, 한 토큰의 출력을 만들 때 다른 토큰들은 어떻게 참여하는가?
- 어텐션은 임베딩 벡터가 비슷한 토큰일수록 관련이 깊다고 보고, 더 많이 섞음
- 어텐션의 핵심 계산 세 단계
  - **점수** : 각 토큰이 다른 토큰들을 얼마나 볼지 정함
  - **softmax** : 점수를 확률로 변환
  - **가중합** : 비율대로 섞음
  ``` mermaid
  flowchart LR
    IN[/"들어오는 벡터<br/>토큰마다 64개"/]
    subgraph ATT["어텐션 층"]
        T["① 변환 3개 (3.4)"]
        S["② 점수 (3.3)"]
        SC["÷√D (3.4)"]
        MK["미래 가리기 (3.5)"]
        SM["③ softmax (3.3)"]
        SUM["④ 가중합 (3.3)"]
        HD["head 나누기·합치기 (3.6)"]
    end
    OUT(["문맥 벡터<br/>토큰마다 64개"])
    IN --> T --> S --> SC --> MK --> SM --> SUM --> HD --> OUT
    classDef now fill:#f6d365,stroke:#b8860b,color:#000
    classDef later stroke-dasharray: 5 5
    class S,SM,SUM now
    class T,SC,MK,HD later
  ```
- "셀프" : 같은 입력 안의 토큰들만 참고한다는 뜻.

### 3.3.1 훈련 가능한 가중치가 없는 간단한 셀프 어텐션 메커니즘
> 유사도 점수 → 가중치 → 가중 평균의 순서를 작은 숫자로 따라간다.
- 입력에서의 **한 토큰에 대한 새로운 벡터**를 만드는 과정
  - 점수 → softmax → 가중합
  ``` mermaid
  flowchart LR
    IN[/"'그'의 벡터 | 1, 0.5 |<br/>상대 벡터<br/>'철수' | 1, 1 |<br/>'가' | 1, -1 |<br/>'그' | 1, 0.5 |"/]
    S["② 점수<br/>'그'와 각 상대의 내적"]
    SV[("점수<br/>'철수' 1.50<br/>'가' 0.50<br/>'그' 1.25")]
    SM["③ softmax<br/>합이 1인 비율로"]
    WV[("가중치<br/>'철수' 0.47<br/>'가' 0.17<br/>'그' 0.36")]
    SUM["④ 가중합<br/>비율대로 벡터 섞기"]
    OUT(["'그'의 문맥 벡터<br/>| 1.00, 0.48 |"])
    IN --> S --> SV --> SM --> WV --> SUM --> OUT
    IN -->|"섞을 재료: 세 벡터"| SUM
  ```
- **점수** : 내적
  - (위 예시 기준) "그"라는 벡터와 각 토큰의 벡터를 내적
  - 왜 내적인가? : 내적은 두 벡터가 얼마나 비슷한지를 숫자 하나로 나타냄.
    - 내적은 두 벡터의 같은 자리끼리 곱해서 전부 더함 → 같은 쪽(같은 부호)이면 값이 증가
    - 길이에 따라
    - 방향: 어떤 종류의 정보인가 (주제나 문법 역할의 일치 여부)
    - 길이: 그 신호가 얼마나 강하고 확신에 차 있는가 (길이가 길면 softmax가 한 key에 몰리는 날카로운 분포)
- **softmax** : 점수 → 비율
  - 산출된 점수들이 1.50, 0.50, 1.25라면 합이 1이 아니라서 비율로 쓸 수 없음. 
  - 단순히 sum을 바탕으로 비율로 만든다면? → 음수 처리 불가
  - softmax의 장점 : 
    - 음수 처리 가능
    - 점수들이 얼마나 퍼져 있느냐(분산, 스케일)가 클수록 큰 쪽은 더 커지고 작은 쪽은 더 작아짐
    - 내적에서 길이를 반영하여, 각 토큰에 대한 key가 많은 상황에서도 집중해야 할 대상에 집중할 수 있게 해줌
- **가중합** : 비율대로 섞기
  ``` mermaid
  flowchart LR
    V1[/"'철수' | 1, 1 |"/]
    V2[/"'가' | 1, -1 |"/]
    V3[/"'그' | 1, 0.5 |"/]
    M1["× 0.47"]
    M2["× 0.17"]
    M3["× 0.36"]
    P1[("| 0.47, 0.47 |")]
    P2[("| 0.17, -0.17 |")]
    P3[("| 0.36, 0.18 |")]
    ADD["자리별로 더하기"]
    OUT(["'그'의 문맥 벡터<br/>| 1.00, 0.48 |"])
    V1 --> M1 --> P1 --> ADD
    V2 --> M2 --> P2 --> ADD
    V3 --> M3 --> P3 --> ADD
    ADD --> OUT
  ```
  - 결과적으로 하나의 토큰에 대해, 다른 토큰과의 연관성이 반영된 하나의 결과값이 탄생함

### 3.3.2 모든 입력 토큰에 대해 어텐션 가중치 계산하기
> 한 토큰의 계산을 모든 토큰으로 늘리면 점수·가중치 행렬의 각 축은 무엇을 뜻하는가?
``` mermaid
flowchart LR
    IN[/"들어오는 벡터 3줄<br/>'철수' | 1, 1 |<br/>'가' | 1, -1 |<br/>'그' | 1, 0.5 |"/]
    S["② 점수<br/>모든 짝의 내적<br/>3 × 3 = 9칸"]
    SV[("점수 표<br/>3행 3열")]
    SM["③ softmax<br/>행마다 따로"]
    WV[("가중치 표<br/>3행 3열<br/>행마다 합 1")]
    SUM["④ 가중합<br/>행마다 섞기"]
    OUT(["문맥 벡터 3줄<br/>'철수' | 1.00, 0.67 |<br/>'가' | 1.00, -0.55 |<br/>'그' | 1.00, 0.48 |"])
    IN --> S --> SV --> SM --> WV --> SUM --> OUT
    IN -->|"섞을 재료"| SUM
```
- 점수 계산 : **(T, D) x (D, T) → (T, T)**
  - 입력을 전치한 (D, T)를 곱함 (행렬 곱은 내적으로 구성됨)
  - $S = QK^{T}$
  $$
  \underbrace{\begin{bmatrix} \text{—}\ \mathbf{q}_1\ \text{—} \\ \text{—}\ \mathbf{q}_2\ \text{—} \\ \text{—}\ \mathbf{q}_3\ \text{—} \end{bmatrix}}_{Q\ (T,\,D)}
  \underbrace{\begin{bmatrix} | & | & | \\ \mathbf{k}_1 & \mathbf{k}_2 & \mathbf{k}_3 \\ | & | & | \end{bmatrix}}_{K^\top\ (D,\,T)}
  =
  \underbrace{\begin{bmatrix} \mathbf{q}_1\!\cdot\!\mathbf{k}_1 & \mathbf{q}_1\!\cdot\!\mathbf{k}_2 & \mathbf{q}_1\!\cdot\!\mathbf{k}_3 \\ \mathbf{q}_2\!\cdot\!\mathbf{k}_1 & \mathbf{q}_2\!\cdot\!\mathbf{k}_2 & \mathbf{q}_2\!\cdot\!\mathbf{k}_3 \\ \mathbf{q}_3\!\cdot\!\mathbf{k}_1 & \mathbf{q}_3\!\cdot\!\mathbf{k}_2 & \mathbf{q}_3\!\cdot\!\mathbf{k}_3 \end{bmatrix}}_{S\ (T,\,T)}
  $$
  - 예시
    $$
    \underbrace{\begin{bmatrix} 1 & 1 \\ 1 & -1 \\ 1 & 0.5 \end{bmatrix}}_{Q\ (3,\,2)}
    \underbrace{\begin{bmatrix} 1 & 1 & 1 \\ 1 & -1 & 0.5 \end{bmatrix}}_{K^\top\ (2,\,3)}
    =
    \underbrace{\begin{bmatrix} 2 & 0 & 1.5 \\ 0 & 2 & 0.5 \\ 1.5 & 0.5 & 1.25 \end{bmatrix}}_{S\ (3,\,3)}
    $$

- softmax 계산 : **(T, T) → (T, T)**
  - shape는 바뀌지 않고, 값만 비율로 바뀜
  - 입력으로 들어온 (T, T)의 행마다 계산함 (각 q에 대한 k들의 확률)
  - 결과로 만들어진 (T, T)를 "가중치 행렬" A라고 함
    $$
    \begin{bmatrix} s_{i1} & s_{i2} & s_{i3} \end{bmatrix}
    \;\rightarrow\;
    \begin{bmatrix} a_{i1} & a_{i2} & a_{i3} \end{bmatrix},
    \qquad
    a_{ij} = \frac{e^{s_{ij}}}{e^{s_{i1}} + e^{s_{i2}} + e^{s_{i3}}}
    $$
  - 예시
    $$
    a_{31} = \frac{e^{1.5}}{e^{1.5}+e^{0.5}+e^{1.25}} = \frac{4.48}{9.62} = 0.47,\quad
    a_{32} = \frac{1.65}{9.62} = 0.17,\quad
    a_{33} = \frac{3.49}{9.62} = 0.36
    $$
- 가중합 계산 : **(T, T) x (T, D) → (T, D)**
  - 왼쪽의 (T, T)는 가중치 행렬, (T, D)는 입력
  - 입력의 값을 업데이트 하는 과정임. 지금까지 점수 → softmax를 거쳐 만든 가중치를 반영
  - $Z = AV$
    $$
    \underbrace{\begin{bmatrix} a_{11} & a_{12} & a_{13} \\ a_{21} & a_{22} & a_{23} \\ a_{31} & a_{32} & a_{33} \end{bmatrix}}_{A\ (T,\,T)}
    \underbrace{\begin{bmatrix} \text{—}\ \mathbf{v}_1\ \text{—} \\ \text{—}\ \mathbf{v}_2\ \text{—} \\ \text{—}\ \mathbf{v}_3\ \text{—} \end{bmatrix}}_{V\ (T,\,D)}
    =
    \underbrace{\begin{bmatrix} \text{—}\ a_{11}\mathbf{v}_1 + a_{12}\mathbf{v}_2 + a_{13}\mathbf{v}_3\ \text{—} \\ \text{—}\ a_{21}\mathbf{v}_1 + a_{22}\mathbf{v}_2 + a_{23}\mathbf{v}_3\ \text{—} \\ \text{—}\ a_{31}\mathbf{v}_1 + a_{32}\mathbf{v}_2 + a_{33}\mathbf{v}_3\ \text{—} \end{bmatrix}}_{Z\ (T,\,D)}
    $$
  - 예시
    $$
    \mathbf{z}_3 = 0.47\begin{bmatrix} 1 & 1 \end{bmatrix} + 0.17\begin{bmatrix} 1 & -1 \end{bmatrix} + 0.36\begin{bmatrix} 1 & 0.5 \end{bmatrix} = \begin{bmatrix} 1.00 & 0.48 \end{bmatrix}
    $$
- 배치까지 반영하면 앞에 B가 붙어 (B, T, D)가 됨. 
  - B는 그대로 따라가기만 하고, 샘플끼리 섞이지 않음 → "셀프" 어텐션
  - 전치할 때는 B를 건드리지 않고 마지막 두 축(T, D)만 바꿈
- 세 단계 요약
$$
\underbrace{Q}_{(T,D)},\ \underbrace{K^\top}_{(D,T)} \;\xrightarrow{\ \text{곱}\ }\; \underbrace{S}_{(T,T)} \;\xrightarrow{\ \text{행마다 softmax}\ }\; \underbrace{A}_{(T,T)} \;\xrightarrow{\ \times V\ }\; \underbrace{Z}_{(T,D)}
$$

---

## 3.4 훈련 가능한 가중치를 가진 셀프 어텐션 구현하기
> 고정된 입력 유사도 대신 학습 가능한 변환을 두면 무엇을 조정할 수 있는가?
  ``` mermaid
  flowchart LR
    IN[/"들어오는 벡터<br/>(T, d_in)"/]
    subgraph ATT["어텐션 층"]
        T["① 변환 3개<br/>query · key · value"]
        S["② 점수"]
        SC["÷√D"]
        MK["미래 가리기 (3.5)"]
        SM["③ softmax"]
        SUM["④ 가중합"]
        HD["head 나누기·합치기 (3.6)"]
    end
    OUT(["문맥 벡터<br/>(T, d_out)"])
    IN --> T --> S --> SC --> MK --> SM --> SUM --> HD --> OUT
    classDef now fill:#f6d365,stroke:#b8860b,color:#000
    classDef done fill:#cfe8cf,stroke:#4a7c4a,color:#000
    classDef later stroke-dasharray: 5 5
    class T,SC now
    class S,SM,SUM done
    class MK,HD later
  ```
- 지금까지의 점수 → softmax → 가중합 계산의 한계 
  - 위의 내용에서는 입력 벡터 하나가 그자체로 Q, K, V의 역할을 모두 맡음
  - $s_{ij} = \mathbf{x}_i \cdot \mathbf{x}_j$
  - 제약 
    - **대칭** : $x_i \cdot x_j = x_j \cdot x_i$이므로, i가 j를 보는 점수와 j가 i를 보는 점수가 항상 같다는 문제
    - **자기 점수 고정** : 자기 자신을 보는 점수는 $s_{ii} = x_i \cdot x_j$, 즉 자기 길이의 제곱으로 정해짐 → 다른 토큰이 자기보다 길지 않으면 항상 자기 점수가 가장 큼
    - **재료 고정** : 가중합으로 섞는 재료도 $x_j$ 고정
- **변환** : 이제부터는 학습되는 행렬 3 개를 사용해서 입력 벡터를 별도의 Q, K, V를 만듦
  - **query** : 내가 무엇을 찾는가? (보는 쪽, 점수표의 행) → $W_q$
  - **key** : 나는 어떤 찾기에 맞는가? (보이는 쪽, 점수표의 열) → $W_k$
  - **value** : 내가 보였을 때 건내줄 내용 (가중합의 재료) → $W_v$
  $$
  \underbrace{Q}_{(T,\,d_{out})} = \underbrace{X}_{(T,\,d_{in})} \times \underbrace{W_q}_{(d_{in},\,d_{out})},\qquad
  K = X \times W_k,\qquad
  V = X \times W_v
  $$
  - $X$ : 들어오는 벡터를 행으로 쌓은 것. 전체 과정에 걸쳐 고정된 X값이 있는 게 아니라, 각 단계마다 들어오는 값을 의미
  - $d_{in}$ : 들어오는 벡터 X의 차원
  - $d_{out}$ : 변환 후 결과 벡터의 차원
- 학습 가능한 변환으로 Q, K, V를 새롭게 만들면, "누가 누구를 얼마나 볼지(가중치 A)"와 "보였을 때 무엇을 건네줄지(가중합의 재료 V)"를 따로 학습할 수 있게 된다.
  - $W_q ≠ W_k$이면, $s_{ij} ≠ s_{ji}$일 수 있음 → 대칭이 깨짐
  - $s_{ii} = q_i \cdot k_i$가 더는 길이의 제곱이 아님 → 자기 점수가 가장 크다는 보장이 사라짐
  - 가중합의 제료가 $v_j$로 바뀌어 건네줄 내용을 $W_v$로 따로 학습할 수 있음
- "학습하는 것은 가중치 자체가 아니라, **가중치를 만들어내는 규칙**"이라는 말에서 규칙이 결국 **$W_q$, $W_k$, $W_v$**임

### 3.4.1 단계별로 어텐션 가중치 계산하기
> query·key·value, 점수의 크기 조정, softmax, value 합산을 순서대로 설명한다.
``` mermaid
flowchart LR
    X[/"① 입력 X (T, d_in)<br/>'철수' | 1, 1 |<br/>'가' | 1, -1 |<br/>'그' | 1, 0.5 |"/]
    W[("학습되는 행렬<br/>W_q, W_k, W_v<br/>각 (d_in, d_out)")]
    T["① 변환<br/>X × W"]
    QKV[("Q, K, V<br/>각 (T, d_out)")]
    S["② 점수<br/>Q × K전치"]
    SC["②-1 ÷√D"]
    SM["③ softmax<br/>행마다"]
    A[("A (T, T)<br/>얼마나 볼지")]
    SUM["④ 가중합<br/>A × V"]
    Z(["문맥 벡터 Z (T, d_out)"])
    X --> T
    W --> T
    T --> QKV --> S --> SC --> SM --> A --> SUM --> Z
    QKV -->|"V = 무엇을 건네줄지"| SUM
```
- 1단계 : **변환**
  - $Q = X \times W_q$
    $$
    \mathbf{q}_i =
    \begin{bmatrix} x_{i1} & x_{i2} & \cdots & x_{i\,d_{in}} \end{bmatrix}
    \times
    \begin{bmatrix}
    w_{11} & w_{12} & \cdots & w_{1\,d_{out}} \\
    w_{21} & w_{22} & \cdots & w_{2\,d_{out}} \\
    \vdots & \vdots & \ddots & \vdots \\
    w_{d_{in}1} & w_{d_{in}2} & \cdots & w_{d_{in}d_{out}}
    \end{bmatrix}
    =
    \begin{bmatrix} q_{i1} & q_{i2} & \cdots & q_{i\,d_{out}} \end{bmatrix}
    $$
    - $W_q$, $W_k$, $W_v$에 대해 각각 적용
- 2단계 : **점수**
  - $S = Q \times K^T$
    $$
    \underbrace{\begin{bmatrix} 1 & 2 \\ -1 & -2 \\ 0.5 & 1 \end{bmatrix}}_{Q\ (3,\,2)}
    \times
    \underbrace{\begin{bmatrix} 1 & 1 & 1 \\ 1 & -1 & 0.5 \end{bmatrix}}_{K^\top\ (2,\,3)}
    =
    \underbrace{\begin{bmatrix} 3 & -1 & 2 \\ -3 & 1 & -2 \\ 1.5 & -0.5 & 1 \end{bmatrix}}_{S\ (3,\,3)}
    $$
    - 중요 포인트 : 대칭이 깨짐, 자기 점수가 더이상 길이의 제곱이 아님
- 3단계 : **크기 조정**
  - $S \div \sqrt{D}$
  - $D$ : query와 key 벡터의 차원
  - 나눗셈의 의미 : 차원 D 때문에 점수의 퍼짐(표준편차)이 커지는 효과 제거
    - 직관 : 내적 = ±값 D개의 합 → 서로 상쇄되어 최대 D가 아닌 약 ±√D 범위의 흔들림
      - 예 : D=512면 무관한 q, k끼리도 점수가 약 ±22 → softmax가 one-hot으로 굳는 문제
      - √512로 나눈 뒤에는 비교 가능한 분포로 회복
    - 가정 : query와 key의 각 성분이 독립, 평균 0, 분산 1
      - 학습 초기의 실제 상태(가중치 초기화, LayerNorm)이자 "관계없는 쌍"의 기준선
      - 학습 초기에 softmax가 굳으면 기울기 소실로 학습 자체가 불가능 → 이 시점의 스케일이 가장 중요
      - 분산이 1이 아니어도 점수 분산은 $D \sigma_q^2 \sigma_k^2$로 D에 비례 → √D로 D 의존성만 제거, 남는 상수는 $W_Q, W_K$가 흡수
      - 실제로 관련 있는 쌍은 같은 자리 곱이 + 쪽으로 쏠림 → 잡음 기준선 위로 튀어나오는 신호
    - 계산 : 같은 자리 곱 $q_dk_d$의 분산 $1 \times 1 = 1$ → 독립적인 D개 합의 분산 D → 표준편차 √D
      $$
      \operatorname{Var}\!\left(\sum_{d=1}^{D} q_d k_d\right) = D
      \quad\Rightarrow\quad
      \operatorname{Var}\!\left(\frac{\mathbf{q}\cdot\mathbf{k}}{\sqrt{D}}\right) = 1
      $$
    - 적용 시점 : 학습·추론 전 과정에서 항상 적용되는 고정 상수
      - 계산 결과는 $W_Q$에 $1/\sqrt{D}$를 미리 곱한 것과 동일 → 모델은 나눗셈이 있는 구조를 전제로 학습
      - 더 날카로운 집중이 필요하면 q, k의 길이를 키우는 방식으로 학습 → 표현력 제한 없음
      - 학습 후 나눗셈을 제거하면 모든 점수가 √D배 → 학습한 것과 다른 함수
      - LayerNorm이 매 층, 매 스텝에서 입력 스케일을 유지 → 잡음 기준선의 의미 유지
      - 차원과 무관하게 비슷한 가중치 범위 유지 → 모델 크기가 달라도 같은 하이퍼파라미터 사용 가능
      - 비유 : 길이 단위를 cm로 정하면 끝까지 cm로 측정하는 것과 같은 원리
- 4단계 : **softmax**
  $$
  a_{ij} = \frac{e^{\,s_{ij}/\sqrt{D}}}{\sum_{m} e^{\,s_{im}/\sqrt{D}}}
  $$
- 5단계 : **가중합**
$$
\underbrace{X}_{(T,\,d_{in})}
\xrightarrow{\ \times W_q,\ W_k,\ W_v\ }
\underbrace{Q,\,K,\,V}_{(T,\,d_{out})}
\xrightarrow{\ Q \times K^\top\ }
\underbrace{S}_{(T,\,T)}
\xrightarrow{\ \div\sqrt{D}\ }
\xrightarrow{\ \text{행마다 softmax}\ }
\underbrace{A}_{(T,\,T)}
\xrightarrow{\ A \times V\ }
\underbrace{Z}_{(T,\,d_{out})}
$$

### 3.4.2 셀프 어텐션 파이썬 클래스 구현하기
> 단계별 계산을 하나의 모듈로 묶을 때 입력·출력의 모양과 학습할 가중치를 구분한다.
- 수식으로 본 계산을 클래스 하나로 묶기
- 요구사항
  - 학습될 행렬 3개($W_q$, $W_k$, $W_v$)를 한 번 만들어 계속 보관하기
  - 입력이 들어올 때마다 새로 계산하고 버리는 것 : $Q$, $K$, $V$ → 점수 → 가중치 → 문맥 벡터
  ``` mermaid
  flowchart LR
    X[/"입력 x (T, d_in)<br/>'철수' | 1, 1 |<br/>'가' | 1, -1 |<br/>'그' | 1, 0.5 |"/]
    subgraph SA["셀프 어텐션 클래스"]
        subgraph INIT["① __init__ : 만들 때 한 번"]
            W[("② 학습되는 행렬 3개<br/>W_query, W_key, W_value<br/>각 nn.Linear(d_in, d_out)")]
        end
        subgraph FWD["③ forward : 호출할 때마다"]
            T["변환<br/>x × W"]
            S["점수<br/>Q × K전치 ÷√D"]
            SM["softmax<br/>행마다"]
            SUM["가중합<br/>A × V"]
        end
    end
    Z([" ④ 문맥 벡터 (T, d_out)<br/>'철수' | 1.765, 0.765 |<br/>'가' | 0.253, -0.747 |<br/>'그' | 1.570, 0.570 |"])
    X --> T
    W --> T
    T --> S --> SM --> SUM --> Z
    classDef keep fill:#f6d365,stroke:#b8860b,color:#000
    class W keep
  ```
- 기본 설계
  - 클래스 틀 : PyTorch에서 모델 부품은 nn.Module을 상속한 클래스로 만듦
    - `nn.Module` : 학습할 값을 보관하고, 입력을 받아 계산하는 부품의 기본 틀
    - `nn.Module`의 함수 : `__init__(self, d_in, d_out)`, `forward(self, x)`
  - 학습되는 것 vs 매번 계산되는 것
    - `W_q`, `W_k`, `W_v` → `__init__`에서 생성 후 재사용
    - `Q`, `K`, `S`, `A`, `V`, `Z` → `forward`에서 생성하며, 입력마다 새로 계산
  - `nn.Linear` : 학습되는 행렬을 담는 그릇
    - `nn.Module`의 `__init__`에서 만들어짐
    - 주의사항 : nn.Linear는 (d_out, d_in)으로 저장함 → 전치된 형태임을 고려
  - 입력, 출력 모양
    - 입력 x : (T, d_in)
    - 입력 x (배치 포함) : (B, T, d_in)
    - 가중치 A : (B, T, T)
    - 출력 Z : (B, T, d_out)

---

## 3.5 코잘 어텐션으로 미래의 단어를 감추기
> 다음 토큰을 예측하는 위치에서 미래의 정답을 보면 왜 문제가 되는가?
``` mermaid
flowchart LR
    IN[/"들어오는 벡터<br/>(T, d_in)"/]
    subgraph ATT["어텐션 층"]
        T["① 변환 3개"]
        S["② 점수"]
        SC["÷√D"]
        MK["미래 가리기 (3.5.1)"]
        SM["③ softmax"]
        DR["dropout (3.5.2)"]
        SUM["④ 가중합"]
        HD["head 나누기·합치기 (3.6)"]
    end
    OUT([" 문맥 벡터<br/>(T, d_out)"])
    IN --> T --> S --> SC --> MK --> SM --> DR --> SUM --> HD --> OUT
    classDef now fill:#f6d365,stroke:#b8860b,color:#000
    classDef done fill:#cfe8cf,stroke:#4a7c4a,color:#000
    classDef later stroke-dasharray: 5 5
    class MK,DR now
    class T,S,SC,SM,SUM done
    class HD later
```
- 문제점 : 정답이 입력에 들어 있음 → **자기보다 뒤에 있는 토큰을 봄**
  $$
  \underbrace{\begin{bmatrix}
  0.644 & \boxed{0.038} & \boxed{0.318} \\
  0.050 & 0.848 & \boxed{0.102} \\
  0.514 & 0.125 & 0.361
  \end{bmatrix}}_{A\ (T,\,T)\quad \text{행: 보는 쪽 `철수' `가' `그'} \space / \space \text{열: 보이는 쪽}}
  $$
  - **상삼각** : 주대각선 위쪽의 부분만 모은 것 (네모칸)
  - 가중치 표에서 행은 보는 토큰, 열은 보이는 토큰임
  - "뒤를 본다" = "`열 번호 > 행 번호`인 칸" → 상삼각 
- 상삼각 문제의 결과
  - **학습 중** : 모델은 앞 문맥에서 다음 토큰을 추론하는 법을 배우지 않고, 오른쪽 토큰을 그대로 가져온다는 "쉬운 규칙"을 배움 → 손실은 잘 줄어들지만, 실제 예측 능력을 생기지 않음
  - **생성할 때** : 문장을 생성할 때는 다음 토큰이 없음 → 오른쪽 토큰을 보는 데 의존하던 모델은 학습 때와 다른 조건에 놓이고, 배운 규칙을 쓸 수 없음.
- **causal mask**
  - 다른 옵션 : 앞 문장 부분을 하나씩 따로 넣는 방법 → 같은 계산을 여러 번 반복함
  - 마스킹 방법 : 계산을 한 번만 하면서 결과는 앞 부분을 T번 따로 계산한 것과 같아짐
  - **코잘(causal)** : 원인이 결과보다 앞에 있음 → 출력이 자기 위치와 앞쪽 "입력"에만 의존
  - **마스크(mask)** : 가릴 칸을 표시한 (T, T)표 → 행렬에서 상삼각 부분만 남기고 나머지는 0으로 만듦

### 3.5.1 코잘 어텐션 마스크 적용하기
> 각 위치가 참고할 수 있는 범위를 표시하고, 가려진 위치의 softmax 가중치를 확인한다.
> </br>**Day 4 구현:** `src/attention_practice.py`의 `scaled_dot_product_attention` TODO를 확인한다.
- **핵심** : 가리는 방법은 softmax 전에 **상삼각 칸의 점수를 −∞(음의 무한대)로 바꾸는 것**
  ``` mermaid
  flowchart LR
    S[("② 점수 ÷√D<br/>(T, T)")]
    MK["③-0 가리기<br/>상삼각 칸을 −∞로"]
    M[("마스크<br/>(T, T) True = 가림")]
    SM["③ softmax<br/>행마다"]
    A[("가중치 A (T, T)<br/>상삼각 = 0")]
    SUM["④ 가중합<br/>A × V"]
    Z([" 문맥 벡터 (T, d_out)"])
    S --> MK --> SM --> A --> SUM --> Z
    M --> MK
    classDef now fill:#f6d365,stroke:#b8860b,color:#000
    class MK,M now
  ```
  - 0이 아닌 −∞를 사용하는 이유 
    - 점수가 0 → 가린다는 뜻이 아님. 점수에서는 0 이하의 수도 의미가 있음.
    - softmax 이전에 적용하는 이유 : 분모 예산에 포함되어 행 합이 1보다 작아짐 & 정답 정보가 분모를 통해 새어 들어옴
- 단계 1 : 마스크 만들기
  - 마스크 : 가릴 칸을 표시한 (T, T)표 → 가릴 칸이 True임!
  - 코드 : `torch.triu(torch.,moes(T, T), diagonal=1)` → bool 표로 변환
    $$
    \underbrace{\begin{bmatrix} 0 & 1 & 1 \\ 0 & 0 & 1 \\ 0 & 0 & 0 \end{bmatrix}}_{\texttt{triu(ones, diagonal=1)}}
    \xrightarrow{\ \text{bool}\ }
    \underbrace{\begin{bmatrix} \text{F} & \text{T} & \text{T} \\ \text{F} & \text{F} & \text{T} \\ \text{F} & \text{F} & \text{F} \end{bmatrix}}_{\text{mask (T, T)},\ \text{True = 가림}}
    $$
- 단계 2 : 점수를 −∞로 채우기
  - 코드 : `masked_fill(mask, -inf)` → mask가 True인 칸만 주어진 값으로 바꾼 새 텐서 반환
  - 마스킹을 ÷√D 전에 해도 결과는 같음 (−∞를 √D로 나눠도 여전히 −∞이기 때문)
    $$
    \underbrace{\begin{bmatrix} 2.121 & -0.707 & 1.414 \\ -2.121 & 0.707 & -1.414 \\ 1.061 & -0.354 & 0.707 \end{bmatrix}}_{S \div \sqrt{2}}
    \xrightarrow{\ \text{True 칸} \to -\infty\ }
    \begin{bmatrix} 2.121 & -\infty & -\infty \\ -2.121 & 0.707 & -\infty \\ 1.061 & -0.354 & 0.707 \end{bmatrix}
    $$
- 단계 3 : softmax 다시 계산
  - softmax : 각 칸에 e를 거듭제곱한 뒤, 행의 합으로 나눔
  - $e^{−∞} = 0$이므로, 마스킹 된 칸은 **분자가 0이 되고, 분모의 합에서도 빠짐**
- 단계 4 : 가중합
  - V의 값은 그대로임. 하지만 A의 값에서 마스킹이 반영되어 가중치가 0임
  - 예시
    $$
    \underbrace{\begin{bmatrix} 1 & 0 & 0 \\ 0.056 & 0.944 & 0 \\ 0.514 & 0.125 & 0.361 \end{bmatrix}}_{A\ (3,\,3)}
    \times
    \underbrace{\begin{bmatrix} 2 & 1 \\ 0 & -1 \\ 1.5 & 0.5 \end{bmatrix}}_{V\ (3,\,2)}
    =
    \underbrace{\begin{bmatrix} 2 & 1 \\ 0.112 & -0.888 \\ 1.570 & 0.570 \end{bmatrix}}_{Z\ (3,\,2)}
    $$



### 3.5.2 드롭아웃으로 어텐션 가중치에 추가적으로 마스킹하기
- 학습 중의 dropout과 미래를 항상 가리는 코잘 마스크는 목적이 어떻게 다른가?

### 3.5.3 코잘 어텐션 클래스 구현하기
- 마스크와 dropout을 모듈 안에서 언제 적용하는지 흐름을 확인한다.

---

## 3.6 싱글 헤드 어텐션을 멀티 헤드 어텐션으로 확장하기
- 여러 head가 같은 입력에서 서로 다른 관계를 보는 구조를 설명한다.

### 3.6.1 여러 개의 싱글 헤드 어텐션 층 쌓기
- 독립적인 head들을 각각 만든 뒤 결과를 결합하는 방식의 구성 요소를 살핀다.

### 3.6.2 가중치 분할로 멀티 헤드 어텐션 구현하기
- 표현 차원을 나눠 병렬 계산하고 다시 결합할 때 토큰 축과 head 축이 섞이지 않는지 확인한다.
- **Day 5 구현:** `src/attention.py`의 `MultiHeadAttention.forward` TODO와 미래 토큰 변경 검증을 확인한다.

---

## 3.7 요약
- 어텐션의 점수·가중치·출력을 구분하고, 코잘 마스크와 멀티 헤드가 각각 해결하는 문제를 설명한다.

---

<p align="right">
  <a href="./02-text-data.md">⬅ 이전 페이지</a>
  &nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;
  <a href="./04-gpt-model.md">다음 페이지 ➡</a>
</p>
