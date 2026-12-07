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
- "학습하는 것은 가중치 자체가 아니라, **가중치를 만들어내는 규칙**"이라는 말에서 규칙이 결국 $W_q$, $W_k$, $W_v$임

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
> 학습 중의 dropout과 미래를 항상 가리는 코잘 마스크는 목적이 어떻게 다른가?
- **dropout** : 학습 중에 값 일부를 확률 p로 0으로 만들고, 남은 값은 (1 − p)로 나눠 키우는 처리.
  - 매번 다른 칸을 무작위로 0으로 만듦 
  - 모델이 특정 연결 하나에 지나치게 기대지 않게 하려는 장치
  - 과적합을 방지할 수 있음
- 코잘 마스크와 비교
  - 코잘 마스트 : 항상 같은 칸, 학습 및 추론 전체에서 사용됨
  - 드롭 아웃 : 매번 다른 칸, 학습할 때만 사용됨
- 드롭 아웃 처리 위치 : softmax → 가중치 A → **드롭 아웃 처리** → V와 가중합 계산
  ``` mermaid
  flowchart LR
    S[("② 점수 ÷√D<br/>(T, T)")]
    MK["미래 가리기 (3.5.1)<br/>상삼각 칸 → −∞<br/>학습·생성 모두"]
    SM["③ softmax<br/>행마다"]
    A[("가중치 A (T, T)<br/>행 합 1")]
    Q{"학습 중인가?"}
    DR["dropout (3.5.2)<br/>칸마다 확률 p로 0<br/>남은 칸 ÷ (1 − p)"]
    A2[("A' (T, T)")]
    SUM["④ 가중합<br/>× V"]
    Z([" 문맥 벡터 (T, d_out)"])
    S --> MK --> SM --> A --> Q
    Q -->|"예 (학습)"| DR --> A2 --> SUM
    Q -->|"아니오 (생성·평가)"| SUM
    SUM --> Z
    classDef now fill:#f6d365,stroke:#b8860b,color:#000
    classDef done fill:#cfe8cf,stroke:#4a7c4a,color:#000
    class DR,Q now
    class MK,SM,SUM done
  ```
  - 한 행이 통째로 0이 되어도 괜찮음. softmax 이후 적용되기 때문에 코잘 마스크와 달리 0÷0 같은 계산이 생기지 않음 (NaN 발생 안 함)
- 계산
  $$
  a'_{ij} =
  \begin{cases}
  \dfrac{a_{ij}}{1-p} & \text{확률 } 1-p \ (\text{남김}) \\[4pt]
  0 & \text{확률 } p \ (\text{버림})
  \end{cases}
  \qquad
  \underbrace{A'}_{(T,\,T)} = \Big( \underbrace{A}_{(T,\,T)} \odot \underbrace{\begin{bmatrix} m_{11} & \cdots & m_{1T} \\ \vdots & \ddots & \vdots \\ m_{T1} & \cdots & m_{TT} \end{bmatrix}}_{M\ (T,\,T),\ m_{ij}\in\{0,1\}} \Big) \div (1-p)
  $$
  - ⊙는 행렬 곱이 아니라 같은 자리끼리 곱하기
  - M은 남김표 (1이면 남기고, 0이면 버림)
- **의문** : 버려지는 칸이 몇 개든 남는 칸은 모두 같은 값 (1−p)로 나눔 → 버려진 개수가 반영되지 않는데 괜찮은가?
  - **답** : 1회 결과는 원래 값과 다름(흔들림 있음). 하지만 기댓값은 원래 값과 정확히 같음(치우침 없음)
  - **용어 정리**
    - **드롭아웃 후 가중치 a′** : a′ = m × a ÷ (1−p) → 값은 0 또는 a/(1−p) 둘 중 하나
    - **산술평균** : 값들을 모두 더해 개수로 나눈 것
    - **기댓값 E[·]** : 나올 수 있는 모든 결과에 대해 (결과 값 × 그 결과가 나올 확률)을 모두 더한 것
      - 실제로 반복해 보지 않아도 확률만으로 계산되는 값
      - 같은 계산을 아주 많이 반복했을 때, 결과들의 산술평균이 가까워지는 값
    - **흔들림** : 1회 결과 a′가 원래 값 a와 다른 것
    - **치우침** : 기댓값과 원래 값의 차이, E[a′] − a. 0이면 "치우침 없음"
  - **설명**
    - **① 칸 하나 : 치우침 없음**
      - 같은 칸을 N번 계산한다고 하면 : 그중 약 N(1−p)번은 남고(값 a/(1−p)), 약 Np번은 버려짐(값 0)
        $$
        E[a'] = \frac{\overbrace{N(1-p)}^{\text{남는 횟수}} \times \dfrac{a}{1-p} \;+\; \overbrace{Np}^{\text{버려지는 횟수}} \times 0}{N} = \frac{N \cdot a}{N} = a
        $$
      - 남는 횟수는 전체의 (1−p)배뿐이지만, 남았을 때의 값은 1/(1−p)배 → 두 배가 서로 상쇄
      - (1−p)로 나누지 않으면 : E[a′] = (1−p) × a → 모든 칸이 원래 값보다 작은 쪽으로 치우침
      - 주의 : 0과 a/(1−p)를 하나씩 더해 2로 나눈 값은 기댓값이 아님. N번 반복하면 두 값이 나오는 횟수가 서로 다르기 때문
    - **② 행 합 : 1회 결과는 1이 아니지만, 기댓값은 1**
      - 합의 기댓값 = 각 칸 기댓값의 합
        $$
        E\Big[\sum_{j=1}^{T} a'_j\Big] = \sum_{j=1}^{T} E[a'_j] \overset{①}{=} \sum_{j=1}^{T} a_j = 1
        $$
      - 성립 이유 : 한 행을 N번 계산해 나온 행 합 N개를 모두 더하는 것 = 칸별로 N번치 값을 먼저 모아 더한 뒤 합치는 것. 덧셈 순서만 다름 → 칸끼리 독립인지와 상관없이 성립
    - **③ 가중합 결과 : 치우침 없음**
      - 한 번의 계산 안에서 V는 드롭아웃과 무관하게 고정 → ②와 같은 이유로 성립
        $$
        E\Big[\sum_{j=1}^{T} a'_j\, v_j\Big] = \sum_{j=1}^{T} E[a'_j]\, v_j = \sum_{j=1}^{T} a_j\, v_j
        \quad\Rightarrow\quad E[A' \times V] = A \times V
        $$
      - 의미 : 학습 시(드롭아웃 켬) 가중합 결과의 기댓값 = 생성 시(드롭아웃 끔) 가중합 결과
      - → 학습 때 다음 층이 받는 값은 매번 흔들리지만, 평균적으로 받는 값은 생성 때 받는 값과 같음
      - → 버려진 개수를 따로 세지 않고 (1−p)로 나누기만 해도 괜찮은 이유
    - **④ (1−p)로 나누는 것이 보장하지 않는 것**
      - 1회 결과가 원래 값과 같다는 것 : 칸 값, 행 합, 가중합 결과 모두 계산할 때마다 다름(흔들림은 남음)
      - 가중합 뒤의 결과 : 이후 비선형 처리(softmax, 활성화 함수 등)를 거치면 기댓값이 그대로 보존된다는 보장이 없음
        → 정확히 성립하는 범위는 ①~③(칸 값, 행 합, 가중합 결과)까지

### 3.5.3 코잘 어텐션 클래스 구현하기
> 마스크와 dropout을 모듈 안에서 언제 적용하는지 흐름을 확인한다.
``` mermaid
flowchart TB
    subgraph INIT["모듈 생성 때 한 번"]
        P[("① 학습 파라미터<br/>변환 3개 W_query · W_key · W_value")]
        D[("② 드롭아웃 부품<br/>비율 p만 저장")]
        M[("③ 마스크 버퍼<br/>(context_length, context_length)<br/>대각선 위 = 1")]
    end
    MODE[/"⑤ 학습 모드 / 평가 모드 전환<br/>모델 바깥에서"/]
    X[/"입력 (B, T, d_in)"/]
    subgraph FWD["입력이 들어올 때마다"]
        S1["변환 3개<br/>Q · K · V (B, T, d_out)"]
        S2["점수 Q × Kᵀ<br/>(B, T, T)"]
        S3["④ 마스크를 (T, T)로 잘라<br/>1인 칸 점수 → −∞"]
        S4["÷√d_out → softmax<br/>(B, T, T)"]
        Q{"학습 모드인가?"}
        S5["드롭아웃"]
        S6["가중합 × V"]
    end
    Z([" 문맥 벡터 (B, T, d_out)"])
    X --> S1 --> S2 --> S3 --> S4 --> Q
    Q -->|"예"| S5 --> S6
    Q -->|"아니오"| S6
    S6 --> Z
    P --> S1
    M --> S3
    D --> S5
    MODE --> Q
    classDef now fill:#f6d365,stroke:#b8860b,color:#000
    classDef done fill:#cfe8cf,stroke:#4a7c4a,color:#000
    class M,D,S3,Q,S5,MODE now
    class S1,S2,S4,S6 done
```
- 학습모드인지 아닌지는 모델 바깥에서 한 번 판단하고, 함수 호출 자체가 갈림 (`train()`, `eval()`)
- 마스크는 최대 크기로 만들어두지만, 실제로 들어오는 입력은 더 짧을 수 있음 (생성 등의 상황)

---

## 3.6 싱글 헤드 어텐션을 멀티 헤드 어텐션으로 확장하기
> 여러 head가 같은 입력에서 서로 다른 관계를 보는 구조를 설명한다.
- 문제 : **토큰마다 가중치 줄이 하나**
  - 한 줄 합은 1이라서, 두 상대에게서 정보를 동시에 온전히 가져올 수 없음
  - 입력 예시 : `철수가 책을 읽는다. 그는`
    - 토큰 `는`입장 → 바로 앞의 주어인 `그` & 실제 의미를 가진 `철수`에 대한 정보 모두 필요
    - 가중치가 한 줄 → `그`에 대한 정보만, `철수`에 대한 정보만, 혹은 둘이 섞인 평균을 얻게 됨
    - 한 쪽에 가중치를 더 주면, 다른 쪽은 그만큼 줄어듦 (합이 1)
    - 평균이기 때문에, 원래 **두 벡터가 각각 어떤 영향을 줬는지 구별할 수 없음.**
- 해결 : 줄을 여러 개로
  - **head** : 변환 → 점수 → 마스크 → softmax → dropout → xV를 한 벌 따로 계산하는 단위
  - 같은 계산을 여러 벌 따로 돌리고, 결과를 옆으로 이어붙임.
  - head가 H개면 토큰 하나에 가중치 줄이 H개 생김 → `attn_weights`의 모양 (B, H, T, T)
  - 첫 번째 head와 두 번째 head에 가중치 줄을 다르게 둠 → 가중치 계산 결과를 이어붙이면, **두 정보가 섞이지 않음**
  ![멀티헤드 스코어](./references/token1_multihead_score_row.svg)
  ![멀티헤드 문맥벡터](./references/token1_multihead_softmax_v_concat.svg)
- head 구분 위치 : "변환" 직후
  ``` mermaid
  flowchart LR
    IN[/"입력<br/>(B, T, 64)"/]
    T1["① 변환 3개<br/>query·key·value<br/>각각 (B, T, 64)"]
    SP["② head 나누기<br/>64개 → 16개씩 4묶음<br/>(B, 4, T, 16)"]
    AT["③ Day 4 함수<br/>점수·마스크·softmax·dropout·×V<br/>head 4개를 동시에"]
    W[("가중치<br/>(B, 4, T, T)")]
    CB["④ head 합치기<br/>16개×4 → 64개<br/>(B, T, 64)"]
    OP["⑤ out_proj<br/>64 → 64<br/>(B, T, 64)"]
    OUT(["어텐션 출력<br/>(B, T, 64)"])
    IN --> T1 --> SP --> AT --> CB --> OP --> OUT
    AT --> W
    classDef now fill:#f6d365,stroke:#b8860b,color:#000
    classDef done fill:#cfe8cf,stroke:#4a7c4a,color:#000
    class SP,CB,OP now
    class T1,AT done
  ```
- 두 가지 구현 방식 비교
  ``` mermaid
  flowchart TB
    subgraph A["3.6.1 작은 모듈 여러 개"]
        A0[/"입력 (B, T, 64)"/] --> A1["head 1 모듈<br/>변환 64→16 + 어텐션"]
        A0 --> A2["head 2 모듈"]
        A0 --> A3["head 3 모듈"]
        A0 --> A4["head 4 모듈"]
        A1 --> AC["이어 붙이기<br/>(B, T, 64)"]
        A2 --> AC
        A3 --> AC
        A4 --> AC
    end
    subgraph B["3.6.2 큰 가중치 하나"]
        B0[/"입력 (B, T, 64)"/] --> B1["변환 64→64<br/>한 번"]
        B1 --> B2["나누기<br/>(B, 4, T, 16)"]
        B2 --> B3["어텐션 한 번 호출<br/>head 4개 동시에"]
        B3 --> B4["합치기 (B, T, 64)"]
        B4 --> B5["out_proj"]
    end
  ```

### 3.6.1 여러 개의 싱글 헤드 어텐션 층 쌓기
> 독립적인 head들을 각각 만든 뒤 결과를 결합하는 방식의 구성 요소를 살핀다.
- 여러 개의 싱글헤드 : 같은 양의 가중치를 head별로 작은 모듈 H개에 나눠 담은 것
- D의 의미 변화 : 여기서 D는 d_out이 아닌, d_out ÷ H를 의미, sqrt(D)도 이 새로운 D를 사용
``` mermaid
flowchart LR
    X[/"입력 X<br/>'철수' '가' '그'<br/>(3, 2)"/]
    subgraph M1["① head 1 모듈"]
        W1[("자기 W 3개<br/>각각 2→2")]
        C1["변환 → 점수 → 마스크<br/>→ softmax → ×V"]
    end
    subgraph M2["② head 2 모듈"]
        W2[("자기 W 3개<br/>각각 2→2")]
        C2["변환 → 점수 → 마스크<br/>→ softmax → ×V"]
    end
    Z1(["head 1 출력 (3, 2)"])
    Z2(["head 2 출력 (3, 2)"])
    CAT["③ 마지막 축으로 이어 붙이기"]
    OUT(["결과 (3, 4)"])
    X --> C1 --> Z1 --> CAT
    X --> C2 --> Z2 --> CAT
    W1 --> C1
    W2 --> C2
    CAT --> OUT
    classDef now fill:#f6d365,stroke:#b8860b,color:#000
    class CAT now
```
- 표현식 : head의 번호를 위첨자 (h)로 적음
  $$
  Q^{(h)} = \underbrace{X}_{(T,\,d_{in})} \times \underbrace{W_q^{(h)}}_{(d_{in},\,D)},\qquad
  Z^{(h)} = \mathrm{softmax}\!\left(\frac{\mathrm{mask}\big(Q^{(h)} K^{(h)\top}\big)}{\sqrt{D}}\right) V^{(h)} \;:\; (T,\,D)
  $$

  $$
  \text{토큰 } i \text{의 출력 줄} =
  \Big[\; \underbrace{— z^{(1)}_i —}_{D\text{개}} \;\Big|\; \underbrace{— z^{(2)}_i —}_{D\text{개}} \;\Big|\; \cdots \;\Big|\; \underbrace{— z^{(H)}_i —}_{D\text{개}} \;\Big] \;:\; H \times D \text{개}
  $$

### 3.6.2 가중치 분할로 멀티 헤드 어텐션 구현하기
> 표현 차원을 나눠 병렬 계산하고 다시 결합할 때 토큰 축과 head 축이 섞이지 않는지 확인한다.
> <br/> **Day 5 구현:** `src/attention.py`의 `MultiHeadAttention.forward` TODO와 미래 토큰 변경 검증을 확인한다.
- 가중치 분할 : head마다 따로 갖고 있던 W들을 열 방향으로 붙여 큰 W 하나로 만들고, 변환을 한 번에 끝냄
  ``` mermaid
  flowchart LR
    X[/"입력 X<br/>(B, T, d_in)"/]
    T1["① 큰 변환 한 번<br/>W 3개, 각각 d_in → d_out<br/>(B, T, d_out)"]
    SP["② head 나누기<br/>(B, H, T, D)"]
    AT["③ Day 4 함수 한 번<br/>head H개 동시에<br/>(B, H, T, D)"]
    CB["④ head 합치기<br/>(B, T, d_out)"]
    OP["⑤ out_proj<br/>(B, T, d_out)"]
    OUT(["어텐션 출력<br/>(B, T, d_out)"])
    X --> T1 --> SP --> AT --> CB --> OP --> OUT
    classDef now fill:#f6d365,stroke:#b8860b,color:#000
    classDef later fill:#dde6f5,stroke:#5b7bb3,color:#000
    class T1,SP now
    class AT,CB,OP later
  ```
- **큰 변환** : 행렬 곱에서 출력의 j번째 열은 W의 j번째 열로만 계산됨 → concat로 이어붙여도 괜찮음
  $$
  \underbrace{X}_{(T,\,d_{in})} \times
  \Big[\underbrace{W_q^{(1)}}_{(d_{in},\,D)} \;\Big|\; \underbrace{W_q^{(2)}}_{(d_{in},\,D)} \;\Big|\; \cdots \Big]
  =
  \Big[\underbrace{X W_q^{(1)}}_{Q^{(1)}:\,(T,\,D)} \;\Big|\; \underbrace{X W_q^{(2)}}_{Q^{(2)}:\,(T,\,D)} \;\Big|\; \cdots \Big]
  \;:\; (T,\; H \times D = d_{out})
  $$
- **head 나누기** : head마다의 가중치 행렬을 다시 꺼내는 것 → Q, K, V를 각 head마다 계산하기 위해
  - 단계 1 자르기 : (B, T, d_out) → (B, T, H, D)
    - 행렬을 또 반으로 나누는 것은 성공
    - 하지만 T → H 순서로 묶여 있음. 우리가 사용하는 함수는 마지막 두 축이 (T, D)인 행렬로 점수를 계산하므로, (B, H, T, D) 순서가 되어야 함
  - 단계 2 축 바꾸기 : (B, T, H, D) → (B, H, T, D)
    - 코드 : `transpose(1, 2)`
  - 경계 : 단계를 거치지 않고 처음부터 (B, H, T, D)로 바로 자르면 안 됨. 서로 다른 토큰의 조각이 한 head에 섞이는 문제 발생
- **합치기** : 문맥 벡터를 다시 합쳐서 (B, H, T, D)→ (B, T, d_out)형태로
  - 축 되돌리기 : head 축과 토큰 축을 다시 바꿔 (B, T, H, D)로 만듦
  - 나눈 경계를 붙여 읽기 : `contiguous()` → `view()`
    - contiguous를 하면 실제로 연속된 메모리에 읽는 순서를 맞춰 작성해줌 (transpose는 읽는 규칙만 기록하는 것)
    - 나누기 때는 쓰지 않고 합치기에서 쓰는 이유 : 여기서 되돌리는 대상이 계산을 통해 만들어진 새로운 텐서임 → head 순서로 쓰여 있기 때문에 바로 view를 하면 오류 발생
- **out_proj** : head별로 나뉘어 있는 결과를 토큰마다 한 줄로 합친 뒤, 그 줄의 숫자들을 서로 섞어 최종 출력을 만듦
  - 출력 한 칸 = 입력 d_out개 각각에 가중치를 곱해 더한 값 + bias. 
  - 토큰마다 따로 계산하고 토큰끼리는 섞지 않음

---

## 3.7 요약
- 어텐션의 점수·가중치·출력을 구분하고, 코잘 마스크와 멀티 헤드가 각각 해결하는 문제를 설명한다.

---

<p align="right">
  <a href="./02-text-data.md">⬅ 이전 페이지</a>
  &nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;
  <a href="./04-gpt-model.md">다음 페이지 ➡</a>
</p>
