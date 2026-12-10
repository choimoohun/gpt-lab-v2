# 작은 GPT 구현 결과와 학습 보조 장치의 효과

> 4분 발표 자료 · [전체 실험과 분석](EXPERIMENT_ANALYSIS.md)

## 1. 프로젝트 진행 결과

### 1.1 구현과 학습 확인

**NSMC 영화 리뷰로 GPT를 구현하고, 사전 학습부터 감성 분류까지 실행**

- **사전 학습:** Smoke · Light · Basic 세 규모에서 다음 토큰 예측
- **감성 분류:** Smoke · Light에서 긍정·부정 분류
- **구현 점검:** 자가 점검 **84개 통과**
- **학습 경로 확인:** 무작위로 만든 작은 입력·정답 묶음을 반복 학습 → 해당 묶음의 손실 감소

*작은 묶음의 반복 학습은 역전파·가중치 갱신 점검용이며, 실제 데이터의 검증 성능과는 별개.*

---

### 1.2 프로젝트 결과와 한계

**사전 학습은 개선됐지만, 감성 분류 성능은 제한적**

- 세 규모 모두 추가 학습으로 **전체 검증 손실 개선**
- Light: **5에포크 5.41 → 16에포크 4.78**
- 학습을 더 이어가도 검증 손실이 계속 좋아지지는 않음

![Light 추가 사전 학습의 전체 검증 손실](assets/presentation/extended_loss_light.png)

*검증 손실은 낮을수록 좋음. 후반으로 갈수록 개선 폭이 줄어듦.*

| 감성 분류 | 검증 정확도 |
|---|---:|
| Smoke | 49.8% |
| Light | 58.75% |

**Light 분류 후반:** 학습 손실은 감소 · 검증 손실은 상승 → 과적합 징후

---

## 2. 학습을 돕는 장치는 언제나 결과도 좋게 만들까?

### 2.1 의문의 출발점

**GPT는 벡터를 계산한 뒤, 그 값을 다시 조절한다.**

**① 블록 안에서: 다음 연산에 들어갈 벡터를 정돈**

```mermaid
flowchart LR
    X["입력 벡터"] --> N1["LayerNorm"] --> A["Attention"] --> S1["더하기"]
    X --> S1
    S1 --> N2["LayerNorm"] --> F["Feed Forward"] --> S2["더하기"]
    S1 --> S2
    S2 --> Y["다음 블록"]
    classDef adjust fill:#fff0c2,stroke:#b7791f,stroke-width:2px,color:#222;
    class N1,N2 adjust;
```

*현재 구현은 연산 전에 정규화하는 Pre-LN 구조. 원래 벡터를 더하는 잔차 경로도 유지됨.*

**② Attention 안에서: 계산한 점수를 나눈 뒤 가중치로 변환**

```mermaid
flowchart LR
    Q["Q · K 벡터"] --> P["점수 계산 QKᵀ"] --> D["점수 ÷ √D"] --> S["softmax"] --> V["V 벡터의 가중합"]
    classDef adjust fill:#fff0c2,stroke:#b7791f,stroke-width:2px,color:#222;
    class D adjust;
```

*D는 헤드 차원. 마스킹·dropout·출력 투영은 생략. V 벡터 자체를 나누는 단계는 아님.*

**③ 역전파 뒤에: 가중치를 갱신하기 전 기울기 크기를 제한**

```mermaid
flowchart LR
    L["손실 계산"] --> B["역전파"] --> C["기울기 제한"] --> U["AdamW 가중치 갱신"]
    classDef adjust fill:#fff0c2,stroke:#b7791f,stroke-width:2px,color:#222;
    class C adjust;
```

*노란색이 비교한 조절 장치. 기울기 제한은 순전파의 벡터가 아닌 역전파로 구한 기울기에 적용.*

| 장치 | 조절하는 것 |
|---|---|
| Attention 점수 나누기 | 점수 차이와 특정 위치에 쏠리는 강조 |
| 블록 내부 LayerNorm | 벡터의 평균과 분산 |
| 기울기 제한 | 가중치 갱신에 쓰이는 기울기의 크기 |

계산된 값의 크기와 차이에도 예측에 필요한 정보가 있다면?

> **안정성을 얻으려다, 유용한 신호까지 약하게 만드는 것은 아닐까?**

*실험의 출발점인 가설이며, 신호 손실을 확인했다는 뜻은 아님.*

---

### 2.2 비교 방법

**같은 조건에서 장치 하나만 제거하고, 처음부터 다시 학습**

- **대상:** Light의 다음 토큰 예측 · 조건별 16에포크
- **공통 조건:** 나머지 가중치의 초기값 · 데이터 · 배치 순서 · 학습 설정
- **비교:** 장치 모두 유지 / 점수 나누기 제거 / 블록 LayerNorm 제거 / 기울기 제한 제거
- **판단 기준:** 학습 시점에 따른 전체 검증 손실

*값이 어떻게 바뀌는지는 기존 모델의 고정 순전파로 확인하고, 성능은 별도로 재학습한 모델끼리 비교.*

---

### 2.3 두 실험이 보여준 핵심

**Attention 점수 나누기 — 강조를 줄여도 예측에는 도움이 될 수 있음**

![Attention 점수 나누기의 집중도 변화와 재학습 검증 손실](assets/presentation/stability_light_scale_long.png)

- **왼쪽:** 같은 모델에서 점수 나누기를 빼면 특정 위치에 더 강하게 집중
- **오른쪽:** 별도로 재학습하면, 유지한 쪽이 후반에 더 좋은 검증 결과

> **더 강하게 강조하는 것이 더 좋은 예측을 뜻하지는 않았다.**

**블록 내부 LayerNorm — 이점은 학습 시점에 따라 달라짐**

![블록 내부 LayerNorm의 벡터 분포 변화와 재학습 검증 손실](assets/presentation/stability_light_layernorm.png)

- **왼쪽:** 정규화로 토큰별 벡터의 값 분포가 정돈됨
- **오른쪽:** 초반에는 제거한 쪽이 우세 → 후반에는 유지한 쪽이 조금 우세

> **정돈된 입력이 모든 시점의 성능 우위를 보장하지는 않았다.**

*두 그림 모두 왼쪽은 기존 모델의 고정 순전파, 오른쪽은 별도로 재학습한 모델의 전체 검증 손실. 검증 손실은 낮을수록 좋음.*

- 기울기 제한은 이번 조건에서 추가 이득이 뚜렷하지 않았음
- 비교 범위는 **Light 한 규모 · seed 하나**이며, 유용한 신호의 손실을 입증한 결과는 아님

> **장치의 이점은 학습 시점과 조건에 따라 달랐다.**

---

### 2.4 그럼에도 이런 장치를 쓰는 이유

**학습을 돕는 장치가 언제나 더 좋은 예측을 만들지는 않았다.**

그럼에도 큰 점수나 불안정한 기울기가 학습을 방해하는 상황을 줄이는 역할이 있다.

- **모델이 커지고 깊어지면:** 값과 기울기를 안정적으로 관리하기가 더 어려워질 수 있음
- **많은 데이터로 오래 학습하면:** 다양한 배치와 모델 상태를 거치며, 작은 실험에서 드러나지 않은 문제를 만날 기회가 늘어남

> **당장의 성능과 함께, 규모가 커져도 학습이 안정적으로 이어질 수 있는지를 봐야 한다.**

*규모와 안정성의 관계는 일반적인 설계 취지에 대한 설명이며, 이번 Light 실험으로 직접 검증한 결론은 아님.*

<details>
<summary>참고 자료 · 발표 본문 외</summary>

- [Attention Is All You Need, 3.2.1절](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf): 큰 점수와 softmax 기울기, 점수 나누기의 설계 취지.
- [On Layer Normalization in the Transformer Architecture](https://proceedings.mlr.press/v119/xiong20b.html): 정규화 위치와 초기 기울기·학습 안정성의 관계.
- [On the difficulty of training recurrent neural networks](https://proceedings.mlr.press/v28/pascanu13.html): 기울기 폭주와 기울기 크기 제한.
- [DeepNet: Scaling Transformers to 1,000 Layers](https://arxiv.org/abs/2203.00555): 깊은 Transformer의 학습 안정성을 위한 정규화·초기화 연구.
- [PaLM, 5.1 Training Instability](https://arxiv.org/html/2204.02311v5#S5.SS1): 가장 큰 모델의 손실 급등과 데이터 배치·모델 상태의 상호작용. 데이터량만으로 문제 발생률이 증가한다는 의미는 아님.

</details>
