# mini GPT — 구현과 학습 보조 장치 실험

PyTorch 기본 모듈로 작은 GPT 계열 언어 모델을 구현하고, NSMC 영화 리뷰를 이용해 다음 토큰 예측과 감성 분류를 실행한 프로젝트다. Byte-level BPE부터 causal attention, Transformer 블록, 손실 계산, 생성·분류까지 연결했다.

구현을 마친 뒤에는 **값을 안정시키는 장치가 언제나 더 좋은 예측을 만드는가?**를 살펴봤다. Attention 점수 나누기, 블록 내부 LayerNorm, 기울기 제한을 하나씩 제거해 계산의 변화와 검증 성능을 비교했다.

## 주요 결과

### 구현과 학습

- **자가 점검 84개 통과:** BPE, Dataset, attention, 모델·학습, 분류 동작 확인
- **학습 경로 점검:** 무작위로 만든 고정 입력·정답 묶음을 반복 학습했을 때 손실 감소 확인. 실제 데이터의 검증 성능과는 별개다.
- **사전 학습:** Smoke·Light·Basic 모두 기본 에포크 이후 추가 학습으로 전체 검증 손실 개선

| 모델 | 파라미터 수 | 사전 학습 에포크: 기본 → 선택 | 전체 검증 손실: 기본 → 선택 | 감성 분류 검증 정확도 |
|---|---:|---:|---:|---:|
| Smoke | 140,160 | 1 → 7 | 4.404 → 3.282 | 49.80% |
| Light | 660,224 | 5 → 16 | 5.410 → 4.784 | 58.75% |
| Basic | 2,954,112 | 2 → 13 | 6.375 → 5.452 | 미실행 |

사전 학습은 기존 체크포인트에서 연장했다. 분류는 연장 전 사전 학습 가중치에서 따로 재학습한 결과이며, 전체 검증 손실 기준으로 선택한 모델의 정확도다. Smoke·Light의 분류 검증 리뷰는 각각 500개·800개다.

감성 분류 성과는 제한적이었다. 모두 부정으로 예측한 기준선은 Smoke 52.20%, Light 51.75%였고, Light 분류 후반에는 학습 손실이 줄어도 검증 손실은 상승하는 과적합 징후가 나타났다. 모델마다 어휘·데이터·구성이 달라 사전 학습 손실의 절대값으로 규모 간 우열을 비교할 수 없다.

설정, 모델 선택·중단 기준과 그래프는 [REPORT.md](REPORT.md)에 정리했다.

### 학습 보조 장치 비교

Light의 다음 토큰 예측에서 공통 가중치의 초기값·데이터·배치 순서를 맞추고, 장치 하나만 제거해 각 조건을 처음부터 16에포크 학습했다.

| 장치 | 핵심 관찰 | 시사점 |
|---|---|---|
| Attention 점수 `√D`로 나누기 | 고정 모델에서는 강한 집중을 완화. 별도 재학습에서는 유지한 쪽이 후반 검증 결과 우세 | 강조를 줄이는 조절도 예측에 도움이 될 수 있음 |
| 블록 내부 LayerNorm | 초반에는 제거 조건이 우세했지만 후반에는 유지 조건이 조금 우세 | 이점은 학습 시점에 따라 달라짐 |
| 기울기 제한 | 후반에는 제한이 발동했으나 검증 손실 차이는 매우 작음 | 개입 여부와 성능 개선은 별개 |

**이번 조건에서는 학습을 돕는 장치가 모든 시점의 더 좋은 예측을 보장하지 않았다.** Light 한 규모·seed 하나의 관찰이며, 유용한 신호의 손실이나 큰 모델에서의 발산 방지 효과를 입증한 실험은 아니다. 세부 측정과 해석은 [EXPERIMENT_ANALYSIS.md](EXPERIMENT_ANALYSIS.md)에서 확인할 수 있다.

## 모델의 흐름

```text
영화 리뷰
→ Byte-level BPE 토큰
→ 다음 토큰 예측용 입력·정답
→ 토큰 임베딩 + 위치 임베딩
→ Transformer 블록 반복 (Pre-LN · causal multi-head attention · FeedForward · 잔차 연결)
→ 최종 LayerNorm → 어휘별 logits
→ 다음 토큰 손실 계산 / 자기회귀 생성

사전 학습 가중치
→ 출력층을 긍정·부정 분류층으로 교체
→ 출력층 · 마지막 블록 · 최종 LayerNorm 학습
→ 마지막 non-pad 토큰의 logits로 감성 분류
```

BPE 병합, Dataset 윈도 구성, attention 계산, 모델의 주요 순전파와 손실·분류 연결을 직접 구현했다. 학습 루프, 체크포인트·평가 도구, 규모별 설정 등은 제공된 코드를 사용했다. 구현 판단과 검증 근거는 리포트에 기록했다.

## 프로젝트 구성

| 경로 | 역할 |
|---|---|
| [`gpt-lab.ipynb`](gpt-lab.ipynb) | 구성 요소 점검, 사전 학습·생성·감성 분류의 기본 실행 |
| [`src/bpe.py`](src/bpe.py), [`src/dataset.py`](src/dataset.py) | 토큰화와 다음 토큰 예측 Dataset |
| [`src/attention_practice.py`](src/attention_practice.py), [`src/attention.py`](src/attention.py) | Scaled dot-product attention과 causal multi-head attention |
| [`src/model.py`](src/model.py) | LayerNorm, FeedForward, Transformer 블록, GPT, greedy 생성 |
| [`src/train.py`](src/train.py), [`src/finetune.py`](src/finetune.py) | 사전 학습·평가·체크포인트·샘플링, 감성 분류 |
| [`src/configs.py`](src/configs.py), [`src/utils.py`](src/utils.py) | 모델·학습 설정, seed·device·shape 점검 |
| [`tests/`](tests/), [`tools/selfcheck.py`](tools/selfcheck.py) | 구성 요소 테스트와 단계별 자가 점검 |
| [`download_data.py`](download_data.py) | NSMC 다운로드와 사전 학습·분류 데이터 구성 |
| [`data/extended_training/`](data/extended_training/) | 추가 학습 스크립트와 에포크별 전체 검증 기록 |
| [`data/stability_probe/`](data/stability_probe/) | 학습 보조 장치 비교 스크립트·측정 JSON·그래프 코드 |
| [`assets/presentation/`](assets/presentation/) | 문서와 발표에 사용하는 결과 그래프 |
| [`study/`](study/) | 개념 학습 노트와 참고 자료 |

### 문서 안내

| 문서 | 내용 |
|---|---|
| [REPORT.md](REPORT.md) | 구현 판단, 검증, 규모별 학습·분류 결과와 한계 |
| [EXPERIMENT_ANALYSIS.md](EXPERIMENT_ANALYSIS.md) | 학습 보조 장치의 통제 비교, 측정·그래프·원인 가설 |
| [PRESENTATION_NOTES.md](PRESENTATION_NOTES.md) | 프로젝트 결과와 실험 시사점을 담은 4분 발표 자료 |
| [PROGRESS.md](PROGRESS.md) | 진행 기록 |
| [DAY_CHECKS.md](DAY_CHECKS.md), [HINTS.md](HINTS.md) | 기존 학습 단계별 점검과 구현 힌트 |

## 실행 방법

모든 명령은 프로젝트 루트에서 실행한다. 기록된 학습 환경은 로컬 Mac, Python 3.13.1, PyTorch 2.15.0이다. 코드는 사용 가능한 CUDA → MPS → CPU 순서로 장치를 선택한다.

### 환경 설치와 구현 점검

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/selfcheck.py --all
```

Windows에서는 활성화 명령을 `.venv\Scripts\activate`로 바꾼다. 특정 단계나 텐서 흐름만 확인할 수도 있다.

```bash
python tools/selfcheck.py --day 5
python tools/selfcheck.py --day 7 --trace
```

### 데이터 준비와 기본 학습

```bash
python download_data.py
```

NSMC 원본으로 `data/nsmc_lm_{train,val}.txt`와 `data/nsmc_sentiment_{train,val,test}.jsonl`을 만든다. 감성 분류의 검증·테스트 리뷰가 사전 학습 텍스트에 섞이지 않도록, 분류 학습 리뷰에서 사전 학습 텍스트를 구성한다.

Jupyter 또는 VS Code에서 `gpt-lab.ipynb`를 열어 기본 실행 셀을 순서대로 실행한다. Jupyter가 없다면 가상환경에 설치해 실행할 수 있다.

```bash
python -m pip install jupyterlab
python -m jupyterlab gpt-lab.ipynb
```

Smoke → Light → Basic 순서로 실행 규모를 넓힌다. 각 설정은 `src/configs.py`에 있으며, tokenizer와 모델의 어휘 크기는 같아야 한다. Colab에서는 노트북 맨 위 환경설정 셀에서 저장소를 연결한다.

### 추가 실험

추가 사전 학습·분류 재학습 코드는 `data/extended_training/run.py`, 장치 비교 코드는 `data/stability_probe/run_light.py`와 `run_layernorm.py`에 있다. 고정 모델의 계산 관찰에는 기본 실행에서 생성한 Light 체크포인트가 필요하다.

```bash
# 기존 Light 체크포인트의 attention 관찰
python data/stability_probe/run_light.py forward

# 점수 나누기·기울기 제한의 16에포크 재학습 비교
python data/stability_probe/run_light.py long

# LayerNorm 고정 모델 관찰 및 16에포크 재학습 비교
python data/stability_probe/run_layernorm.py
```

각 스크립트는 해당 결과 JSON을 갱신한다. 추가 학습 스크립트 `data/extended_training/run.py`는 현재 로컬 절대 경로를 사용하므로 다른 위치에서 실행하려면 `ROOT`를 맞춰야 하며, 기본 사전 학습 체크포인트도 필요하다.

원본·가공 텍스트와 리뷰 JSONL, 모델 체크포인트(`*.pt`, `*.pth`)는 Git에 포함되지 않는다. 실험 결과 JSON과 문서용 그래프는 저장소에 포함되어 있어 학습을 다시 실행하지 않고도 결과를 살펴볼 수 있다.
