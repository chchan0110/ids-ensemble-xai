# 시계열 기반 앙상블 침입탐지 시스템

**IDS 연구 01**　|　[02 · ADWIN 기반 Concept Drift 대응 →](https://github.com/chchan0110/ids-adwin-retraining)

> 최형찬, 곽찬희. 「시계열 기반 앙상블 침입탐지 시스템」. *한국컴퓨터정보학회 하계학술대회 논문집* 제33권 제2호, pp. 775–777, 2025.
>
> 📄 [논문 원문 (PDF)](https://drive.google.com/file/d/1HkrBHudu_k8HK33Ir1hyD2jvG9OiT1pI/view?usp=sharing)

KISTI 보안관제센터의 실제 IDS 보안 이벤트 25,435,949건을 이용해 부스팅 기반 앙상블 침입탐지 모델을 구축하고, SHAP으로 탐지 근거를 정량화했다. 또한 SHAP 설명을 LLM에 입력해 오탐을 선별하는 2차 검증 가능성을 예비 실험으로 확인했다.

**주요 결과**

- Stacking 앙상블: Accuracy 98.1%, F1 96.1%, Recall 97.2%로 비교 모델 중 가장 높은 성능
- 최고 단일 모델(CatBoost) 대비 F1 2.6%p, Recall 6.2%p 향상
- CatBoost 단일 모델 추론 속도: 초당 약 427만 샘플 (RTX 3060 Ti)
- SHAP 상위 피처: destinationPort, packetSize, orgIDX, directionType, sourcePort
- LLM 2차 검증: 실제 위협 패킷에 대한 Recall 94%

**Stack** Python, XGBoost, LightGBM, CatBoost (GPU), scikit-learn, SHAP, Gemini 2.0 Flash API

---

## 1. 연구 배경

보안관제센터는 대용량 트래픽을 실시간으로 처리하면서 높은 탐지 정확도를 유지해야 한다. 기존 침입탐지 연구는 주로 소규모 벤치마크 데이터셋에서 과적합과 클래스 불균형 문제를 다뤄 왔으나, 실제 운영 환경에 적용하기에는 두 가지 한계가 있다.

1. 널리 쓰이는 벤치마크 데이터셋은 보안관제센터에서 발생하는 대용량 트래픽 환경을 충분히 반영하지 못한다.
2. 머신러닝 모델의 판단 근거를 설명할 수 없어, 보안 담당자가 탐지 결과를 신뢰하고 대응하기 어렵다.

본 연구는 실제 운영 데이터를 시간 순서대로 분할해 배포 환경과 유사한 조건에서 모델을 평가하고, SHAP을 이용해 앙상블 모델의 설명가능성을 확보하는 것을 목표로 한다.

## 2. 데이터

KISTI 보안관제센터 IDS가 공격으로 탐지한 2017년 1월부터 2018년 12월까지의 이벤트 25,435,949건을 사용했다. 오탐이 20,211,265건(79.5%), 정탐이 5,224,684건(20.5%)으로 클래스 불균형이 존재한다.

미래 데이터가 학습에 섞이지 않도록 탐지 시각 순으로 정렬한 뒤 6:2:2로 분할했다.

| 구간 | 기간 | 건수 | 정탐 비율 |
| --- | --- | ---: | ---: |
| Train | 2017.01 – 2018.09 | 15,261,569 | 14.60% |
| Validation | 2018.09 – 2018.10 | 5,087,189 | 34.47% |
| Test | 2018.10 – 2018.12 | 5,087,191 | 24.45% |

![연도-월별 정탐/오탐 분포와 Train/Validation/Test 구간](assets/data_split.png)

구간별 정탐 비율이 14.6%에서 34.5%까지 차이가 나며, 2018년 하반기에 이벤트 수와 정탐 비중이 크게 증가한다. 이러한 시간에 따른 분포 변화는 후속 연구([02](https://github.com/chchan0110/ids-adwin-retraining))에서 다룬다.

피처는 데이터 누설을 막기 위해 정답 정보가 포함된 `analyResult`(정·오탐 여부)와 `attackType`(공격 유형)을 제외하고 다음 12개를 선정했다. 수치형은 StandardScaler, 범주형은 One-Hot 인코딩을 적용해 75개 피처로 확장했다.

- 트래픽 기본 특성: sourcePort, destinationPort, packetSize, eventCount, duration_seconds, protocol, jumboPayloadFlag
- 시간 패턴: hour, day_of_week, month
- 운영 환경: directionType(전송 방향), orgIDX(기관 식별자)

## 3. 방법

```mermaid
flowchart LR
    A["KISTI IDS 이벤트<br/>25.4M건"] --> B["시계열 6:2:2 분할"]
    B --> C["전처리<br/>12 → 75 피처"]
    C --> M1["XGBoost"]
    C --> M2["LightGBM"]
    C --> M3["CatBoost"]
    M1 --> E["앙상블<br/>Soft · Weighted · Stacking"]
    M2 --> E
    M3 --> E
    E --> S["SHAP 분석"]
    S --> L["LLM 2차 검증"]
```

**베이스 모델.** XGBoost, LightGBM, CatBoost를 GPU 환경에서 독립적으로 학습했다. 검증 구간 기준으로 Early Stopping(50 rounds)을 적용했으며, LightGBM은 133라운드, XGBoost는 56라운드에서 최적 성능에 도달했다.

**앙상블.** 세 가지 결합 방식을 비교했다.

- Soft Voting: 베이스 모델의 확률 예측을 단순 평균
- Weighted Voting: F1-Score에 비례한 가중치 적용 (CatBoost 39.72%, LightGBM 33.86%, XGBoost 26.43%)
- Stacking: 베이스 모델의 예측을 입력으로 Logistic Regression 메타 러너를 학습

**SHAP.** 최고 성능 모델인 Stacking 앙상블에 대해 5,000개 샘플의 SHAP 값을 계산해 피처별 기여도를 정량화했다.

## 4. 결과

### 4.1 탐지 성능 (Test 구간)

| 모델 | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 0.859 | 0.903 | 0.475 | 0.622 |
| LightGBM | 0.916 | 0.970 | 0.677 | 0.797 |
| CatBoost | 0.969 | 0.962 | 0.910 | 0.935 |
| Soft Voting | 0.942 | 0.962 | 0.794 | 0.870 |
| Weighted Voting | 0.946 | 0.964 | 0.811 | 0.881 |
| **Stacking** | **0.981** | 0.950 | **0.972** | **0.961** |

![모델별 성능 비교](assets/ensemble_performance.png)

단일 모델 중에서는 CatBoost가 F1 0.935로 가장 높았고, LightGBM은 정밀도 0.970으로 오탐 억제 성능이 가장 좋았다. XGBoost는 재현율이 0.475에 그쳐 F1이 가장 낮았다.

Voting 계열 앙상블은 재현율이 낮은 XGBoost의 영향을 받아 CatBoost 단일 모델보다 성능이 낮았다. 반면 Stacking은 메타 러너가 CatBoost에 49.69%, LightGBM에 29.08%, XGBoost에 21.23%의 기여도를 할당하며 F1 0.961, 재현율 0.972를 기록했다. CatBoost 대비 정밀도는 1.2%p 낮지만 재현율이 6.2%p 높아, 실제 공격을 놓치는 경우를 줄였다.

### 4.2 SHAP 분석

![앙상블 SHAP 피처 중요도 Top 20과 모델별 가중치](assets/shap_importance.png)

<details>
<summary>피처별 SHAP 값 분포 (Top 15)</summary>

![앙상블 SHAP 값 분포](assets/shap_distribution.png)

</details>

주요 피처는 destinationPort(0.120), packetSize(0.086), orgIDX_11.0(0.018), directionType_0.0(0.011), sourcePort(0.011) 순으로 나타났다. 목적지 포트와 패킷 크기가 판단에 가장 큰 영향을 주었고, 기관 식별자와 전송 방향도 상위에 포함되어 기관별 트래픽 특성이 모델에 반영되었음을 확인했다.

### 4.3 LLM 기반 2차 검증 (예비 실험)

SHAP 분석 결과의 활용 가능성을 확인하기 위해, Stacking 앙상블이 정탐으로 분류한 패킷 중 실제로는 오탐인 경우를 식별하는 소규모 실험을 수행했다. 테스트 데이터에서 Stacking이 정탐으로 분류한 패킷 중 실제 정탐 50개와 실제 오탐 50개를 무작위로 추출했다.

각 패킷에 대해 75개 피처 중 SHAP 값 기준 공격 방향(양수) 5개와 정상 방향(음수) 5개를 선택하고, 이를 구조화된 텍스트로 변환해 Gemini 2.0 Flash API에 전달했다. LLM에는 정답 라벨을 제공하지 않았다.

| Accuracy | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: |
| 76% | 69.1% | 94% | 79.6% |

| 패킷 | SHAP | LLM 판단 근거 | 실제 |
| --- | --- | --- | --- |
| 포트 33811 → 443, 66B | 목적포트 +2.8, 패킷크기 +0.9 | 목적 포트가 443이고 패킷이 작아 TLS 핸드셰이크 등 정상 HTTPS 트래픽일 가능성이 높음 (정상 판단) | 정상 |
| 포트 58158 → 80, 1478B | 목적포트 +2.0, 패킷크기 +1.9 | 총 SHAP 점수 +3.904로 공격 신호가 강하고, 80 포트와 큰 패킷은 웹 공격에서 흔히 나타남 (공격 판단) | 공격 |

LLM은 실제 위험 패킷에 대해 94%의 재현율을 보였고, 패킷 데이터와 SHAP 값을 근거로 판단 이유를 함께 제시했다. 다만 정밀도와 정확도가 낮아 실제 관제 환경에 바로 적용하기에는 한계가 있다.

## 5. 한계 및 향후 연구

- KISTI 특정 환경의 데이터를 사용했으므로 공개 데이터셋을 통한 일반화 검증이 필요하다.
- 피처의 도메인 전문가 검증과 대규모 SHAP 분석이 추가로 필요하다.
- LLM 실험은 100개 샘플 규모의 예비 실험이며, 정밀도 개선이 필요하다.
- 시간에 따라 데이터 분포가 변하므로 정적 모델의 성능 유지에 한계가 있다. 이 문제는 후속 연구 [ids-adwin-retraining](https://github.com/chchan0110/ids-adwin-retraining)에서 드리프트 탐지 기반 재학습으로 다루었다.

## 코드 구성

| 스크립트 | 역할 | 출력 폴더 |
| --- | --- | --- |
| [`01_split_data.py`](01_split_data.py) | 시간 파생 피처 생성, 탐지 시각 기준 6:2:2 분할 | `data_split/` |
| [`02_visualize_split.py`](02_visualize_split.py) | 연도-월별 정탐/오탐 분포와 분할 구간 시각화 | `split_figures/` |
| [`03_preprocess.py`](03_preprocess.py) | Train 구간 기준 StandardScaler, One-Hot 인코딩 | `preprocessed/` |
| [`04_train_base_models.py`](04_train_base_models.py) | XGBoost, LightGBM, CatBoost GPU 학습 및 평가 | `base_models/` |
| [`05_train_ensembles.py`](05_train_ensembles.py) | Soft Voting, Weighted Voting, Stacking 비교 | `ensemble_models/` |
| [`06_explain_base_models.py`](06_explain_base_models.py) | 베이스 모델별 SHAP 분석 | `shap_base_models/` |
| [`07_explain_ensemble.py`](07_explain_ensemble.py) | 앙상블 SHAP 결합 및 피처 중요도 시각화 | `shap_ensemble/` |
| [`08_llm_verification.py`](08_llm_verification.py) | SHAP 기반 LLM 2차 검증 | `llm_verification/` |

## 실행

원본 데이터(`training_set.parquet`)는 KISTI 비공개 데이터이므로 저장소에 포함하지 않았다. 데이터를 저장소 루트에 두고 번호 순서대로 실행한다. 04단계 이후는 CUDA GPU 환경을 기준으로 작성되었으며, 08단계는 `.env`에 `GOOGLE_API_KEY`가 필요하다.

```bash
pip install -r requirements.txt

python 01_split_data.py
python 02_visualize_split.py
python 03_preprocess.py
python 04_train_base_models.py
python 05_train_ensembles.py
python 06_explain_base_models.py
python 07_explain_ensemble.py
python 08_llm_verification.py
```
