#!/usr/bin/env python3
"""
08. SHAP 기반 LLM 2차 검증

- Stacking이 정탐으로 분류한 패킷 중 실제 정탐 50개 + 오탐 50개 추출
- 패킷별 SHAP 상위 10개 피처(공격 방향 5 + 정상 방향 5)를 구조화된 텍스트로 구성
- 3개 패킷씩 묶어 Gemini 2.0 Flash에 판별 요청 (정답 라벨은 전달하지 않음)
- 실행 시 .env의 GOOGLE_API_KEY 필요
- 출력: llm_verification/
"""

import os
import json
import pandas as pd
import numpy as np
from datetime import datetime
import google.generativeai as genai
from dotenv import load_dotenv
import logging
import random
import time

# 로깅 설정
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

class EnhancedSHAPLLMAnalyzer:
    """확장된 SHAP + LLM 배치 분석기"""

    def __init__(self):
        # API 키 설정
        load_dotenv()
        api_key = os.getenv('GOOGLE_API_KEY')
        if not api_key:
            raise ValueError("GOOGLE_API_KEY가 .env 파일에 설정되지 않았습니다.")

        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-2.0-flash-exp')

        # 출력 디렉토리
        self.output_dir = "llm_verification"
        os.makedirs(self.output_dir, exist_ok=True)

        # 상세 로깅용 (첫 2개 API 호출만)
        self.detailed_logs = []

        print("08단계: 확장된 SHAP + LLM 배치 분석기 초기화 완료")
        print("특징: 3개 패킷 배치처리, 100개 샘플, SHAP 10개 전달, 정답 숨김")

    def load_shap_insights(self):
        """07단계 SHAP 정보 로드"""
        try:
            import joblib
            shap_data = joblib.load('shap_ensemble/chronological_ensemble_shap_report.pkl')

            # 합의도 정보 추출
            consensus_score = shap_data.get('consensus_analysis', {}).get('avg_consensus', 0.9654)
            print(f"SHAP 정보 로드 완료: 합의도 {consensus_score:.4f}")
            return shap_data
        except Exception as e:
            print(f"SHAP 로드 실패: {e}")
            return {}

    def load_preprocessor(self):
        """전처리기 로드 (역변환용)"""
        try:
            import joblib
            transformer = joblib.load('preprocessed/column_transformer.pkl')

            # 숫자형 스케일러 추출
            for name, trans, cols in transformer.transformers_:
                if name == 'num':
                    print("숫자형 스케일러 로드 완료")
                    return trans  # StandardScaler
            return None
        except Exception as e:
            print(f"전처리기 로드 실패: {e}")
            return None

    def load_ensemble_models(self):
        """앙상블 모델들 로드"""
        try:
            import joblib
            models = {}
            model_names = ['CatBoost_GPU', 'LightGBM_GPU', 'XGBoost_GPU']

            for model_name in model_names:
                model_path = f"base_models/{model_name}_chronological.pkl"
                models[model_name] = joblib.load(model_path)
                print(f"{model_name} 모델 로드 완료")

            return models
        except Exception as e:
            print(f"모델 로드 실패: {e}")
            return {}

    def _extract_org_id(self, row):
        """one-hot 인코딩된 orgID 복원"""
        try:
            # cat__orgIDX_ 컬럼들을 순회하며 1인 값 찾기
            for col_name in row.index:
                if 'cat__orgIDX_' in col_name and row[col_name] == 1.0:
                    # 컬럼명에서 orgID 추출 (예: cat__orgIDX_42.0 -> 42)
                    org_id = col_name.split('orgIDX_')[1].replace('.0', '')
                    return int(float(org_id))
            return 0  # 기본값
        except:
            return 0

    def inverse_transform_numeric(self, row):
        """표준화된 숫자형 데이터를 원본으로 역변환"""
        try:
            # 전처리기 로드
            scaler = self.load_preprocessor()
            if scaler is None:
                print("스케일러 없음, 표준화 값 그대로 사용")
                return {
                    'source_port': round(row['num__sourcePort']),
                    'destination_port': round(row['num__destinationPort']),
                    'packet_size': round(row['num__packetSize']),
                    'month': round(row['num__month'])
                }

            # 숫자형 컬럼들만 추출
            numeric_cols = ['num__sourcePort', 'num__destinationPort', 'num__packetSize',
                          'num__eventCount', 'num__duration_seconds', 'num__hour',
                          'num__day_of_week', 'num__month']

            # 표준화된 값들을 배열로 변환
            standardized_values = np.array([row[col] for col in numeric_cols]).reshape(1, -1)

            # 역변환
            original_values = scaler.inverse_transform(standardized_values)[0]

            return {
                'source_port': int(round(original_values[0])),
                'destination_port': int(round(original_values[1])),
                'packet_size': int(round(original_values[2])),
                'month': int(round(original_values[7]))
            }

        except Exception as e:
            print(f"역변환 실패: {e}, 기본값 사용")
            return {
                'source_port': 0,
                'destination_port': 0,
                'packet_size': 0,
                'month': 2
            }

    def predict_ensemble(self, models, X):
        """앙상블 예측 수행"""
        try:
            # 성능 가중치 (04단계 결과 기반)
            weights = {'CatBoost_GPU': 0.364, 'LightGBM_GPU': 0.335, 'XGBoost_GPU': 0.300}

            ensemble_prob = np.zeros(len(X))

            for model_name, model in models.items():
                prob = model.predict_proba(X)[:, 1]  # 공격 확률
                ensemble_prob += weights[model_name] * prob

            ensemble_pred = (ensemble_prob > 0.5).astype(int)
            return ensemble_pred, ensemble_prob

        except Exception as e:
            print(f"앙상블 예측 실패: {e}")
            return np.zeros(len(X)), np.zeros(len(X))

    def get_100_samples_1to1_ratio(self):
        """100개 샘플 확보 (오탐 50개 + 정탐 50개) - 샘플 크기 증가"""
        try:
            print("100개 1:1 비율 샘플 확보 중...")

            # 테스트 데이터 로드
            test_data = pd.read_parquet("preprocessed/test_chronological_final.parquet")
            print(f"테스트 데이터: {len(test_data):,}행")

            # 앙상블 모델 로드
            models = self.load_ensemble_models()
            if not models:
                return []

            # 1단계: 오탐 50개 확보 (샘플 크기 대폭 증가)
            normal_data = test_data[test_data.iloc[:, -1] == 0]
            print(f"정상 데이터에서 오탐 찾는 중... ({len(normal_data):,}개)")

            # 큰 샘플로 시작 (10000개로 증가)
            large_normal_sample = normal_data.sample(min(10000, len(normal_data)), random_state=42)
            X_normal = large_normal_sample.iloc[:, :-1]

            # 앙상블 예측
            normal_pred, normal_prob = self.predict_ensemble(models, X_normal)

            # 오탐: 실제=정상(0), 예측=공격(1)
            false_positive_mask = (normal_pred == 1)
            false_positives_df = large_normal_sample[false_positive_mask]

            print(f"{len(false_positives_df)}개 오탐 발견")

            # 상위 50개 선택 (확률 높은 순)
            if len(false_positives_df) >= 50:
                fp_probs = normal_prob[false_positive_mask]
                top_50_indices = np.argsort(fp_probs)[-50:]  # 상위 50개
                selected_fp = false_positives_df.iloc[top_50_indices]
            else:
                selected_fp = false_positives_df
                print(f"오탐이 {len(selected_fp)}개만 확보됨 (목표: 50개)")

                # 부족하면 추가 시도 (확률 기준 완화)
                if len(selected_fp) < 25:
                    print("확률 기준 완화하여 추가 오탐 확보 시도...")
                    relaxed_mask = (normal_prob > 0.3)  # 기준 완화
                    additional_fp = large_normal_sample[relaxed_mask]
                    print(f"완화된 기준으로 {len(additional_fp)}개 추가 후보 확보")

                    if len(additional_fp) >= 50:
                        additional_probs = normal_prob[relaxed_mask]
                        top_indices = np.argsort(additional_probs)[-50:]
                        selected_fp = additional_fp.iloc[top_indices]
                        print("완화된 기준으로 50개 오탐 확보")

            # 2단계: 정탐 50개 확보
            attack_data = test_data[test_data.iloc[:, -1] == 1]
            attack_sample = attack_data.sample(min(1000, len(attack_data)), random_state=42)
            X_attack = attack_sample.iloc[:, :-1]

            # 앙상블 예측
            attack_pred, attack_prob = self.predict_ensemble(models, X_attack)

            # 정탐: 실제=공격(1), 예측=공격(1)
            true_positive_mask = (attack_pred == 1)
            true_positives_df = attack_sample[true_positive_mask]

            # 상위 50개 선택
            if len(true_positives_df) >= 50:
                tp_probs = attack_prob[true_positive_mask]
                top_50_indices = np.argsort(tp_probs)[-50:]
                selected_tp = true_positives_df.iloc[top_50_indices]
            else:
                selected_tp = true_positives_df

            print(f"{len(selected_tp)}개 정탐 확보")

            # 3단계: 샘플 정보 구성
            all_samples = []

            # 오탐 샘플들
            for _, row in selected_fp.iterrows():
                # orgID 복원 (one-hot 인코딩된 것 중 1인 것 찾기)
                org_id = self._extract_org_id(row)

                # 숫자형 데이터 역변환
                numeric_data = self.inverse_transform_numeric(row)

                sample = {
                    'source_port': numeric_data['source_port'],      # 역변환된 값
                    'destination_port': numeric_data['destination_port'], # 역변환된 값
                    'packet_size': numeric_data['packet_size'],      # 역변환된 값
                    'org_id': org_id,                                # cat__orgIDX_* (복원)
                    'month': numeric_data['month'],                  # 역변환된 값
                    'actual_label': 'Normal',  # 실제는 정상 (하지만 LLM에게 안 보냄)
                    'scenario': 'False_Positive_Test',
                    'is_attack': False,
                    'raw_features': row  # SHAP 계산용 원본 데이터
                }
                all_samples.append(sample)

            # 정탐 샘플들
            for _, row in selected_tp.iterrows():
                # orgID 복원 (one-hot 인코딩된 것 중 1인 것 찾기)
                org_id = self._extract_org_id(row)

                # 숫자형 데이터 역변환
                numeric_data = self.inverse_transform_numeric(row)

                sample = {
                    'source_port': numeric_data['source_port'],      # 역변환된 값
                    'destination_port': numeric_data['destination_port'], # 역변환된 값
                    'packet_size': numeric_data['packet_size'],      # 역변환된 값
                    'org_id': org_id,                                # cat__orgIDX_* (복원)
                    'month': numeric_data['month'],                  # 역변환된 값
                    'actual_label': 'Attack',  # 실제는 공격 (하지만 LLM에게 안 보냄)
                    'scenario': 'True_Positive_Test',
                    'is_attack': True,
                    'raw_features': row  # SHAP 계산용 원본 데이터
                }
                all_samples.append(sample)

            # 셔플
            random.shuffle(all_samples)

            print(f"최종 샘플 확보: 오탐 {len(selected_fp)}개 + 정탐 {len(selected_tp)}개 (총 {len(all_samples)}개)")
            return all_samples

        except Exception as e:
            print(f"샘플링 실패: {e}")
            return []

    def calculate_packet_shap_values(self, packet):
        """개별 패킷의 SHAP 값 계산 (레거시 호환)"""
        try:
            # 원본 피처 데이터 (SHAP 계산용)
            raw_features = packet['raw_features']
            X_single = raw_features.values.reshape(1, -1)

            # 앙상블 모델 로드
            models = self.load_ensemble_models()
            if not models:
                return None

            # CatBoost 모델로 SHAP 계산 (가장 성능이 좋은 모델)
            catboost_model = models.get('CatBoost_GPU')
            if not catboost_model:
                print("CatBoost 모델 없음")
                return None

            # SHAP TreeExplainer 생성
            import shap
            explainer = shap.TreeExplainer(catboost_model)

            # 새로운 방식으로 SHAP 계산
            shap_result = self.calculate_single_packet_shap(packet, explainer)

            if shap_result and shap_result.get('top_features'):
                # 레거시 형태로 변환 (하위 호환성)
                legacy_format = {}
                for feature_info in shap_result['top_features']:
                    name = feature_info['name']
                    value = feature_info['shap_value']

                    # 한글명을 영문명으로 변환
                    if name == '목적포트':
                        legacy_format['destinationPort'] = value
                    elif name == '패킷크기':
                        legacy_format['packetSize'] = value
                    elif name == '출발포트':
                        legacy_format['sourcePort'] = value
                    elif name == '월':
                        legacy_format['month'] = value
                    else:
                        # 기타 피처들
                        clean_key = name.replace('조직', 'org').replace('프로토콜_', 'protocol_')
                        legacy_format[clean_key] = value

                return legacy_format

            return None

        except Exception as e:
            print(f"SHAP 값 계산 실패: {e}")
            return None

    def precompute_all_shap_values(self, all_samples):
        """모든 패킷의 SHAP 값을 미리 계산 (성능 최적화)"""
        print("모든 패킷의 SHAP 값 미리 계산 중...")
        start_time = time.time()

        # 앙상블 모델 로드 (한 번만)
        models = self.load_ensemble_models()
        if not models:
            return None

        catboost_model = models.get('CatBoost_GPU')
        if not catboost_model:
            print("CatBoost 모델 없음")
            return None

        # SHAP TreeExplainer 생성 (한 번만)
        import shap
        explainer = shap.TreeExplainer(catboost_model)
        print("SHAP TreeExplainer 생성 완료")

        shap_cache = {}

        for i, packet in enumerate(all_samples):
            try:
                # 개별 패킷 SHAP 계산
                packet_shap = self.calculate_single_packet_shap(packet, explainer)
                shap_cache[i] = packet_shap

                if (i + 1) % 20 == 0:
                    print(f"   진행률: {i+1}/{len(all_samples)} ({(i+1)/len(all_samples)*100:.1f}%)")

            except Exception as e:
                print(f"패킷 {i} SHAP 계산 실패: {e}")
                shap_cache[i] = None

        elapsed = time.time() - start_time
        print(f"SHAP 값 미리 계산 완료: {elapsed:.1f}초")
        print(f"   성공: {sum(1 for v in shap_cache.values() if v is not None)}/{len(all_samples)}개")

        return shap_cache


    def calculate_single_packet_shap(self, packet, explainer):
        """개별 패킷의 SHAP 값 계산 (확장된 피처 선별: 10개)"""
        try:
            # 원본 피처 데이터 (75개 전체)
            raw_features = packet['raw_features']
            X_single = raw_features.values.reshape(1, -1)

            # SHAP 값 계산 (75개 전체)
            shap_values = explainer.shap_values(X_single)
            if isinstance(shap_values, list):
                shap_values = shap_values[1] if len(shap_values) == 2 else shap_values[0]

            # 피처명 확보
            feature_names = raw_features.index.tolist() if hasattr(raw_features, 'index') else list(range(len(raw_features)))

            # 확장된 피처 선별: 양수 상위 5개 + 음수 상위 5개
            shap_array = shap_values[0]

            # 양수(공격 방향) 상위 5개
            positive_indices = np.where(shap_array > 0)[0]
            if len(positive_indices) > 0:
                positive_values = shap_array[positive_indices]
                top_positive_5 = positive_indices[np.argsort(positive_values)[-5:][::-1]]
            else:
                top_positive_5 = []

            # 음수(정상 방향) 상위 5개 (절댓값 기준)
            negative_indices = np.where(shap_array < 0)[0]
            if len(negative_indices) > 0:
                negative_abs_values = np.abs(shap_array[negative_indices])
                top_negative_5 = negative_indices[np.argsort(negative_abs_values)[-5:][::-1]]
            else:
                top_negative_5 = []

            # 선별된 피처들 결합
            selected_indices = list(top_positive_5) + list(top_negative_5)

            # 만약 부족하면 전체 절댓값 상위로 보완
            if len(selected_indices) < 10:
                remaining_count = 10 - len(selected_indices)
                all_abs_values = np.abs(shap_array)
                # 이미 선택된 것 제외
                available_indices = [i for i in range(len(shap_array)) if i not in selected_indices]
                if available_indices:
                    available_abs = all_abs_values[available_indices]
                    additional_indices = np.array(available_indices)[np.argsort(available_abs)[-remaining_count:][::-1]]
                    selected_indices.extend(additional_indices)

            # 상위 10개 피처 정보 구성
            expanded_shap_info = []
            for rank, idx in enumerate(selected_indices[:10], 1):
                feature_name = str(feature_names[idx]) if idx < len(feature_names) else f"feature_{idx}"
                shap_value = shap_array[idx]
                abs_value = abs(shap_value)
                direction = "공격" if shap_value > 0 else "정상"

                # 피처명 정리
                clean_name = self._clean_feature_name(feature_name)

                expanded_shap_info.append({
                    'name': clean_name,
                    'original_name': feature_name,
                    'shap_value': shap_value,
                    'abs_value': abs_value,
                    'direction': direction,
                    'importance_rank': rank
                })

            # 양수/음수 개수 체크
            positive_count = sum(1 for info in expanded_shap_info if info['shap_value'] > 0)
            negative_count = sum(1 for info in expanded_shap_info if info['shap_value'] < 0)

            # 결과 구성
            result = {
                'top_features': expanded_shap_info,
                'total_shap_score': sum(info['shap_value'] for info in expanded_shap_info),
                'positive_features': positive_count,
                'negative_features': negative_count,
                'feature_count': len(expanded_shap_info),
                'balance_info': f"공격방향 {positive_count}개, 정상방향 {negative_count}개"
            }

            return result

        except Exception as e:
            print(f"확장된 SHAP 계산 실패: {e}")
            return None

    def _clean_feature_name(self, feature_name):
        """피처명 정리 (가독성 향상)"""
        name = str(feature_name)

        # One-Hot 인코딩된 피처명 정리
        if 'cat__orgIDX_' in name:
            org_id = name.replace('cat__orgIDX_', '')
            return f"조직{org_id}"
        elif 'cat__protocol_' in name:
            protocol = name.replace('cat__protocol_', '')
            return f"프로토콜_{protocol}"
        elif 'cat__directionType_' in name:
            direction = name.replace('cat__directionType_', '')
            return f"방향_{direction}"
        elif 'cat__jumboPayloadFlag_' in name:
            flag = name.replace('cat__jumboPayloadFlag_', '')
            return f"점보패킷_{flag}"
        elif 'num__' in name:
            # 수치형 피처 정리
            clean = name.replace('num__', '')
            if 'sourcePort' in clean:
                return "출발포트"
            elif 'destinationPort' in clean:
                return "목적포트"
            elif 'packetSize' in clean:
                return "패킷크기"
            elif 'eventCount' in clean:
                return "이벤트수"
            elif 'duration' in clean:
                return "지속시간"
            elif 'hour' in clean:
                return "시간대"
            elif 'day_of_week' in clean:
                return "요일"
            elif 'month' in clean:
                return "월"
            return clean

        # 기본적인 정리
        replacements = {
            'destinationPort': '목적포트',
            'sourcePort': '출발포트',
            'packetSize': '패킷크기',
            'eventCount': '이벤트수',
            'duration_seconds': '지속시간',
            'hour': '시간대',
            'day_of_week': '요일',
            'month': '월'
        }

        for orig, clean in replacements.items():
            if orig in name:
                return clean

        return name[:20]  # 길면 자르기

    def create_balanced_batch_prompt(self, packets_batch, shap_info, shap_cache, batch_start_idx):
        """확장된 SHAP 기반 배치 프롬프트 (10개 피처 전달)"""

        consensus_score = shap_info.get('consensus_analysis', {}).get('avg_consensus', 0.9654)

        prompt = f"""🔍 **네트워크 보안 분석가**

당신은 경험 많은 네트워크 보안 전문가입니다. 아래 {len(packets_batch)}개 패킷을 분석하여 **정탐(실제 공격)** 또는 **오탐(정상 트래픽)**을 판단해주세요.

🎯 **확장된 SHAP 분석 기준:**
• 각 패킷별로 **상위 10개 중요 피처** 제공 (공격방향 5개 + 정상방향 5개)
• 양수(+): 공격 가능성 증가, 음수(-): 정상 가능성 증가  
• **더 많은 피처로 정교한 판단** 가능!

📦 **분석 대상 패킷들:**"""

        for i, packet in enumerate(packets_batch, 1):
            # 캐시에서 SHAP 값 가져오기
            cache_idx = batch_start_idx + i - 1
            packet_shap = shap_cache.get(cache_idx)

            prompt += f"""

**패킷 #{i}:**
• **원시 데이터**: {packet['source_port']} → {packet['destination_port']} ({packet['packet_size']}B, {packet['month']}월, 조직{packet['org_id']})"""

            if packet_shap and packet_shap.get('top_features'):
                # 균형잡힌 피처들 표시
                top_features = packet_shap['top_features']
                positive_features = [f for f in top_features if f['shap_value'] > 0]
                negative_features = [f for f in top_features if f['shap_value'] < 0]

                # 공격 방향 피처들
                if positive_features:
                    pos_details = [f"{f['name']} {f['shap_value']:+.3f}" for f in positive_features]
                    prompt += f"\n• **공격 신호**: {', '.join(pos_details)}"

                # 정상 방향 피처들
                if negative_features:
                    neg_details = [f"{f['name']} {f['shap_value']:+.3f}" for f in negative_features]
                    prompt += f"\n• **정상 신호**: {', '.join(neg_details)}"

                total_score = packet_shap.get('total_shap_score', 0)
                balance_info = packet_shap.get('balance_info', '')
                prediction = 'AI 예측: 공격' if total_score > 0 else 'AI 예측: 정상'

                prompt += f"""
• **균형 분석**: {balance_info}
• **총 SHAP 점수**: {total_score:+.3f} ({prediction})"""
            else:
                prompt += "\n• **SHAP 분석**: 계산 실패"

        prompt += """

💡 **보수적 판단 전략 (10개 피처 기반):**
• **핵심**: 공격신호와 정상신호의 **신중한 분석** - **의심스러우면 정상 판단**
• **총 SHAP 점수 해석** (10개 피처 합계):
  - 총점 > +1.5: 공격신호가 명확함 → 정탐 가능성 높음  
  - 총점 +0.3 ~ +1.5: 약간 공격 성향 → **신중 판단, 정상 기울여**
  - 총점 -0.3 ~ +0.3: 균형/애매함 → **반드시 정상 판단** (오탐 방지)
  - 총점 < -0.3: 정상신호가 명확함 → 확실히 정상

• **보수적 패턴 해석** (10개 중):
  - 공격방향 8개 이상 → 강한 공격 신호  
  - 공격방향 5-7개 → **주의깊게 검토**, 정상 기울여 판단
  - 공격방향 4개 이하 → 확실히 정상

• **오탐 최소화 가이드**:
  - 웹포트(80,443) + 소용량 패킷 → **거의 확실히 정상**
  - **정상신호가 2개 이상**이면 → 정상 판단  
  - 강한 음수 값(절댓값 >0.5)이 있으면 → 정상 판단
  - **조금이라도 의심스러우면 정상 판단** (오탐 절대 방지!)

⚡ **보수적 분석법:**
• 10개 피처 중 **정상신호가 3개 이상**이면 → 무조건 정상 판단
• 공격신호가 많아도 **총점이 낮으면** → 정상 판단  
• **확실하지 않으면 모두 정상으로!** - 보수적 접근이 핵심!

📋 **출력 형식 (JSON 배열):**
```json
[
    {
        "packet_id": 1,
        "judgment": "정탐|오탐",
        "confidence": 8,
        "reasoning": "10개 SHAP 피처의 종합적 분석 결과",
        "key_factors": ["판단에 결정적 영향을 준 상위 피처들"],
        "analysis": "공격방향/정상방향 피처들의 종합 분석 내용"
    }
]
```

**핵심**: 이제 **10개의 풍부한 SHAP 피처**가 제공됩니다! 공격방향과 정상방향 신호를 모두 종합적으로 고려해서 **정교하고 신중한** 판단을 해주세요."""

        return prompt

    def run_enhanced_analysis(self):
        """개선된 분석 실행 (최적화 + 균형 개선)"""
        print("개선된 SHAP + LLM 배치 분석 시작")

        # 1. SHAP 정보 로드
        shap_info = self.load_shap_insights()
        if not shap_info:
            print("SHAP 정보 없이는 분석 불가")
            return

        # 2. 100개 1:1 비율 샘플 확보
        samples = self.get_100_samples_1to1_ratio()
        if len(samples) < 50:
            print(f"충분한 샘플 확보 실패: {len(samples)}개")
            return

        print(f"분석 대상: {len(samples)}개 샘플")

        # 3. 모든 SHAP 값 미리 계산 (최적화!)
        shap_cache = self.precompute_all_shap_values(samples)
        if not shap_cache:
            print("SHAP 값 미리 계산 실패")
            return

        # 4. 배치 처리 (3개씩) - SHAP 계산 없이 빠르게
        batch_size = 3
        total_batches = (len(samples) + batch_size - 1) // batch_size
        print(f"총 {total_batches}번 API 호출 예정 (3개씩 배치, 5초 간격)")

        all_results = []

        for i in range(0, len(samples), batch_size):
            batch = samples[i:i+batch_size]
            call_number = i // batch_size + 1

            print(f"배치 {call_number}/{total_batches}: {len(batch)}개 패킷 분석 중...")

            # 균형 잡힌 배치 분석 (SHAP 값은 캐시에서 사용)
            batch_results = self.analyze_balanced_batch(batch, shap_info, shap_cache, i, call_number)
            all_results.extend(batch_results)

            # API 간격 (마지막 호출 제외)
            if call_number < total_batches:
                print("5초 대기 중... (API rate limit 안전)")
                time.sleep(5)

        # 5. 성능 평가
        print("성능 평가 중...")
        evaluation = self.evaluate_results(all_results)

        # 6. 결과 저장
        print("결과 저장 중...")
        self.save_enhanced_results(all_results, evaluation, shap_info)

        print("개선된 SHAP + LLM 배치 분석 완료!")
        return all_results, evaluation

    def analyze_balanced_batch(self, batch, shap_info, shap_cache, batch_start_idx, call_number):
        """균형 잡힌 배치 분석 (캐시된 SHAP 사용)"""
        try:
            # 균형 잡힌 프롬프트 생성
            prompt = self.create_balanced_batch_prompt(batch, shap_info, shap_cache, batch_start_idx)

            # 첫 2개 호출은 상세 로깅
            if call_number <= 2:
                print(f"호출 {call_number}: 상세 로깅 중...")

                # 텍스트 파일로 상세 로깅
                log_file = os.path.join(self.output_dir, f'api_call_{call_number}_log.txt')
                with open(log_file, 'w', encoding='utf-8') as f:
                    f.write(f"=== API 호출 {call_number} 상세 로그 ===\n")
                    f.write(f"시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    f.write(f"배치 크기: {len(batch)}개 패킷\n")
                    f.write(f"예상 입력 토큰: {len(prompt.split()) * 1.3:.0f}\n")
                    f.write(f"\n{'='*80}\n")
                    f.write("LLM 입력 프롬프트:\n")
                    f.write(f"{'='*80}\n")
                    f.write(prompt)
                    f.write(f"\n{'='*80}\n")
                    f.write("실제 정답 (LLM은 모름):\n")
                    f.write(f"{'='*80}\n")
                    for i, packet in enumerate(batch, 1):
                        f.write(f"패킷 {i}: {packet['actual_label']} ({packet['scenario']})\n")

            # API 호출
            response = self.model.generate_content(prompt)
            response_text = response.text

            # 상세 로깅 완료
            if call_number <= 2:
                # 응답도 텍스트 파일에 추가
                with open(log_file, 'a', encoding='utf-8') as f:
                    f.write("LLM 응답:\n")
                    f.write(f"{'='*80}\n")
                    f.write(response_text)
                    f.write(f"\n{'='*80}\n")
                    f.write(f"예상 출력 토큰: {len(response_text.split()) * 1.3:.0f}\n")
                    f.write(f"총 예상 비용: ${(len(prompt.split()) * 1.3 * 0.00001875 + len(response_text.split()) * 1.3 * 0.000075):.6f}\n")

                print(f"호출 {call_number} 상세 로그 저장: {log_file}")

            # 응답 파싱
            parsed_results = self._parse_batch_response(response_text, batch)

            return parsed_results

        except Exception as e:
            print(f"배치 분석 실패: {e}")
            # 에러 시 기본 응답 생성
            error_results = []
            for i, packet in enumerate(batch):
                error_results.append({
                    'packet': packet,
                    'llm_response': {
                        'judgment': '오탐',
                        'confidence': 1,
                        'reasoning': f'API 호출 실패: {str(e)}',
                        'key_factors': [],
                        'shap_insight': '분석 실패'
                    },
                    'error': str(e),
                    'timestamp': datetime.now().isoformat()
                })
            return error_results

    def _parse_batch_response(self, response_text, packets_batch):
        """배치 응답 파싱"""
        try:
            # JSON 배열 추출
            if "```json" in response_text:
                start = response_text.find("```json") + 7
                end = response_text.find("```", start)
                json_str = response_text[start:end].strip()
            else:
                json_start = response_text.find("[")
                json_end = response_text.rfind("]") + 1
                json_str = response_text[json_start:json_end]

            parsed_array = json.loads(json_str)

            # 결과 구성
            results = []
            for i, packet in enumerate(packets_batch):
                if i < len(parsed_array):
                    llm_resp = parsed_array[i]

                    # 필수 필드 검증
                    if 'judgment' not in llm_resp:
                        llm_resp['judgment'] = '오탐'
                    if 'confidence' not in llm_resp:
                        llm_resp['confidence'] = 5
                    if 'reasoning' not in llm_resp:
                        llm_resp['reasoning'] = '분석 결과 누락'
                else:
                    # 파싱된 결과가 부족한 경우
                    llm_resp = {
                        'judgment': '오탐',
                        'confidence': 3,
                        'reasoning': '응답 파싱 불완전',
                        'key_factors': [],
                        'shap_insight': '파싱 실패'
                    }

                results.append({
                    'packet': packet,
                    'llm_response': llm_resp,
                    'raw_response': response_text,
                    'timestamp': datetime.now().isoformat()
                })

            return results

        except Exception as e:
            print(f"배치 응답 파싱 실패: {e}")

            # 간단 파싱 시도
            results = []
            for packet in packets_batch:
                judgment = "오탐"
                if "정탐" in response_text:
                    judgment = "정탐"

                results.append({
                    'packet': packet,
                    'llm_response': {
                        'judgment': judgment,
                        'confidence': 3,
                        'reasoning': response_text[:200],
                        'key_factors': [],
                        'shap_insight': '간단 파싱'
                    },
                    'raw_response': response_text,
                    'timestamp': datetime.now().isoformat()
                })

            return results

    def evaluate_results(self, results):
        """결과 평가 - 표준 머신러닝 지표 포함"""
        total = len(results)

        # 혼동 행렬 초기화
        TP = TN = FP = FN = 0  # True Positive, True Negative, False Positive, False Negative
        confidence_scores = []

        for result in results:
            if 'error' in result:
                continue

            packet = result['packet']
            llm_resp = result['llm_response']

            actual_is_attack = packet['is_attack']
            llm_says_attack = (llm_resp.get('judgment', '오탐') == '정탐')

            # 혼동 행렬 계산
            if actual_is_attack and llm_says_attack:
                TP += 1  # True Positive: 실제 공격, 예측 공격
            elif not actual_is_attack and not llm_says_attack:
                TN += 1  # True Negative: 실제 정상, 예측 정상
            elif not actual_is_attack and llm_says_attack:
                FP += 1  # False Positive: 실제 정상, 예측 공격 (오탐)
            elif actual_is_attack and not llm_says_attack:
                FN += 1  # False Negative: 실제 공격, 예측 정상 (미탐)

            # 확신도
            confidence = llm_resp.get('confidence', 5)
            confidence_scores.append(confidence)

        # 표준 평가 지표 계산
        accuracy = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) > 0 else 0
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        # 추가 지표
        specificity = TN / (TN + FP) if (TN + FP) > 0 else 0  # True Negative Rate
        false_positive_rate = FP / (FP + TN) if (FP + TN) > 0 else 0
        false_negative_rate = FN / (FN + TP) if (FN + TP) > 0 else 0

        avg_confidence = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0

        evaluation = {
            # 혼동 행렬
            'confusion_matrix': {
                'TP': TP, 'TN': TN, 'FP': FP, 'FN': FN
            },

            # 표준 지표
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'specificity': specificity,

            # 추가 지표
            'false_positive_rate': false_positive_rate,
            'false_negative_rate': false_negative_rate,
            'average_confidence': avg_confidence,

            # 기본 통계
            'total_samples': total,
            'correct_predictions': TP + TN,

            # 레거시 호환성 (기존 필드)
            'overall_accuracy': accuracy,
            'true_positive_accuracy': recall,  # 정탐률 = 재현율
            'false_positive_accuracy': specificity,  # 오탐 방지율 = 특이도
            'tp_stats': {'correct': TP, 'total': TP + FN},
            'fp_stats': {'correct': TN, 'total': TN + FP}
        }

        print("\n표준 평가 지표:")
        print(f"   정확도 (Accuracy): {accuracy:.4f} ({TP + TN}/{total})")
        print(f"   정밀도 (Precision): {precision:.4f} (TP/{TP + FP} = {TP}/{TP + FP})")
        print(f"   재현율 (Recall): {recall:.4f} (TP/{TP + FN} = {TP}/{TP + FN})")
        print(f"   F1 스코어: {f1_score:.4f}")
        print(f"   특이도 (Specificity): {specificity:.4f} (TN/{TN + FP} = {TN}/{TN + FP})")

        print("\n혼동 행렬:")
        print(f"   TP (정탐): {TP}개 | TN (정상): {TN}개")
        print(f"   FP (오탐): {FP}개 | FN (미탐): {FN}개")

        print("\n오류율:")
        print(f"   오탐률 (FPR): {false_positive_rate:.4f}")
        print(f"   미탐률 (FNR): {false_negative_rate:.4f}")
        print(f"   평균 확신도: {avg_confidence:.2f}/10")

        return evaluation

    def save_enhanced_results(self, results, evaluation, shap_info):
        """개선된 결과 저장 (텍스트 기반)"""
        try:
            # 상세 보고서 생성 (JSON 대신 텍스트만)
            self.generate_enhanced_report(results, evaluation, shap_info)

            # 간단한 요약 정보만 텍스트로 저장
            summary_file = os.path.join(self.output_dir, 'analysis_summary.txt')
            with open(summary_file, 'w', encoding='utf-8') as f:
                f.write("분석 요약\n")
                f.write("=" * 50 + "\n")
                f.write(f"분석 일시: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"총 샘플: {evaluation['total_samples']}개\n")

                # 표준 머신러닝 지표
                f.write("\n표준 평가 지표:\n")
                f.write(f"정확도 (Accuracy): {evaluation['accuracy']:.4f}\n")
                f.write(f"정밀도 (Precision): {evaluation['precision']:.4f}\n")
                f.write(f"재현율 (Recall): {evaluation['recall']:.4f}\n")
                f.write(f"F1 스코어: {evaluation['f1_score']:.4f}\n")
                f.write(f"특이도 (Specificity): {evaluation['specificity']:.4f}\n")

                # 혼동 행렬
                cm = evaluation['confusion_matrix']
                f.write("\n혼동 행렬:\n")
                f.write(f"TP (정탐): {cm['TP']}개 | TN (정상): {cm['TN']}개\n")
                f.write(f"FP (오탐): {cm['FP']}개 | FN (미탐): {cm['FN']}개\n")

                # 오류율
                f.write("\n오류율:\n")
                f.write(f"오탐률 (FPR): {evaluation['false_positive_rate']:.4f}\n")
                f.write(f"미탐률 (FNR): {evaluation['false_negative_rate']:.4f}\n")

                f.write("\n기타:\n")
                f.write(f"평균 확신도: {evaluation['average_confidence']:.2f}/10\n")
                f.write(f"SHAP 합의도: {shap_info.get('consensus_analysis', {}).get('avg_consensus', 0):.4f}\n")

            print(f"요약 저장: {summary_file}")

        except Exception as e:
            print(f"저장 실패: {e}")

    def generate_enhanced_report(self, results, evaluation, shap_info):
        """개선된 상세 보고서 생성"""
        report_file = os.path.join(self.output_dir, '08단계_SHAP_LLM_상세보고서.txt')

        with open(report_file, 'w', encoding='utf-8') as f:
            # 헤더
            f.write("=" * 90 + "\n")
            f.write("              08단계: 확장된 앙상블 SHAP + LLM 배치 패킷 분석 결과 보고서\n")
            f.write("=" * 90 + "\n")
            f.write(f"분석 일시: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("분석 모델: 제미나이 2.0 플래시 (Gemini-2.0-Flash-Exp)\n")
            f.write(f"SHAP 합의도: {shap_info.get('consensus_analysis', {}).get('avg_consensus', 0):.4f}\n\n")

            # 개선사항
            f.write("08단계 주요 확장사항\n")
            f.write("-" * 50 + "\n")
            f.write("• 배치 처리: 3개 패킷씩 묶어서 효율성 향상 (34번 API 호출)\n")
            f.write("• 정답 숨김: LLM에게 실제 정답 미제공으로 올바른 평가\n")
            f.write("• 1:1 비율: 오탐/정탐 50개씩 균형잡힌 테스트\n")
            f.write("• **SHAP 확장**: 4개 → 10개 피처 전달 (공격방향 5개 + 정상방향 5개)\n")
            f.write("• API 안전: 5초 간격으로 rate limit 준수\n")
            f.write("• 상세 로깅: 첫 2개 호출 전체 프롬프트/응답 기록\n\n")

            # 성능 요약
            f.write("표준 머신러닝 성능 지표\n")
            f.write("-" * 50 + "\n")
            f.write(f"전체 샘플 수: {evaluation['total_samples']}개\n\n")

            # 표준 지표
            f.write("주요 성능 지표:\n")
            f.write(f"• 정확도 (Accuracy): {evaluation['accuracy']:.4f} ({evaluation['correct_predictions']}/{evaluation['total_samples']})\n")
            f.write(f"• 정밀도 (Precision): {evaluation['precision']:.4f}\n")
            f.write(f"• 재현율 (Recall): {evaluation['recall']:.4f}\n")
            f.write(f"• F1 스코어: {evaluation['f1_score']:.4f}\n")
            f.write(f"• 특이도 (Specificity): {evaluation['specificity']:.4f}\n\n")

            # 혼동 행렬
            cm = evaluation['confusion_matrix']
            f.write("혼동 행렬 (Confusion Matrix):\n")
            f.write("                    예측\n")
            f.write("              공격    정상\n")
            f.write(f"실제 공격     {cm['TP']:3d}     {cm['FN']:3d}   (재현율: {evaluation['recall']:.3f})\n")
            f.write(f"    정상     {cm['FP']:3d}     {cm['TN']:3d}   (특이도: {evaluation['specificity']:.3f})\n")
            f.write(f"          (정밀도: {evaluation['precision']:.3f})  (정확도: {evaluation['accuracy']:.3f})\n\n")

            # 오류 분석
            f.write("오류 분석:\n")
            f.write(f"• 오탐률 (FPR): {evaluation['false_positive_rate']:.4f} (정상을 공격으로 잘못 판단)\n")
            f.write(f"• 미탐률 (FNR): {evaluation['false_negative_rate']:.4f} (공격을 정상으로 잘못 판단)\n")
            f.write(f"• 평균 확신도: {evaluation['average_confidence']:.2f}/10\n\n")

            # 지표 해석
            f.write("지표 해석:\n")
            f.write("• 정확도: 전체 예측 중 맞춘 비율\n")
            f.write("• 정밀도: 공격으로 예측한 것 중 실제 공격 비율\n")
            f.write("• 재현율: 실제 공격 중 제대로 탐지한 비율\n")
            f.write("• F1: 정밀도와 재현율의 조화평균\n")
            f.write("• 특이도: 실제 정상 중 제대로 판단한 비율\n\n")

            # 상세 로그 (첫 2개 API 호출)
            if self.detailed_logs:
                f.write("상세 API 호출 로그 (첫 2개 호출)\n")
                f.write("=" * 90 + "\n")

                for i, log in enumerate(self.detailed_logs):
                    f.write(f"\nAPI 호출 {log['call_number']}\n")
                    f.write("-" * 60 + "\n")
                    f.write(f"시간: {log['timestamp']}\n")
                    f.write(f"배치 크기: {log['batch_size']}개 패킷\n")
                    f.write(f"예상 입력 토큰: {log['estimated_input_tokens']:.0f}\n")
                    f.write(f"예상 출력 토큰: {log.get('estimated_output_tokens', 0):.0f}\n\n")

                    f.write("LLM 입력 프롬프트:\n")
                    f.write("```\n")
                    f.write(log['input_prompt'])
                    f.write("\n```\n\n")

                    f.write("LLM 응답:\n")
                    f.write("```\n")
                    f.write(log.get('llm_response', '응답 없음'))
                    f.write("\n```\n\n")

            # 개별 분석 결과 (처음 10개만 표시)
            f.write("개별 분석 결과 (처음 10개)\n")
            f.write("=" * 90 + "\n")

            for i, result in enumerate(results[:10]):
                if 'error' in result:
                    continue

                packet = result['packet']
                llm_resp = result['llm_response']

                f.write(f"\n패킷 {i+1}:\n")
                f.write(f"  포트: {packet['source_port']} → {packet['destination_port']}\n")
                f.write(f"  크기: {packet['packet_size']}B, 조직: {packet['org_id']}, 월: {packet['month']}\n")
                f.write(f"  실제: {packet['actual_label']}\n")
                f.write(f"  LLM 판단: {llm_resp.get('judgment', '알 수 없음')}\n")
                f.write(f"  확신도: {llm_resp.get('confidence', 0)}\n")
                f.write(f"  근거: {llm_resp.get('reasoning', '')[:100]}...\n")

                # 정답 여부
                actual_attack = packet['is_attack']
                llm_attack = (llm_resp.get('judgment') == '정탐')
                correct = "O" if actual_attack == llm_attack else "X"
                f.write(f"  결과: {correct}\n")

        print(f"상세 보고서 저장: {report_file}")

def main():
    """메인 실행"""
    try:
        analyzer = EnhancedSHAPLLMAnalyzer()
        results, evaluation = analyzer.run_enhanced_analysis()

        print("\n" + "="*60)
        print("08단계: 확장된 SHAP + LLM 분석 완료!")
        print("-" * 60)
        print("최종 성능 지표:")
        print(f"   정확도 (Accuracy): {evaluation['accuracy']:.4f}")
        print(f"   정밀도 (Precision): {evaluation['precision']:.4f}")
        print(f"   재현율 (Recall): {evaluation['recall']:.4f}")
        print(f"   F1 스코어: {evaluation['f1_score']:.4f}")
        print(f"   특이도 (Specificity): {evaluation['specificity']:.4f}")

        cm = evaluation['confusion_matrix']
        print("\n혼동 행렬:")
        print(f"   TP: {cm['TP']} | TN: {cm['TN']} | FP: {cm['FP']} | FN: {cm['FN']}")
        print("="*60)

    except Exception as e:
        print(f"분석 실패: {e}")
        raise

if __name__ == "__main__":
    main()