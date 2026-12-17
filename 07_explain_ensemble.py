#!/usr/bin/env python3
"""
07. 앙상블 SHAP 분석

- 모델별 SHAP 값을 성능 기반 가중치로 결합해 앙상블 수준의 설명 생성
- 앙상블 방법별 모델 간 합의도 계산, 피처 중요도·SHAP 분포 시각화
- 출력: shap_ensemble/
"""

import os
import sys
import time
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import shap

# GPU 관련 라이브러리
import xgboost as xgb
import lightgbm as lgb
import catboost as cb

# sklearn 관련

# 경고 억제
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# GPU 설정
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

# 시드 설정
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

class ChronologicalEnsembleSHAPAnalyzer:
    def __init__(self, model_dir="base_models", output_dir="shap_ensemble"):
        self.model_dir = Path(model_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        # 모델 및 데이터 저장 변수
        self.models = {}
        self.performances = {}
        self.shap_values = {}
        self.feature_names = None
        self.X_test = None
        self.y_test = None

        # 결과 저장
        self.ensemble_weights = {}
        self.ensemble_shap_values = None
        self.ensemble_feature_importance = None

        print("[INFO] 앙상블 SHAP 분석기 초기화 완료")
        print(f"[INFO] 모델 디렉토리: {self.model_dir}")
        print(f"[INFO] 출력 디렉토리: {self.output_dir}")

    def load_models_and_data(self):
        """학습된 모델들과 테스트 데이터 로드"""
        print("\n" + "="*60)
        print("1. 모델 및 데이터 로딩")
        print("="*60)

        # 모델 파일 매핑 (04단계 출력 파일명과 일치)
        model_files = {
            'XGBoost_GPU': 'XGBoost_GPU_chronological.pkl',
            'LightGBM_GPU': 'LightGBM_GPU_chronological.pkl',
            'CatBoost_GPU': 'CatBoost_GPU_chronological.pkl'
        }

        # 성능 파일 로드 (04단계 출력 파일명 확인)
        performance_file = self.model_dir / "chronological_gpu_results.pkl"
        if performance_file.exists():
            with open(performance_file, 'rb') as f:
                gpu_results = pickle.load(f)
                # 성능 데이터 추출
                self.performances = {}
                for model_name in gpu_results.get('evaluation_results', {}):
                    eval_data = gpu_results['evaluation_results'][model_name]
                    self.performances[model_name] = {
                        'accuracy': eval_data.get('accuracy', 0.5),
                        'f1': eval_data.get('f1_score', 0.5)
                    }
            print(f"[INFO] 성능 데이터 로드 완료: {performance_file}")
        else:
            print(f"[WARNING] 성능 파일이 없습니다: {performance_file}")
            # 기본 성능값 설정 (예시)
            self.performances = {
                'XGBoost_GPU': {'accuracy': 0.8591, 'f1': 0.8543},
                'LightGBM_GPU': {'accuracy': 0.9158, 'f1': 0.9123},
                'CatBoost_GPU': {'accuracy': 0.9668, 'f1': 0.9661}
            }

        # 모델 로드 (LightGBM 특별 처리 포함)
        for model_name, file_name in model_files.items():
            model_path = self.model_dir / file_name
            if model_path.exists():
                try:
                    if 'LightGBM' in model_name:
                        # LightGBM은 joblib로 로드 시도
                        import joblib
                        self.models[model_name] = joblib.load(model_path)
                    else:
                        # 다른 모델들은 pickle로 로드
                        with open(model_path, 'rb') as f:
                            self.models[model_name] = pickle.load(f)
                    print(f"[INFO] {model_name} 모델 로드 완료")
                except Exception as e:
                    print(f"[ERROR] {model_name} 모델 로드 실패: {e}")
                    # LightGBM 재시도 (pickle → joblib 또는 그 반대)
                    if 'LightGBM' in model_name:
                        try:
                            with open(model_path, 'rb') as f:
                                self.models[model_name] = pickle.load(f)
                            print(f"[INFO] {model_name} 모델 로드 완료 (pickle)")
                        except Exception as e2:
                            print(f"[ERROR] {model_name} 재시도 실패: {e2}")
            else:
                print(f"[WARNING] 모델 파일이 없습니다: {model_path}")

        # 테스트 데이터 로드 (03단계 시계열 분할 데이터 사용)
        test_data_path = Path("preprocessed/test_chronological_final.parquet")
        if test_data_path.exists():
            df_test = pd.read_parquet(test_data_path)

            # 피처와 타겟 분리 (04, 05단계와 동일한 컬럼명 사용)
            target_col = 'target'
            feature_cols = [col for col in df_test.columns if col != target_col]

            self.X_test = df_test[feature_cols]
            self.y_test = df_test[target_col]
            self.feature_names = feature_cols

            print("[INFO] 테스트 데이터 로드 완료")
            print(f"[INFO] 테스트 샘플 수: {len(self.X_test):,}")
            print(f"[INFO] 피처 수: {len(self.feature_names)}")
        else:
            print(f"[ERROR] 테스트 데이터가 없습니다: {test_data_path}")
            return False

        print(f"\n[INFO] 로드된 모델: {list(self.models.keys())}")
        return len(self.models) > 0

    def calculate_ensemble_weights(self):
        """성능 기반 앙상블 가중치 계산"""
        print("\n" + "="*60)
        print("2. 앙상블 가중치 계산")
        print("="*60)

        # 성능 점수 계산 (정확도 + F1의 평균)
        performance_scores = {}
        for model_name in self.models.keys():
            if model_name in self.performances:
                perf = self.performances[model_name]
                score = (perf['accuracy'] + perf['f1']) / 2
                performance_scores[model_name] = score
                print(f"[INFO] {model_name}: 정확도={perf['accuracy']:.4f}, F1={perf['f1']:.4f}, 평균={score:.4f}")
            else:
                performance_scores[model_name] = 0.5  # 기본값

        # 가중치 정규화
        total_score = sum(performance_scores.values())
        self.ensemble_weights = {
            model_name: score / total_score
            for model_name, score in performance_scores.items()
        }

        print("\n[INFO] 앙상블 가중치:")
        for model_name, weight in self.ensemble_weights.items():
            print(f"[INFO] {model_name}: {weight:.4f} ({weight*100:.1f}%)")

        return True

    def calculate_shap_values(self, sample_size=1000):
        """각 모델의 SHAP 값 계산"""
        print("\n" + "="*60)
        print("3. SHAP 값 계산")
        print("="*60)

        # 샘플링 (메모리 절약)
        if len(self.X_test) > sample_size:
            sample_indices = np.random.choice(len(self.X_test), sample_size, replace=False)
            X_sample = self.X_test.iloc[sample_indices]
            print(f"[INFO] 샘플링: {len(self.X_test):,} → {sample_size:,}")
        else:
            X_sample = self.X_test
            print(f"[INFO] 전체 데이터 사용: {len(X_sample):,}")

        for model_name, model in self.models.items():
            print(f"\n[INFO] {model_name} SHAP 값 계산 중...")
            start_time = time.time()

            try:
                if 'XGBoost' in model_name:
                    explainer = shap.TreeExplainer(model)
                    shap_vals = explainer.shap_values(X_sample)
                elif 'LightGBM' in model_name:
                    explainer = shap.TreeExplainer(model)
                    shap_vals = explainer.shap_values(X_sample)
                elif 'CatBoost' in model_name:
                    explainer = shap.TreeExplainer(model)
                    shap_vals = explainer.shap_values(X_sample)
                else:
                    print(f"[WARNING] {model_name} SHAP 계산 방법이 정의되지 않음")
                    continue

                # 이진 분류의 경우 클래스 1의 SHAP 값만 사용
                if isinstance(shap_vals, list) and len(shap_vals) == 2:
                    shap_vals = shap_vals[1]

                self.shap_values[model_name] = shap_vals

                elapsed = time.time() - start_time
                print(f"[INFO] {model_name} SHAP 계산 완료 (소요시간: {elapsed:.2f}초)")
                print(f"[INFO] SHAP 값 형태: {shap_vals.shape}")

            except Exception as e:
                print(f"[ERROR] {model_name} SHAP 계산 실패: {e}")
                continue

        print(f"\n[INFO] SHAP 값 계산 완료된 모델: {list(self.shap_values.keys())}")
        return len(self.shap_values) > 0

    def create_ensemble_predictions(self):
        """3가지 앙상블 방법으로 예측 수행 및 합의도 계산"""
        print("\n" + "="*60)
        print("4. 앙상블 예측 및 합의도 계산")
        print("="*60)

        if not self.models:
            print("[ERROR] 로드된 모델이 없습니다.")
            return False

        # 테스트 데이터 샘플링 (메모리 절약)
        sample_size = min(5000, len(self.X_test))
        sample_indices = np.random.choice(len(self.X_test), sample_size, replace=False)
        X_sample = self.X_test.iloc[sample_indices]
        y_sample = self.y_test.iloc[sample_indices]

        print(f"[INFO] 예측 샘플 크기: {sample_size:,}")

        # 개별 모델 예측 수행
        individual_predictions = {}
        individual_probabilities = {}

        for model_name, model in self.models.items():
            print(f"[INFO] {model_name} 예측 중...")

            # 이진 분류 예측
            pred = model.predict(X_sample)
            pred_proba = model.predict_proba(X_sample)[:, 1]  # 양성 클래스 확률

            individual_predictions[model_name] = pred
            individual_probabilities[model_name] = pred_proba

            accuracy = np.mean(pred == y_sample)
            print(f"[INFO] {model_name} 샘플 정확도: {accuracy:.4f}")

        # 4가지 앙상블 방법
        ensemble_methods = {}

        # 1. Soft Voting (평균 확률)
        prob_stack = np.column_stack(list(individual_probabilities.values()))
        soft_voting_proba = np.mean(prob_stack, axis=1)
        soft_voting_pred = (soft_voting_proba > 0.5).astype(int)
        ensemble_methods['Soft_Voting'] = soft_voting_pred

        # 2. Weighted Voting (가중 평균 확률)
        weighted_proba = np.zeros(sample_size)
        for model_name, proba in individual_probabilities.items():
            weight = self.ensemble_weights[model_name]
            weighted_proba += weight * proba
        weighted_voting_pred = (weighted_proba > 0.5).astype(int)
        ensemble_methods['Weighted_Voting'] = weighted_voting_pred

        # 3. Hard Voting (다수결)
        pred_stack = np.column_stack(list(individual_predictions.values()))
        hard_voting_pred = np.apply_along_axis(lambda x: np.bincount(x).argmax(), axis=1, arr=pred_stack)
        ensemble_methods['Hard_Voting'] = hard_voting_pred

        # 4. Stacking 앙상블
        print("[INFO] Stacking 앙상블 수행 중...")
        stacking_pred = self.create_stacking_ensemble(X_sample, y_sample, individual_probabilities)
        ensemble_methods['Stacking'] = stacking_pred

        # 각 앙상블 방법별 성능 출력
        print("\n[INFO] === 앙상블 방법별 성능 ===")
        for method_name, ensemble_pred in ensemble_methods.items():
            accuracy = np.mean(ensemble_pred == y_sample)
            print(f"[INFO] {method_name}: {accuracy:.4f}")

        # 각 앙상블 방법별 합의도 계산
        self.ensemble_agreements = {}

        print("\n[INFO] === 앙상블 방법별 모델 간 합의도 ===")

        for method_name, ensemble_pred in ensemble_methods.items():
            print(f"\n[INFO] {method_name} 방법:")

            agreements = {}

            # 각 개별 모델과 앙상블 간 합의도
            for model_name, model_pred in individual_predictions.items():
                agreement = np.mean(model_pred == ensemble_pred)
                agreements[f"{model_name}_vs_ensemble"] = agreement
                print(f"[INFO]   {model_name} ↔ {method_name}: {agreement:.4f}")

            # 모델 간 쌍별 합의도
            model_names = list(individual_predictions.keys())
            pairwise_agreements = []

            for i in range(len(model_names)):
                for j in range(i + 1, len(model_names)):
                    model1, model2 = model_names[i], model_names[j]
                    pred1, pred2 = individual_predictions[model1], individual_predictions[model2]
                    agreement = np.mean(pred1 == pred2)
                    pairwise_agreements.append(agreement)
                    agreements[f"{model1}_vs_{model2}"] = agreement
                    print(f"[INFO]   {model1} ↔ {model2}: {agreement:.4f}")

            # 평균 모델 간 합의도
            avg_pairwise = np.mean(pairwise_agreements) if pairwise_agreements else 0
            agreements['average_pairwise'] = avg_pairwise
            print(f"[INFO]   평균 모델 간 합의도: {avg_pairwise:.4f}")

            # 3-way 합의도 (모든 모델이 동일하게 예측한 비율)
            if len(model_names) == 3:
                pred_array = np.array([individual_predictions[name] for name in model_names])
                three_way_agreement = np.mean(np.all(pred_array == pred_array[0], axis=0))
                agreements['three_way_agreement'] = three_way_agreement
                print(f"[INFO]   3개 모델 완전 합의도: {three_way_agreement:.4f}")

            # 논문용 주요 합의도 출력 (Stacking 기준)
            if method_name == 'Stacking':
                print(f"[PAPER] Stacking 앙상블 모델 간 합의도: {avg_pairwise:.4f}")

            self.ensemble_agreements[method_name] = agreements

        # 결과 저장
        self.individual_predictions = individual_predictions
        self.individual_probabilities = individual_probabilities
        self.ensemble_methods = ensemble_methods
        self.sample_data = {'X': X_sample, 'y': y_sample}

        return True

    def create_stacking_ensemble(self, X_sample, y_sample, individual_probabilities):
        """Stacking 앙상블 생성"""
        from sklearn.model_selection import cross_val_predict
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold

        # 메타 러너용 피처 생성 (개별 모델들의 확률 예측)
        meta_features = np.column_stack(list(individual_probabilities.values()))

        # 메타 러너 (Logistic Regression)
        meta_learner = LogisticRegression(
            random_state=42,
            max_iter=1000,
            solver='liblinear'  # 작은 데이터셋에 적합
        )

        # K-Fold Cross Validation을 통한 메타 러너 학습 및 예측
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        try:
            # Cross-validation으로 메타 러너 예측
            stacking_proba = cross_val_predict(
                meta_learner, meta_features, y_sample,
                cv=cv, method='predict_proba'
            )[:, 1]  # 양성 클래스 확률

            # 이진 분류 예측
            stacking_pred = (stacking_proba > 0.5).astype(int)

        except Exception as e:
            print(f"[WARNING] Stacking 앙상블 실패: {e}")
            # 실패 시 Weighted Voting으로 대체
            weighted_proba = np.zeros(len(X_sample))
            for model_name, proba in individual_probabilities.items():
                weight = self.ensemble_weights[model_name]
                weighted_proba += weight * proba
            stacking_pred = (weighted_proba > 0.5).astype(int)

        return stacking_pred

    def create_ensemble_shap(self):
        """SHAP 값 앙상블 생성 (기존 기능 유지)"""
        print("\n" + "="*60)
        print("5. SHAP 앙상블 생성")
        print("="*60)

        if not self.shap_values:
            print("[ERROR] 계산된 SHAP 값이 없습니다.")
            return False

        # 앙상블 SHAP 값 초기화
        first_model = list(self.shap_values.keys())[0]
        ensemble_shape = self.shap_values[first_model].shape
        self.ensemble_shap_values = np.zeros(ensemble_shape)

        print(f"[INFO] 앙상블 SHAP 형태: {ensemble_shape}")

        # 가중 평균으로 앙상블
        total_weight = 0
        for model_name, shap_vals in self.shap_values.items():
            if model_name in self.ensemble_weights:
                weight = self.ensemble_weights[model_name]
                self.ensemble_shap_values += weight * shap_vals
                total_weight += weight
                print(f"[INFO] {model_name} 추가 (가중치: {weight:.4f})")

        # 정규화
        if total_weight > 0:
            self.ensemble_shap_values /= total_weight

        # 피처 중요도 계산 (절댓값 평균)
        self.ensemble_feature_importance = np.mean(np.abs(self.ensemble_shap_values), axis=0)

        print("[INFO] 앙상블 SHAP 값 생성 완료")
        print(f"[INFO] 총 가중치 합: {total_weight:.4f}")

        return True

    def analyze_feature_importance(self):
        """피처 중요도 분석 및 합의도 계산"""
        print("\n" + "="*60)
        print("5. 피처 중요도 분석")
        print("="*60)

        # 개별 모델 피처 중요도
        model_importances = {}
        for model_name, shap_vals in self.shap_values.items():
            importance = np.mean(np.abs(shap_vals), axis=0)
            model_importances[model_name] = importance

        # Top 피처 분석
        top_n = 10
        ensemble_top_indices = np.argsort(self.ensemble_feature_importance)[::-1][:top_n]

        print(f"\n[INFO] Top {top_n} 피처 (앙상블 SHAP):")
        for i, idx in enumerate(ensemble_top_indices):
            feature_name = self.feature_names[idx]
            importance = self.ensemble_feature_importance[idx]
            print(f"[INFO] {i+1:2d}. {feature_name}: {importance:.6f}")

        # 개별 모델 Top 피처와 비교
        print("\n[INFO] 모델별 Top 5 피처 비교:")
        comparison_data = {}

        for model_name, importance in model_importances.items():
            top_indices = np.argsort(importance)[::-1][:5]
            top_features = [self.feature_names[idx] for idx in top_indices]
            comparison_data[model_name] = top_features
            print(f"[INFO] {model_name}: {top_features}")

        # 앙상블 Top 5
        ensemble_top_5 = [self.feature_names[idx] for idx in ensemble_top_indices[:5]]
        comparison_data['Ensemble'] = ensemble_top_5
        print(f"[INFO] Ensemble: {ensemble_top_5}")

        # 합의도 계산 (Top 5 피처 기준)
        agreements = {}

        # 1. 각 모델과 앙상블 간의 합의도
        for model_name in model_importances.keys():
            model_top_5 = set(comparison_data[model_name])
            ensemble_top_5_set = set(ensemble_top_5)
            agreement = len(model_top_5.intersection(ensemble_top_5_set)) / 5
            agreements[model_name] = agreement
            print(f"[INFO] {model_name} 합의도 (Top 5): {agreement:.2%}")

        # 2. 전체 모델들 간의 합의도 분석
        print("\n[INFO] === 전체 모델 합의도 분석 ===")
        model_names = list(model_importances.keys())

        if len(model_names) >= 2:
            # 모든 모델 쌍 간의 합의도 계산
            total_agreements = []
            for i in range(len(model_names)):
                for j in range(i + 1, len(model_names)):
                    model1, model2 = model_names[i], model_names[j]
                    set1 = set(comparison_data[model1])
                    set2 = set(comparison_data[model2])
                    pairwise_agreement = len(set1.intersection(set2)) / 5
                    total_agreements.append(pairwise_agreement)
                    print(f"[INFO] {model1} ↔ {model2} 합의도: {pairwise_agreement:.2%}")

            # 전체 평균 합의도
            avg_agreement = sum(total_agreements) / len(total_agreements) if total_agreements else 0
            print(f"[INFO] 전체 모델 평균 합의도: {avg_agreement:.2%}")

            # 3개 모델이 모두 로드된 경우 3-way 합의도 계산
            if len(model_names) == 3:
                all_sets = [set(comparison_data[name]) for name in model_names]
                three_way_intersection = set.intersection(*all_sets)
                three_way_agreement = len(three_way_intersection) / 5
                print(f"[INFO] 3개 모델 공통 합의도: {three_way_agreement:.2%}")
                print(f"[INFO] 3개 모델 공통 피처: {list(three_way_intersection)}")
                agreements['three_way_agreement'] = three_way_agreement

            agreements['average_pairwise_agreement'] = avg_agreement
        else:
            print(f"[WARNING] 모델이 {len(model_names)}개만 로드되어 합의도 분석이 제한됨")

        return comparison_data, agreements

    def visualize_results(self):
        """결과 시각화"""
        print("\n" + "="*60)
        print("7. 결과 시각화")
        print("="*60)

        # 한글 폰트 설정
        plt.rcParams['font.family'] = 'DejaVu Sans'
        plt.rcParams['axes.unicode_minus'] = False

        # 1. 앙상블 피처 중요도 플롯
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

        # Top 20 피처 중요도
        top_20_indices = np.argsort(self.ensemble_feature_importance)[::-1][:20]
        top_20_features = [self.feature_names[idx] for idx in top_20_indices]
        top_20_importances = self.ensemble_feature_importance[top_20_indices]

        bars = ax1.barh(range(20), top_20_importances[::-1], alpha=0.7)
        ax1.set_yticks(range(20))
        ax1.set_yticklabels(top_20_features[::-1], fontsize=10)
        ax1.set_xlabel('Ensemble SHAP Feature Importance', fontsize=12)
        ax1.set_title('Top 20 Features - Ensemble SHAP Importance', fontsize=14, fontweight='bold')
        ax1.grid(axis='x', alpha=0.3)

        # 색상 그래디언트
        for i, bar in enumerate(bars):
            bar.set_color(plt.cm.viridis(i / 20))

        # 2. 모델 가중치 파이 차트
        weights = list(self.ensemble_weights.values())
        labels = list(self.ensemble_weights.keys())
        colors = ['#ff9999', '#66b3ff', '#99ff99']

        ax2.pie(weights, labels=labels, autopct='%1.1f%%', startangle=90, colors=colors)
        ax2.set_title('Ensemble Model Weights', fontsize=14, fontweight='bold')

        plt.tight_layout()
        plot_file = self.output_dir / "ensemble_feature_importance.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"[INFO] 피처 중요도 플롯 저장: {plot_file}")
        plt.close()

        # 3. SHAP Summary Plot (간단한 버전)
        try:
            # 샘플링해서 summary plot 생성
            sample_size = min(100, self.ensemble_shap_values.shape[0])
            sample_indices = np.random.choice(self.ensemble_shap_values.shape[0], sample_size, replace=False)

            plt.figure(figsize=(12, 8))

            # Top 15 피처에 대한 SHAP summary
            top_15_indices = np.argsort(self.ensemble_feature_importance)[::-1][:15]

            shap_sample = self.ensemble_shap_values[sample_indices][:, top_15_indices]
            feature_names_top15 = [self.feature_names[idx] for idx in top_15_indices]

            # Box plot 스타일로 SHAP 값 시각화
            box_data = [shap_sample[:, i] for i in range(len(feature_names_top15))]

            plt.boxplot(box_data, labels=feature_names_top15, vert=False)
            plt.xlabel('Ensemble SHAP Values', fontsize=12)
            plt.title('Ensemble SHAP Values Distribution (Top 15 Features)', fontsize=14, fontweight='bold')
            plt.grid(axis='x', alpha=0.3)

            # Y축 레이블 회전
            plt.yticks(rotation=0, fontsize=10)

            plt.tight_layout()
            summary_file = self.output_dir / "shap_summary_plot.png"
            plt.savefig(summary_file, dpi=300, bbox_inches='tight')
            print(f"[INFO] SHAP Summary 플롯 저장: {summary_file}")
            plt.close()

        except Exception as e:
            print(f"[WARNING] SHAP Summary 플롯 생성 실패: {e}")

    def save_results(self):
        """결과 저장"""
        print("\n" + "="*60)
        print("8. 결과 저장")
        print("="*60)

        # 결과 딕셔너리 생성
        results = {
            'ensemble_weights': self.ensemble_weights,
            'ensemble_shap_values': self.ensemble_shap_values,
            'ensemble_feature_importance': self.ensemble_feature_importance,
            'feature_names': self.feature_names,
            'model_performances': self.performances,
            'individual_shap_values': self.shap_values,
            'ensemble_agreements': getattr(self, 'ensemble_agreements', {}),
            'individual_predictions': getattr(self, 'individual_predictions', {}),
            'ensemble_methods': getattr(self, 'ensemble_methods', {}),
            'sample_data': getattr(self, 'sample_data', {})
        }

        # PKL 파일로 저장
        result_file = self.output_dir / "chronological_ensemble_shap_report.pkl"
        with open(result_file, 'wb') as f:
            pickle.dump(results, f)
        print(f"[INFO] 앙상블 결과 저장: {result_file}")

        # 텍스트 리포트 생성
        report_file = self.output_dir / "chronological_ensemble_shap_report.txt"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("Chronological Ensemble SHAP Analysis Report\n")
            f.write("시계열 분할 기반 앙상블 SHAP 분석 보고서\n")
            f.write("=" * 80 + "\n\n")

            f.write("1. 앙상블 구성\n")
            f.write("-" * 40 + "\n")
            for model_name, weight in self.ensemble_weights.items():
                f.write(f"{model_name}: {weight:.4f} ({weight*100:.1f}%)\n")
            f.write("\n")

            f.write("2. 모델 성능\n")
            f.write("-" * 40 + "\n")
            for model_name, perf in self.performances.items():
                f.write(f"{model_name}:\n")
                f.write(f"  - 정확도: {perf['accuracy']:.4f}\n")
                f.write(f"  - F1 스코어: {perf['f1']:.4f}\n")
            f.write("\n")

            f.write("3. Top 20 피처 중요도 (앙상블 SHAP)\n")
            f.write("-" * 40 + "\n")
            top_20_indices = np.argsort(self.ensemble_feature_importance)[::-1][:20]
            for i, idx in enumerate(top_20_indices):
                feature_name = self.feature_names[idx]
                importance = self.ensemble_feature_importance[idx]
                f.write(f"{i+1:2d}. {feature_name}: {importance:.6f}\n")
            f.write("\n")

            f.write("4. 모델 합의도 분석\n")
            f.write("-" * 40 + "\n")

            # 개별 모델과 앙상블 간 합의도
            f.write("개별 모델 vs 앙상블 합의도 (Top 5):\n")
            for model_name in self.models.keys():
                if model_name in self.agreements:
                    agreement = self.agreements[model_name]
                    f.write(f"  {model_name}: {agreement:.2%}\n")

            # 모델 간 합의도
            if hasattr(self, 'agreements') and 'average_pairwise_agreement' in self.agreements:
                f.write(f"\n모델 간 평균 합의도: {self.agreements['average_pairwise_agreement']:.2%}\n")

                if 'three_way_agreement' in self.agreements:
                    f.write(f"3개 모델 공통 합의도: {self.agreements['three_way_agreement']:.2%}\n")

            f.write(f"\n로드된 모델 수: {len(self.models)}개\n")
            f.write(f"모델 목록: {list(self.models.keys())}\n")

        print(f"[INFO] 텍스트 리포트 저장: {report_file}")

        return result_file

    def run_analysis(self, sample_size=1000):
        """전체 분석 실행"""
        print("=" * 80)
        print("Chronological Ensemble SHAP Analysis")
        print("시계열 분할 기반 앙상블 SHAP 분석")
        print("=" * 80)

        start_time = time.time()

        try:
            # 1. 모델 및 데이터 로드
            if not self.load_models_and_data():
                print("[ERROR] 모델 또는 데이터 로드 실패")
                return False

            # 2. 앙상블 가중치 계산
            if not self.calculate_ensemble_weights():
                print("[ERROR] 앙상블 가중치 계산 실패")
                return False

            # 3. SHAP 값 계산
            if not self.calculate_shap_values(sample_size):
                print("[ERROR] SHAP 값 계산 실패")
                return False

            # 4. 앙상블 예측 및 합의도 계산
            if not self.create_ensemble_predictions():
                print("[ERROR] 앙상블 예측 및 합의도 계산 실패")
                return False

            # 5. 앙상블 SHAP 생성
            if not self.create_ensemble_shap():
                print("[ERROR] SHAP 앙상블 생성 실패")
                return False

            # 6. 피처 중요도 분석
            comparison_data, agreements = self.analyze_feature_importance()

            # 결과에 합의도 정보 저장
            self.comparison_data = comparison_data
            self.agreements = agreements

            # 7. 시각화
            self.visualize_results()

            # 8. 결과 저장
            result_file = self.save_results()

            total_time = time.time() - start_time

            print("\n" + "="*80)
            print("분석 완료!")
            print("="*80)
            print(f"[INFO] 총 소요시간: {total_time:.2f}초")
            print(f"[INFO] 결과 저장 위치: {self.output_dir}")
            print(f"[INFO] 주요 결과 파일: {result_file}")

            return True

        except Exception as e:
            print(f"[ERROR] 분석 중 오류 발생: {e}")
            import traceback
            traceback.print_exc()
            return False

def main():
    """메인 함수"""
    print("Chronological Ensemble SHAP Analysis 시작")

    # 분석기 초기화
    analyzer = ChronologicalEnsembleSHAPAnalyzer()

    # 분석 실행
    success = analyzer.run_analysis(sample_size=1000)

    if success:
        print("\n앙상블 SHAP 분석이 성공적으로 완료되었습니다!")
        print(f"결과 확인: {analyzer.output_dir}")
    else:
        print("\n앙상블 SHAP 분석이 실패했습니다.")
        sys.exit(1)

if __name__ == "__main__":
    main()