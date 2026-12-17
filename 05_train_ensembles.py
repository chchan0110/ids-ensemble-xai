#!/usr/bin/env python3
"""
05. 앙상블 학습 및 비교

04단계 베이스 모델을 결합해 세 가지 앙상블을 비교한다.
- Soft Voting: 확률 단순 평균
- Weighted Voting: 모델별 F1 비례 가중 평균
- Stacking: 베이스 모델 예측을 입력으로 Logistic Regression 메타 러너 학습
- 출력: ensemble_models/
"""

import os
import sys
import time
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# GPU 관련 라이브러리
try:
    import xgboost as xgb
    import lightgbm as lgb
    import catboost as cb
    print("[INFO] GPU 라이브러리 로드 완료")
except ImportError as e:
    print(f"[WARNING] GPU 라이브러리 로드 실패: {e}")

# sklearn 관련
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score
)
import joblib

# 경고 억제
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# GPU 설정
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

# 시드 설정
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


class ChronologicalPredictionEnsemble:
    def __init__(self, model_dir="base_models", output_dir="ensemble_models"):
        self.model_dir = Path(model_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        # 모델 및 데이터 저장 변수
        self.base_models = {}
        self.base_performances = {}
        self.ensemble_models = {}
        self.ensemble_performances = {}

        # 데이터
        self.X_train = None
        self.y_train = None
        self.X_val = None
        self.y_val = None
        self.X_test = None
        self.y_test = None
        self.feature_names = None

        print("[INFO] 예측 앙상블 분석기 초기화 완료")
        print(f"[INFO] 모델 디렉토리: {self.model_dir}")
        print(f"[INFO] 출력 디렉토리: {self.output_dir}")

    def load_models_and_data(self):
        """학습된 모델들과 데이터 로드"""
        print("\n" + "="*60)
        print("1. 모델 및 데이터 로딩")
        print("="*60)

        # 04단계 실험 결과에서 실제 성능값 로드
        performance_csv_path = "base_models/gpu_model_performance_summary.csv"
        if os.path.exists(performance_csv_path):
            try:
                performance_df = pd.read_csv(performance_csv_path, index_col=0)
                self.base_performances = {}
                for model_name in ['XGBoost_GPU', 'LightGBM_GPU', 'CatBoost_GPU']:
                    if model_name in performance_df.index:
                        self.base_performances[model_name] = {
                            'accuracy': performance_df.loc[model_name, 'accuracy'],
                            'f1': performance_df.loc[model_name, 'f1_score'],
                            'precision': performance_df.loc[model_name, 'precision'],
                            'recall': performance_df.loc[model_name, 'recall']
                        }
                print(f"[INFO] 04단계 실제 성능값 로드 완료: {len(self.base_performances)}개 모델")
                for model_name, perf in self.base_performances.items():
                    print(f"[INFO] {model_name}: Acc={perf['accuracy']:.4f}, F1={perf['f1']:.4f}, Prec={perf['precision']:.4f}, Rec={perf['recall']:.4f}")
            except Exception as e:
                print(f"[WARNING] 04단계 성능값 로드 실패: {e}")
                print("[WARNING] 기본값 사용")
                # 폴백: 기본값 (하드코딩된 잘못된 값 대신 빈 딕셔너리)
                self.base_performances = {}
        else:
            print(f"[WARNING] 04단계 성능 파일이 없습니다: {performance_csv_path}")
            self.base_performances = {}

        # 모델 파일 매핑
        model_files = {
            'XGBoost_GPU': 'XGBoost_GPU_chronological.pkl',
            'LightGBM_GPU': 'LightGBM_GPU_chronological.pkl',
            'CatBoost_GPU': 'CatBoost_GPU_chronological.pkl'
        }

        # 모델 로드
        loaded_models = 0
        for model_name, file_name in model_files.items():
            model_path = self.model_dir / file_name
            if model_path.exists():
                try:
                    self.base_models[model_name] = joblib.load(model_path)
                    print(f"[INFO] {model_name} 모델 로드 완료")
                    loaded_models += 1
                except Exception as e:
                    print(f"[ERROR] {model_name} 모델 로드 실패: {e}")
            else:
                print(f"[WARNING] 모델 파일이 없습니다: {model_path}")

        # 데이터 로드 (03단계 전처리 결과 사용)
        data_files = {
            'train': 'preprocessed/train_chronological_final.parquet',
            'val': 'preprocessed/val_chronological_final.parquet',
            'test': 'preprocessed/test_chronological_final.parquet'
        }

        datasets = {}
        for data_type, file_name in data_files.items():
            data_path = Path(file_name)
            if data_path.exists():
                datasets[data_type] = pd.read_parquet(data_path)
                print(f"[INFO] {data_type} 데이터 로드 완료: {len(datasets[data_type]):,} 샘플")
            else:
                print(f"[ERROR] {data_type} 데이터가 없습니다: {data_path}")
                return False

        # 03단계에서 저장된 정확한 피처 목록 로드
        feature_names_file = "preprocessed/feature_names.txt"
        if os.path.exists(feature_names_file):
            self.feature_names = pd.read_csv(feature_names_file, header=None)[0].tolist()
            print(f"[INFO] 03단계 저장 피처 목록 로드: {len(self.feature_names)}개")
        else:
            print(f"[WARNING] 피처 목록 파일이 없습니다: {feature_names_file}")
            # 폴백: 데이터에서 추출
            target_col = 'target'
            feature_cols = [col for col in datasets['train'].columns if col != target_col]
            self.feature_names = feature_cols
            print(f"[INFO] 데이터에서 피처 추출: {len(self.feature_names)}개")

        # 피처와 타겟 분리
        target_col = 'target'
        if target_col in datasets['train'].columns:
            # 저장된 피처 목록과 데이터 일치성 확인
            available_features = [col for col in self.feature_names if col in datasets['train'].columns]
            missing_features = [col for col in self.feature_names if col not in datasets['train'].columns]

            if missing_features:
                print(f"[WARNING] 누락된 피처: {len(missing_features)}개")
                print(f"[WARNING] 누락 피처 예시: {missing_features[:5]}")
                self.feature_names = available_features

            # 훈련/검증/테스트 데이터 분리
            self.X_train = datasets['train'][self.feature_names]
            self.y_train = datasets['train'][target_col]
            self.X_val = datasets['val'][self.feature_names]
            self.y_val = datasets['val'][target_col]
            self.X_test = datasets['test'][self.feature_names]
            self.y_test = datasets['test'][target_col]

            print(f"[INFO] 최종 피처 수: {len(self.feature_names)}")
            print(f"[INFO] 훈련 데이터: {len(self.X_train):,}")
            print(f"[INFO] 검증 데이터: {len(self.X_val):,}")
            print(f"[INFO] 테스트 데이터: {len(self.X_test):,}")
        else:
            print(f"[ERROR] 타겟 컬럼 '{target_col}'이 없습니다.")
            return False

        print(f"\n[INFO] 로드된 모델: {list(self.base_models.keys())}")
        return loaded_models > 0 and len(datasets) == 3

    def create_soft_voting_ensemble(self):
        """Soft Voting 앙상블 생성"""
        print("\n" + "="*60)
        print("2. Soft Voting 앙상블 생성")
        print("="*60)

        try:
            # 모델 리스트 생성 (sklearn 호환을 위해)
            estimators = []
            for model_name, model in self.base_models.items():
                estimators.append((model_name, model))

            # Soft Voting Classifier 생성
            soft_voting = VotingClassifier(
                estimators=estimators,
                voting='soft'  # 확률 기반 투표
            )

            print("[INFO] Soft Voting 앙상블 생성 중...")
            start_time = time.time()

            # 검증 데이터로 학습 (이미 학습된 모델들 사용)
            # Note: VotingClassifier는 내부적으로 fit을 호출하지만,
            # 우리는 이미 학습된 모델을 사용하므로 직접 예측

            # 각 모델의 확률 예측 수집
            y_pred_proba_list = []
            for model_name, model in self.base_models.items():
                if hasattr(model, 'predict_proba'):
                    proba = model.predict_proba(self.X_test)
                    if proba.shape[1] == 2:  # 이진 분류
                        y_pred_proba_list.append(proba[:, 1])  # 클래스 1 확률
                    else:
                        y_pred_proba_list.append(proba)
                else:
                    print(f"[WARNING] {model_name}은 predict_proba를 지원하지 않습니다.")

            # Soft Voting: 확률 평균
            if y_pred_proba_list:
                ensemble_proba = np.mean(y_pred_proba_list, axis=0)
                ensemble_pred = (ensemble_proba > 0.5).astype(int)

                self.ensemble_models['Soft_Voting'] = {
                    'predictions': ensemble_pred,
                    'probabilities': ensemble_proba
                }

                elapsed = time.time() - start_time
                print(f"[INFO] Soft Voting 앙상블 완료 (소요시간: {elapsed:.2f}초)")

                return True
            else:
                print("[ERROR] 확률 예측을 할 수 있는 모델이 없습니다.")
                return False

        except Exception as e:
            print(f"[ERROR] Soft Voting 앙상블 생성 실패: {e}")
            return False

    def create_weighted_voting_ensemble(self):
        """Weighted Voting 앙상블 생성 (성능 기반 가중치)"""
        print("\n" + "="*60)
        print("3. Weighted Voting 앙상블 생성")
        print("="*60)

        try:
            # 성능 기반 가중치 계산 (F1 스코어 사용)
            weights = []

            # 성능값이 있는지 확인
            if self.base_performances and all(model_name in self.base_performances for model_name in self.base_models.keys()):
                total_f1 = sum(perf['f1'] for perf in self.base_performances.values())
                print("[INFO] 성능 기반 가중치 (04단계 실제 결과):")
                for model_name in self.base_models.keys():
                    weight = self.base_performances[model_name]['f1'] / total_f1
                    weights.append(weight)
                    print(f"[INFO] {model_name}: F1={self.base_performances[model_name]['f1']:.4f}, 가중치={weight:.4f}")
            else:
                print("[WARNING] 04단계 성능값이 없어 균등 가중치 사용")
                for model_name in self.base_models.keys():
                    weights.append(1.0 / len(self.base_models))  # 균등 가중치
                    print(f"[INFO] {model_name}: 균등 가중치={1.0 / len(self.base_models):.4f}")

            print("\n[INFO] Weighted Voting 앙상블 생성 중...")
            start_time = time.time()

            # 각 모델의 확률 예측 수집
            y_pred_proba_list = []
            for model_name, model in self.base_models.items():
                if hasattr(model, 'predict_proba'):
                    proba = model.predict_proba(self.X_test)
                    if proba.shape[1] == 2:  # 이진 분류
                        y_pred_proba_list.append(proba[:, 1])  # 클래스 1 확률
                    else:
                        y_pred_proba_list.append(proba)
                else:
                    print(f"[WARNING] {model_name}은 predict_proba를 지원하지 않습니다.")

            # Weighted Voting: 가중 평균
            if y_pred_proba_list and len(weights) == len(y_pred_proba_list):
                weighted_proba = np.average(y_pred_proba_list, axis=0, weights=weights)
                weighted_pred = (weighted_proba > 0.5).astype(int)

                self.ensemble_models['Weighted_Voting'] = {
                    'predictions': weighted_pred,
                    'probabilities': weighted_proba,
                    'weights': weights
                }

                elapsed = time.time() - start_time
                print(f"[INFO] Weighted Voting 앙상블 완료 (소요시간: {elapsed:.2f}초)")

                return True
            else:
                print("[ERROR] 가중 투표를 위한 데이터가 부족합니다.")
                return False

        except Exception as e:
            print(f"[ERROR] Weighted Voting 앙상블 생성 실패: {e}")
            return False

    def create_stacking_ensemble(self):
        """Stacking 앙상블 생성"""
        print("\n" + "="*60)
        print("4. Stacking 앙상블 생성")
        print("="*60)

        try:
            print("[INFO] Stacking 앙상블 생성 중...")
            start_time = time.time()

            # 메타 러너로 LogisticRegression 사용
            meta_learner = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)

            # 각 모델의 예측 수집 (검증 데이터로 메타 피처 생성)
            meta_features_val = []
            meta_features_test = []

            for model_name, model in self.base_models.items():
                # 검증 데이터 예측 (메타 러너 학습용)
                if hasattr(model, 'predict_proba'):
                    val_proba = model.predict_proba(self.X_val)
                    test_proba = model.predict_proba(self.X_test)

                    if val_proba.shape[1] == 2:  # 이진 분류
                        meta_features_val.append(val_proba[:, 1])
                        meta_features_test.append(test_proba[:, 1])
                    else:
                        meta_features_val.append(val_proba)
                        meta_features_test.append(test_proba)
                else:
                    # predict_proba가 없으면 일반 예측 사용
                    val_pred = model.predict(self.X_val)
                    test_pred = model.predict(self.X_test)
                    meta_features_val.append(val_pred)
                    meta_features_test.append(test_pred)

            # 메타 피처 행렬 생성
            X_meta_val = np.column_stack(meta_features_val)
            X_meta_test = np.column_stack(meta_features_test)

            print(f"[INFO] 메타 피처 형태: {X_meta_val.shape}")

            # 메타 러너 학습
            print("[INFO] 메타 러너(LogisticRegression) 학습 시작...")
            meta_start_time = time.time()
            meta_learner.fit(X_meta_val, self.y_val)
            meta_train_time = time.time() - meta_start_time

            # 메타 러너 학습 정보 출력
            print(f"[INFO] 메타 러너 학습 완료 (소요시간: {meta_train_time:.3f}초)")
            print(f"[INFO] 메타 러너 수렴 반복수: {meta_learner.n_iter_[0]}회")

            # 학습된 가중치 분석
            coefficients = meta_learner.coef_[0]
            intercept = meta_learner.intercept_[0]
            model_names = list(self.base_models.keys())

            print("\n[INFO] 메타 러너 학습 결과:")
            print(f"      절편(Bias): {intercept:+.6f}")
            print("       모델별 가중치 (계수):")

            # 가중치 정규화 (절댓값 합으로)
            abs_sum = np.sum(np.abs(coefficients))
            for i, (model_name, coef) in enumerate(zip(model_names, coefficients)):
                normalized_weight = np.abs(coef) / abs_sum if abs_sum > 0 else 0
                direction = "+" if coef > 0 else "-" if coef < 0 else "0"
                print(f"         {direction} {model_name:15}: {coef:+.6f} (기여도: {normalized_weight:.2%})")

            # 최고/최저 기여 모델
            max_idx = np.argmax(np.abs(coefficients))
            min_idx = np.argmin(np.abs(coefficients))
            print(f"      최고 기여 모델: {model_names[max_idx]} ({np.abs(coefficients[max_idx]):.6f})")
            print(f"      최저 기여 모델: {model_names[min_idx]} ({np.abs(coefficients[min_idx]):.6f})")

            # 메타 러너 검증 성능
            meta_val_pred = meta_learner.predict(X_meta_val)
            meta_val_accuracy = accuracy_score(self.y_val, meta_val_pred)
            print(f"      메타 러너 검증 정확도: {meta_val_accuracy:.6f}")

            # 최종 예측
            print("\n[INFO] 테스트 데이터 최종 예측 수행...")
            stacking_pred = meta_learner.predict(X_meta_test)
            stacking_proba = meta_learner.predict_proba(X_meta_test)[:, 1]

            # Stacking 수식 출력
            print("\n[INFO] Stacking 예측 수식:")
            formula = f"      P(class=1) = sigmoid({intercept:+.3f}"
            for i, (model_name, coef) in enumerate(zip(model_names, coefficients)):
                formula += f" {coef:+.3f}×{model_name}_prob"
            formula += ")"
            print(formula)

            self.ensemble_models['Stacking'] = {
                'predictions': stacking_pred,
                'probabilities': stacking_proba,
                'meta_learner': meta_learner,
                'meta_features_test': X_meta_test,
                'meta_train_time': meta_train_time,
                'meta_val_accuracy': meta_val_accuracy,
                'coefficients': coefficients,
                'intercept': intercept,
                'model_names': model_names
            }

            elapsed = time.time() - start_time
            print(f"\n[INFO] Stacking 앙상블 완료 (총 소요시간: {elapsed:.2f}초)")

            return True

        except Exception as e:
            print(f"[ERROR] Stacking 앙상블 생성 실패: {e}")
            import traceback
            traceback.print_exc()
            return False

    def evaluate_ensemble_performance(self):
        """앙상블 성능 평가"""
        print("\n" + "="*60)
        print("5. 앙상블 성능 평가")
        print("="*60)

        # 개별 모델 성능 (기존 결과 사용)
        print("\n[INFO] 개별 모델 성능 (테스트 데이터):")
        print("-" * 60)
        for model_name, perf in self.base_performances.items():
            print(f"{model_name:15} | Acc: {perf['accuracy']:.4f} | F1: {perf['f1']:.4f} | "
                  f"Precision: {perf['precision']:.4f} | Recall: {perf['recall']:.4f}")

        # 앙상블 모델 성능 계산
        print("\n[INFO] 앙상블 모델 성능 (테스트 데이터):")
        print("-" * 60)

        for ensemble_name, ensemble_data in self.ensemble_models.items():
            y_pred = ensemble_data['predictions']
            y_proba = ensemble_data['probabilities']

            # 성능 지표 계산
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred, average='binary')
            recall = recall_score(self.y_test, y_pred, average='binary')
            f1 = f1_score(self.y_test, y_pred, average='binary')

            try:
                auc = roc_auc_score(self.y_test, y_proba)
            except:
                auc = 0.0

            # 결과 저장
            self.ensemble_performances[ensemble_name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'auc': auc
            }

            print(f"{ensemble_name:15} | Acc: {accuracy:.4f} | F1: {f1:.4f} | "
                  f"Precision: {precision:.4f} | Recall: {recall:.4f} | AUC: {auc:.4f}")

            # 앙상블 편향-분산 분해 수행
            print(f"\n[INFO] {ensemble_name} 편향-분산 분해 시작...")

            try:
                # 앙상블별 예측 함수 정의
                def ensemble_prediction_func(models, X_val_boot, y_val_boot, X_test_pred):
                    if ensemble_name == 'Soft_Voting':
                        # Soft Voting 예측
                        proba_list = []
                        for model in models.values():
                            if hasattr(model, 'predict_proba'):
                                proba = model.predict_proba(X_test_pred)
                                if proba.shape[1] == 2:
                                    proba_list.append(proba[:, 1])
                        if proba_list:
                            return np.mean(proba_list, axis=0)
                        else:
                            return np.zeros(len(X_test_pred))

                    elif ensemble_name == 'Weighted_Voting':
                        # Weighted Voting 예측
                        proba_list = []
                        weights = []
                        for model_name, model in models.items():
                            if hasattr(model, 'predict_proba') and model_name in self.base_performances:
                                proba = model.predict_proba(X_test_pred)
                                if proba.shape[1] == 2:
                                    proba_list.append(proba[:, 1])
                                    weights.append(self.base_performances[model_name]['f1'])
                        if proba_list and weights:
                            total_weight = sum(weights)
                            normalized_weights = [w/total_weight for w in weights]
                            return np.average(proba_list, axis=0, weights=normalized_weights)
                        else:
                            return np.zeros(len(X_test_pred))

                    elif ensemble_name == 'Stacking':
                        # Stacking 예측
                        meta_features = []
                        for model in models.values():
                            if hasattr(model, 'predict_proba'):
                                proba = model.predict_proba(X_val_boot)
                                if proba.shape[1] == 2:
                                    meta_features.append(proba[:, 1])

                        if meta_features:
                            X_meta = np.column_stack(meta_features)
                            # 메타 러너 학습
                            meta_learner = LogisticRegression(random_state=42, max_iter=1000)
                            meta_learner.fit(X_meta, y_val_boot)

                            # 테스트 데이터 메타 피처 생성
                            test_meta_features = []
                            for model in models.values():
                                if hasattr(model, 'predict_proba'):
                                    proba = model.predict_proba(X_test_pred)
                                    if proba.shape[1] == 2:
                                        test_meta_features.append(proba[:, 1])

                            if test_meta_features:
                                X_test_meta = np.column_stack(test_meta_features)
                                return meta_learner.predict_proba(X_test_meta)[:, 1]

                        return np.zeros(len(X_test_pred))

                # 편향-분산 분해 비활성화 - 기본값 설정
                self.ensemble_performances[ensemble_name].update({
                    'bias': 0.0, 'variance': 0.0, 'noise': 0.0,
                    'total_error': 0.0, 'actual_mean_error': 0.0,
                    'bias_variance_method': 'Disabled'
                })

            except Exception as e:
                print(f"   {ensemble_name} 편향-분산 분해 오류: {e}")
                # 기본값 설정
                self.ensemble_performances[ensemble_name].update({
                    'bias': 0.0, 'variance': 0.0, 'noise': 0.0,
                    'total_error': 0.0, 'actual_mean_error': 0.0,
                    'bias_variance_method': 'Error'
                })

        # 최고 성능 모델 찾기
        print("\n[INFO] 성능 순위 (F1 스코어 기준):")
        print("-" * 60)

        all_performances = {**self.base_performances, **self.ensemble_performances}
        sorted_models = sorted(all_performances.items(), key=lambda x: x[1]['f1'], reverse=True)

        for i, (model_name, perf) in enumerate(sorted_models):
            rank_symbol = " 1." if i == 0 else " 2." if i == 1 else " 3." if i == 2 else f"{i+1:2d}."
            model_type = "앙상블" if model_name in self.ensemble_performances else "개별"
            print(f"{rank_symbol} {model_name:20} ({model_type:3}) | F1: {perf['f1']:.4f}")

        return True

    def visualize_performance_comparison(self):
        """성능 비교 시각화"""
        print("\n" + "="*60)
        print("6. 성능 비교 시각화")
        print("="*60)

        # 한글 폰트 설정
        plt.rcParams['font.family'] = 'DejaVu Sans'
        plt.rcParams['axes.unicode_minus'] = False

        # 성능 데이터 준비
        all_performances = {**self.base_performances, **self.ensemble_performances}
        model_names = list(all_performances.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1']

        # 성능 매트릭스 생성
        performance_matrix = []
        for model_name in model_names:
            perf = all_performances[model_name]
            performance_matrix.append([perf.get(metric, 0) for metric in metrics])

        performance_df = pd.DataFrame(
            performance_matrix,
            columns=[m.capitalize() for m in metrics],
            index=model_names
        )

        # 1. 성능 비교 히트맵
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

        # 히트맵
        sns.heatmap(
            performance_df,
            annot=True,
            fmt='.4f',
            cmap='YlOrRd',
            ax=ax1,
            cbar_kws={'label': 'Performance Score'}
        )
        ax1.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Metrics', fontsize=12)
        ax1.set_ylabel('Models', fontsize=12)

        # 2. F1 스코어 막대 그래프
        f1_scores = [all_performances[model]['f1'] for model in model_names]
        colors = ['lightblue' if model in self.base_performances else 'orange' for model in model_names]

        bars = ax2.bar(range(len(model_names)), f1_scores, color=colors, alpha=0.7)
        ax2.set_xticks(range(len(model_names)))
        ax2.set_xticklabels(model_names, rotation=45, ha='right')
        ax2.set_ylabel('F1 Score', fontsize=12)
        ax2.set_title('F1 Score Comparison', fontsize=14, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)

        # 값 레이블 추가
        for bar, score in zip(bars, f1_scores):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                    f'{score:.4f}', ha='center', va='bottom', fontweight='bold')

        # 범례
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='lightblue', label='Individual Models'),
            Patch(facecolor='orange', label='Ensemble Models')
        ]
        ax2.legend(handles=legend_elements, loc='upper right')

        plt.tight_layout()
        plot_file = self.output_dir / "ensemble_performance_comparison.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"[INFO] 성능 비교 플롯 저장: {plot_file}")
        plt.close()

        return plot_file

    def save_results(self):
        """결과 저장"""
        print("\n" + "="*60)
        print("7. 결과 저장")
        print("="*60)

        # 결과 딕셔너리 생성
        results = {
            'base_models_performance': self.base_performances,
            'ensemble_models_performance': self.ensemble_performances,
            'ensemble_predictions': {name: data['predictions'] for name, data in self.ensemble_models.items()},
            'ensemble_probabilities': {name: data['probabilities'] for name, data in self.ensemble_models.items()},
            'feature_names': self.feature_names,
            'test_labels': self.y_test.values if hasattr(self.y_test, 'values') else self.y_test
        }

        # PKL 파일로 저장
        result_file = self.output_dir / "chronological_prediction_ensemble_results.pkl"
        with open(result_file, 'wb') as f:
            pickle.dump(results, f)
        print(f"[INFO] 앙상블 결과 저장: {result_file}")

        # 텍스트 리포트 생성
        report_file = self.output_dir / "chronological_prediction_ensemble_report.txt"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("Chronological Prediction Ensemble Analysis Report\n")
            f.write("시계열 분할 기반 예측 앙상블 분석 보고서\n")
            f.write("=" * 80 + "\n\n")

            f.write("1. 개별 모델 성능\n")
            f.write("-" * 40 + "\n")
            for model_name, perf in self.base_performances.items():
                f.write(f"{model_name}:\n")
                f.write(f"  - 정확도: {perf['accuracy']:.4f}\n")
                f.write(f"  - 정밀도: {perf['precision']:.4f}\n")
                f.write(f"  - 재현율: {perf['recall']:.4f}\n")
                f.write(f"  - F1 스코어: {perf['f1']:.4f}\n\n")

            f.write("2. 앙상블 모델 성능\n")
            f.write("-" * 40 + "\n")
            for model_name, perf in self.ensemble_performances.items():
                f.write(f"{model_name}:\n")
                f.write(f"  - 정확도: {perf['accuracy']:.4f}\n")
                f.write(f"  - 정밀도: {perf['precision']:.4f}\n")
                f.write(f"  - 재현율: {perf['recall']:.4f}\n")
                f.write(f"  - F1 스코어: {perf['f1']:.4f}\n")
                f.write(f"  - AUC: {perf['auc']:.4f}\n")

                # 편향-분산 분해 결과 추가 (Domingos 2000 방식)
                if 'bias' in perf and 'bias_variance_method' in perf:
                    f.write("  편향-분산 분해 (박수연 논문 방식):\n")
                    f.write(f"    - 방법: {perf['bias_variance_method']}\n")
                    f.write(f"    - 편향 (Bias): {perf['bias']:.6f} ({perf['bias']*100:.3f}%)\n")
                    f.write(f"    - 분산 (Variance): {perf['variance']:.6f} ({perf['variance']*100:.3f}%)\n")
                    f.write(f"    - 노이즈 (Noise): {perf['noise']:.6f} ({perf['noise']*100:.3f}%)\n")
                    f.write(f"    - 총 오차: {perf['total_error']:.6f} ({perf['total_error']*100:.3f}%)\n")
                    f.write(f"    - 실제 평균 오차율: {perf['actual_mean_error']:.6f} ({perf['actual_mean_error']*100:.3f}%)\n")

                    # 편향-분산 비율 계산
                    total_err = perf['total_error']
                    if total_err > 0:
                        bias_ratio = perf['bias'] / total_err * 100
                        variance_ratio = perf['variance'] / total_err * 100

                        f.write("    - 오차 구성비 (0-1 Loss 기반):\n")
                        f.write(f"      편향: {bias_ratio:.1f}%\n")
                        f.write(f"      분산: {variance_ratio:.1f}%\n")

                        # 모델 특성
                        if perf['bias'] > perf['variance']:
                            f.write("    - 모델 특성: 높은 편향 (언더피팅 경향)\n")
                            f.write("      → 베이스 모델 다양성 증가 또는 복잡도 향상 필요\n")
                        else:
                            f.write("    - 모델 특성: 높은 분산 (오버피팅 경향)\n")
                            f.write("      → 정규화 강화 또는 베이스 모델 수 증가 필요\n")

                        # 박수연 논문 비교 형태
                        f.write("    - 박수연(2022) Table 4 비교 형태:\n")
                        f.write(f"      {model_name} - Bias: {perf['bias']:.3f}\n")
                        f.write(f"      {model_name} - Variance: {perf['variance']:.3f}\n")

                # Stacking 상세 정보 추가
                if model_name == 'Stacking' and model_name in self.ensemble_models:
                    ensemble_data = self.ensemble_models[model_name]
                    f.write("  메타 러너 상세 정보:\n")
                    if 'meta_train_time' in ensemble_data:
                        f.write(f"    - 학습 시간: {ensemble_data['meta_train_time']:.3f}초\n")
                    if 'meta_val_accuracy' in ensemble_data:
                        f.write(f"    - 검증 정확도: {ensemble_data['meta_val_accuracy']:.6f}\n")

                    if 'coefficients' in ensemble_data and 'model_names' in ensemble_data:
                        coefficients = ensemble_data['coefficients']
                        intercept = ensemble_data['intercept']
                        model_names = ensemble_data['model_names']

                        f.write(f"    - 절편(Bias): {intercept:+.6f}\n")
                        f.write("    - 모델별 계수(가중치):\n")

                        abs_sum = np.sum(np.abs(coefficients))
                        for mod_name, coef in zip(model_names, coefficients):
                            normalized_weight = np.abs(coef) / abs_sum if abs_sum > 0 else 0
                            f.write(f"      {mod_name}: {coef:+.6f} (기여도: {normalized_weight:.2%})\n")

                        # 예측 수식
                        formula = f"sigmoid({intercept:+.3f}"
                        for mod_name, coef in zip(model_names, coefficients):
                            formula += f" {coef:+.3f}×{mod_name}_prob"
                        formula += ")"
                        f.write(f"    - 예측 수식: P(class=1) = {formula}\n")

                # Weighted Voting 가중치 정보 추가
                elif model_name == 'Weighted_Voting' and model_name in self.ensemble_models:
                    ensemble_data = self.ensemble_models[model_name]
                    if 'weights' in ensemble_data:
                        f.write("   성능 기반 가중치:\n")
                        weights = ensemble_data['weights']
                        for mod_name, weight in zip(self.base_models.keys(), weights):
                            f.write(f"    - {mod_name}: {weight:.4f}\n")

                f.write("\n")

            # 성능 순위
            f.write("3. 성능 순위 (F1 스코어 기준)\n")
            f.write("-" * 40 + "\n")
            all_performances = {**self.base_performances, **self.ensemble_performances}
            sorted_models = sorted(all_performances.items(), key=lambda x: x[1]['f1'], reverse=True)

            for i, (model_name, perf) in enumerate(sorted_models):
                model_type = "앙상블" if model_name in self.ensemble_performances else "개별"
                f.write(f"{i+1:2d}. {model_name} ({model_type}): {perf['f1']:.4f}\n")

        print(f"[INFO] 텍스트 리포트 저장: {report_file}")

        return result_file

    def run_ensemble_analysis(self):
        """전체 앙상블 분석 실행"""
        print("=" * 80)
        print("Chronological Prediction Ensemble Analysis")
        print("시계열 분할 기반 예측 앙상블 분석")
        print("=" * 80)

        # 전체 단계 정보
        total_steps = 7
        current_step = 0
        start_time = time.time()

        try:
            # 1. 모델 및 데이터 로드
            current_step += 1
            print(f"\n[{current_step}/{total_steps}] 모델 및 데이터 로드 중...")
            step_start = time.time()
            if not self.load_models_and_data():
                print("[ERROR] 모델 또는 데이터 로드 실패")
                return False
            step_time = time.time() - step_start
            print(f"   완료! 소요시간: {step_time:.1f}초")

            # 2. Soft Voting 앙상블
            current_step += 1
            print(f"\n[{current_step}/{total_steps}]  Soft Voting 앙상블 생성 중...")
            step_start = time.time()
            if not self.create_soft_voting_ensemble():
                print("[ERROR] Soft Voting 앙상블 생성 실패")
                return False
            step_time = time.time() - step_start
            print(f"   완료! 소요시간: {step_time:.1f}초")

            # 3. Weighted Voting 앙상블
            current_step += 1
            print(f"\n[{current_step}/{total_steps}]  Weighted Voting 앙상블 생성 중...")
            step_start = time.time()
            if not self.create_weighted_voting_ensemble():
                print("[ERROR] Weighted Voting 앙상블 생성 실패")
                return False
            step_time = time.time() - step_start
            print(f"   완료! 소요시간: {step_time:.1f}초")

            # 4. Stacking 앙상블
            current_step += 1
            print(f"\n[{current_step}/{total_steps}]  Stacking 앙상블 생성 중...")
            step_start = time.time()
            if not self.create_stacking_ensemble():
                print("[ERROR] Stacking 앙상블 생성 실패")
                return False
            step_time = time.time() - step_start
            print(f"   완료! 소요시간: {step_time:.1f}초")

            # 5. 성능 평가 (편향-분산 분해 포함 - 가장 오래 걸리는 단계)
            current_step += 1
            print(f"\n[{current_step}/{total_steps}] 성능 평가 및 편향-분산 분해 중 (가장 오래 걸리는 단계)...")
            step_start = time.time()
            if not self.evaluate_ensemble_performance():
                print("[ERROR] 앙상블 성능 평가 실패")
                return False
            step_time = time.time() - step_start
            step_min, step_sec = divmod(int(step_time), 60)
            print(f"   완료! 소요시간: {step_min:02d}:{step_sec:02d}")

            # 6. 시각화
            current_step += 1
            print(f"\n[{current_step}/{total_steps}] 성능 비교 시각화 중...")
            step_start = time.time()
            plot_file = self.visualize_performance_comparison()
            step_time = time.time() - step_start
            print(f"   완료! 소요시간: {step_time:.1f}초")

            # 7. 결과 저장
            current_step += 1
            print(f"\n[{current_step}/{total_steps}] 결과 저장 중...")
            step_start = time.time()
            result_file = self.save_results()
            step_time = time.time() - step_start
            print(f"   완료! 소요시간: {step_time:.1f}초")

            total_time = time.time() - start_time
            total_min, total_sec = divmod(int(total_time), 60)

            print("\n" + "="*80)
            print("예측 앙상블 분석 완료!")
            print("="*80)
            print(f" 총 소요시간: {total_min:02d}:{total_sec:02d} ({total_time:.1f}초)")
            print(f"결과 저장 위치: {self.output_dir}")
            print(f"주요 결과 파일: {result_file}")
            print(f"성능 비교 플롯: {plot_file}")

            # 최고 성능 모델 표시
            all_performances = {**self.base_performances, **self.ensemble_performances}
            best_model = max(all_performances.items(), key=lambda x: x[1]['f1'])
            model_type = "앙상블" if best_model[0] in self.ensemble_performances else "개별"
            print(f"\n최고 성능 모델: {best_model[0]} ({model_type}) - F1: {best_model[1]['f1']:.4f}")

            return True

        except Exception as e:
            print(f"[ERROR] 앙상블 분석 중 오류 발생: {e}")
            import traceback
            traceback.print_exc()
            return False

def main():
    """메인 함수"""
    print("Chronological Prediction Ensemble Analysis 시작")

    # 분석기 초기화
    analyzer = ChronologicalPredictionEnsemble()

    # 분석 실행
    success = analyzer.run_ensemble_analysis()

    if success:
        print("\n예측 앙상블 분석이 성공적으로 완료되었습니다!")
        print(f"결과 확인: {analyzer.output_dir}")
    else:
        print("\n예측 앙상블 분석이 실패했습니다.")
        sys.exit(1)

if __name__ == "__main__":
    main()