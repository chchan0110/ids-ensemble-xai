#!/usr/bin/env python3
"""
06. 베이스 모델 SHAP 분석

- 04단계 모델(CatBoost, LightGBM, XGBoost)별 SHAP 값 계산
- 모델별 피처 중요도 비교
- 출력: shap_base_models/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import time
from pathlib import Path
import warnings

# SHAP
import shap

warnings.filterwarnings('ignore')

# 설정
INPUT_DIR = "base_models"
DATA_DIR = "preprocessed"
OUTPUT_DIR = "shap_base_models"
SAMPLE_SIZE = 5000  # SHAP 계산 샘플

def setup_output_directory():
    """출력 디렉토리 생성"""
    Path(OUTPUT_DIR).mkdir(exist_ok=True)
    print(f"XAI 분석 출력: {OUTPUT_DIR}/")

def load_models_and_data():
    """모델과 데이터 로드"""
    print("\n모델 및 데이터 로드")
    print("=" * 50)

    # 모델 로드
    models = {}
    model_files = {
        'CatBoost_GPU': f"{INPUT_DIR}/CatBoost_GPU_chronological.pkl",
        'LightGBM_GPU': f"{INPUT_DIR}/LightGBM_GPU_chronological.pkl",
        'XGBoost_GPU': f"{INPUT_DIR}/XGBoost_GPU_chronological.pkl"
    }

    for name, filepath in model_files.items():
        if Path(filepath).exists():
            models[name] = joblib.load(filepath)
            print(f"   {name} 모델 로드")
        else:
            print(f"   {name} 모델 없음: {filepath}")

    # 테스트 데이터 로드
    test_path = f"{DATA_DIR}/test_chronological_final.parquet"
    test_df = pd.read_parquet(test_path)

    feature_columns = [col for col in test_df.columns if col != 'target']
    X_test = test_df[feature_columns]
    y_test = test_df['target']

    print(f"   테스트 데이터: {len(test_df):,}행 × {len(feature_columns)}피처")

    return models, X_test, y_test, feature_columns

def calculate_shap_values(models, X_test, y_test, feature_columns):
    """SHAP 값 계산"""
    print("\nSHAP 값 계산")
    print("=" * 50)

    # 샘플링
    sample_indices = np.random.choice(len(X_test), SAMPLE_SIZE, replace=False)
    X_sample = X_test.iloc[sample_indices]
    y_sample = y_test.iloc[sample_indices]

    print(f"   샘플링: {len(X_test):,} → {SAMPLE_SIZE:,}개")
    print(f"   분포: 정탐 {(y_sample==1).mean():.2%}, 오탐 {(y_sample==0).mean():.2%}")

    shap_results = {}

    for model_name, model in models.items():
        print(f"\n{model_name} SHAP 계산...")
        start_time = time.time()

        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample)

            # 다중 출력 처리
            if isinstance(shap_values, list):
                shap_values = shap_values[1] if len(shap_values) == 2 else shap_values[0]

            # 피처 중요도
            feature_importance = np.abs(shap_values).mean(0)

            shap_results[model_name] = {
                'shap_values': shap_values,
                'feature_importance': feature_importance,
                'explainer': explainer,
                'time': time.time() - start_time
            }

            print(f"   완료: {shap_results[model_name]['time']:.2f}초")
            print(f"   Top 피처: {feature_columns[np.argmax(feature_importance)]}")

        except Exception as e:
            print(f"   실패: {str(e)}")

    return shap_results, X_sample, y_sample

def analyze_feature_importance(shap_results, feature_columns):
    """피처 중요도 상세 분석"""
    print("\n피처 중요도 상세 분석")
    print("=" * 50)

    analysis_results = {}

    for model_name, result in shap_results.items():
        print(f"\n{model_name} Top 10 피처:")

        feature_importance = result['feature_importance']

        # Top 10 피처 추출
        top_indices = np.argsort(feature_importance)[-10:][::-1]
        top_features = [(feature_columns[i], feature_importance[i]) for i in top_indices]

        for i, (feature, importance) in enumerate(top_features, 1):
            print(f"   {i:2d}. {feature:<25}: {importance:.4f}")

        analysis_results[model_name] = {
            'top_features': top_features,
            'feature_importance': feature_importance
        }

        # 시간 관련 피처 분석
        time_features = [f for f in feature_columns if any(tf in f for tf in ['hour', 'day_of_week', 'month', 'duration'])]
        if time_features:
            print("   시간 피처 중요도:")
            time_importances = [(f, feature_importance[feature_columns.index(f)]) for f in time_features]
            time_importances.sort(key=lambda x: x[1], reverse=True)
            for feature, importance in time_importances[:5]:
                print(f"      {feature:<25}: {importance:.4f}")

    return analysis_results

def create_consensus_analysis(analysis_results):
    """모델 간 합의도 분석"""
    print("\n모델 간 합의도 분석")
    print("=" * 50)

    # 각 모델의 Top 5 피처 수집
    all_top_features = {}
    for model_name, analysis in analysis_results.items():
        for i, (feature, importance) in enumerate(analysis['top_features'][:5]):
            if feature not in all_top_features:
                all_top_features[feature] = []
            all_top_features[feature].append((model_name, importance, i+1))  # 순위 포함

    # 합의도 계산
    consensus_features = []
    for feature, model_info in all_top_features.items():
        avg_importance = np.mean([info[1] for info in model_info])
        model_count = len(model_info)
        avg_rank = np.mean([info[2] for info in model_info])

        consensus_features.append({
            'feature': feature,
            'avg_importance': avg_importance,
            'model_count': model_count,
            'avg_rank': avg_rank,
            'models': [info[0] for info in model_info]
        })

    # 합의도 순으로 정렬 (모델 수 > 평균 중요도)
    consensus_features.sort(key=lambda x: (x['model_count'], x['avg_importance']), reverse=True)

    print("   합의 Top 10 피처:")
    for i, item in enumerate(consensus_features[:10], 1):
        models_str = ", ".join(item['models'])
        print(f"   {i:2d}. {item['feature']:<25}: {item['model_count']}/3 모델, 평균 {item['avg_importance']:.4f}")
        print(f"       → 모델: {models_str}")

    return consensus_features

def main():
    """메인 실행"""
    print("시계열 GPU 모델 XAI 분석")
    print("=" * 60)

    start_time = time.time()

    # 1. 설정
    setup_output_directory()

    # 2. 로드
    models, X_test, y_test, feature_columns = load_models_and_data()

    if not models:
        print("모델이 없습니다. 04단계를 먼저 실행하세요.")
        return

    # 3. SHAP 계산
    shap_results, X_sample, y_sample = calculate_shap_values(
        models, X_test, y_test, feature_columns
    )

    # 4. 피처 중요도 상세 분석
    analysis_results = analyze_feature_importance(shap_results, feature_columns)

    # 5. 합의도 분석
    consensus_features = create_consensus_analysis(analysis_results)

    # 6. 결과 저장
    final_results = {
        'shap_results': shap_results,
        'analysis_results': analysis_results,
        'consensus_features': consensus_features,
        'sample_info': {
            'sample_size': len(X_sample),
            'normal_ratio': (y_sample == 1).mean(),
            'attack_ratio': (y_sample == 0).mean(),
            'feature_count': len(feature_columns)
        },
        'timestamp': pd.Timestamp.now().isoformat()
    }

    results_path = f"{OUTPUT_DIR}/chronological_xai_results.pkl"
    joblib.dump(final_results, results_path)
    print(f"\nXAI 분석 결과 저장: {results_path}")

    print("\n06단계 XAI 분석 완료!")
    print(f"총 시간: {time.time() - start_time:.2f}초")
    print(f"분석된 모델: {len(shap_results)}개")
    print("다음 단계: 07_explain_ensemble.py")

if __name__ == "__main__":
    main()