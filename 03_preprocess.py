#!/usr/bin/env python3
"""
03. 전처리

- 01단계 분할 데이터(train/val/test) 로드 및 일관성 검증
- Train 구간 기준으로 StandardScaler + One-Hot 인코딩 학습 후 전체 구간에 적용 (12 → 75 피처)
- 출력: preprocessed/
"""

import pandas as pd
import numpy as np
import os
import time
import joblib
from pathlib import Path

# 출력 디렉토리 설정
OUTPUT_DIR = "preprocessed"
INPUT_DIR = "data_split"

def setup_output_directory():
    """출력 디렉토리 설정"""
    Path(OUTPUT_DIR).mkdir(exist_ok=True)
    print(f"출력 디렉토리: {OUTPUT_DIR}/")

def load_chronological_datasets():
    """01단계에서 분할된 시계열 데이터셋 로드"""
    print("\n시계열 분할 데이터 로드")
    print("=" * 50)

    datasets = {}
    file_info = {}

    files = {
        'train': f"{INPUT_DIR}/train_chronological.parquet",
        'val': f"{INPUT_DIR}/val_chronological.parquet",
        'test': f"{INPUT_DIR}/test_chronological.parquet"
    }

    total_load_time = 0

    for name, filepath in files.items():
        print(f"\n   {name} 데이터 로드 중...")

        if not os.path.exists(filepath):
            raise FileNotFoundError(f"파일을 찾을 수 없습니다: {filepath}")

        start_time = time.time()
        df = pd.read_parquet(filepath)
        load_time = time.time() - start_time
        total_load_time += load_time

        file_size_mb = os.path.getsize(filepath) / 1024**2
        memory_mb = df.memory_usage(deep=True).sum() / 1024**2

        datasets[name] = df
        file_info[name] = {
            'rows': len(df),
            'columns': len(df.columns),
            'file_size_mb': file_size_mb,
            'memory_mb': memory_mb,
            'load_time': load_time
        }

        print(f"      완료: {len(df):,}행 × {len(df.columns)}열")
        print(f"      파일: {file_size_mb:.1f}MB → 메모리: {memory_mb:.1f}MB")
        print(f"       로드 시간: {load_time:.2f}초")

    print(f"\n전체 로드 완료: {total_load_time:.2f}초")
    print(f"   총 데이터: {sum(info['rows'] for info in file_info.values()):,}행")

    return datasets, file_info

def verify_data_consistency(datasets):
    """데이터 일관성 검증"""
    print("\n데이터 일관성 검증")
    print("=" * 50)

    train_df = datasets['train']
    val_df = datasets['val']
    test_df = datasets['test']

    # 1. 컬럼 일관성 확인
    train_cols = set(train_df.columns)
    val_cols = set(val_df.columns)
    test_cols = set(test_df.columns)

    if train_cols == val_cols == test_cols:
        print("컬럼 일관성: 훈련/검증/테스트 데이터 컬럼 동일")
        feature_names = list(train_df.columns)
        if 'target' in feature_names:
            feature_names.remove('target')  # 타겟 변수 제외
    else:
        print("컬럼 불일치:")
        all_cols = train_cols | val_cols | test_cols
        for col in sorted(all_cols):
            status = []
            if col in train_cols: status.append("훈련")
            if col in val_cols: status.append("검증")
            if col in test_cols: status.append("테스트")
            if len(status) < 3:
                print(f"   {col}: {', '.join(status)}에만 존재")

        # 공통 컬럼만 사용
        common_cols = train_cols & val_cols & test_cols
        feature_names = list(common_cols)
        if 'target' in feature_names:
            feature_names.remove('target')
        print(f"   공통 컬럼 사용: {len(common_cols)}개")

    # 2. 데이터 타입 일관성 확인
    dtype_issues = []
    for col in feature_names + ['target']:
        if col in train_df.columns and col in val_df.columns and col in test_df.columns:
            train_dtype = train_df[col].dtype
            val_dtype = val_df[col].dtype
            test_dtype = test_df[col].dtype

            if not (train_dtype == val_dtype == test_dtype):
                dtype_issues.append((col, train_dtype, val_dtype, test_dtype))

    if not dtype_issues:
        print("데이터 타입: 훈련/검증/테스트 데이터 타입 일치")
    else:
        print(" 데이터 타입 불일치:")
        for col, train_t, val_t, test_t in dtype_issues:
            print(f"   {col}: 훈련({train_t}) vs 검증({val_t}) vs 테스트({test_t})")

    # 3. 타겟 변수 분포 확인
    print("\n타겟 변수 분포:")
    for name, df in datasets.items():
        if 'target' in df.columns:
            target_dist = df['target'].value_counts().sort_index()
            total = len(df)

            attack_count = target_dist.get(0, 0)  # 오탐
            normal_count = target_dist.get(1, 0)  # 정탐

            attack_pct = attack_count / total * 100
            normal_pct = normal_count / total * 100

            print(f"   {name:6s}: 오탐 {attack_pct:5.2f}% ({attack_count:,}개), "
                  f"정탐 {normal_pct:5.2f}% ({normal_count:,}개)")
        else:
            print(f"   {name:6s}: target 컬럼 없음")

    # 4. 피처별 기본 통계 비교
    print("\n주요 피처 통계 비교:")
    key_features = ['packetSize', 'sourcePort', 'destinationPort', 'eventCount']

    for feature in key_features:
        if feature in feature_names:
            print(f"   {feature:15s}:")
            for name, df in datasets.items():
                if feature in df.columns:
                    mean_val = df[feature].mean()
                    std_val = df[feature].std()
                    print(f"      {name:6s}: 평균={mean_val:8.2f}, 표준편차={std_val:8.2f}")

    return feature_names

def analyze_feature_distributions(datasets, feature_names):
    """피처 분포 상세 분석"""
    print("\n피처 분포 상세 분석")
    print("=" * 50)

    # 결측값 확인
    print("\n결측값 분석:")
    for name, df in datasets.items():
        missing_count = df[feature_names].isnull().sum().sum()
        total_values = len(df) * len(feature_names)
        missing_pct = missing_count / total_values * 100

        print(f"   {name:6s}: {missing_count:,}개 ({missing_pct:.4f}%)")

        if missing_count > 0:
            missing_by_col = df[feature_names].isnull().sum()
            missing_cols = missing_by_col[missing_by_col > 0]
            for col, count in missing_cols.items():
                col_pct = count / len(df) * 100
                print(f"      {col}: {count:,}개 ({col_pct:.2f}%)")

    # 수치형 피처 분포 요약
    print("\n수치형 피처 분포 요약:")
    numeric_features = []
    for feature in feature_names:
        if feature in datasets['train'].columns:
            if pd.api.types.is_numeric_dtype(datasets['train'][feature]):
                numeric_features.append(feature)

    print(f"   수치형 피처: {len(numeric_features)}개")
    print(f"   피처 목록: {numeric_features[:5]}{'...' if len(numeric_features) > 5 else ''}")

    # 범주형 피처 분포 요약
    categorical_features = [f for f in feature_names if f not in numeric_features]
    print(f"   범주형 피처: {len(categorical_features)}개")
    if categorical_features:
        print(f"   피처 목록: {categorical_features}")

        # 범주형 피처 유니크 값 수 확인
        for feature in categorical_features[:3]:  # 처음 3개만
            print(f"      {feature}:")
            for name, df in datasets.items():
                if feature in df.columns:
                    unique_count = df[feature].nunique()
                    print(f"         {name}: {unique_count:,}개 유니크 값")

def apply_advanced_preprocessing(datasets, feature_names):
    """고급 전처리 기법 적용 (범주형/수치형 처리)"""
    print("\n고급 전처리 기법 적용")
    print("=" * 50)

    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.compose import ColumnTransformer
    import joblib

    # 훈련 데이터 기준으로 전처리기 학습
    train_df = datasets['train'].copy()
    val_df = datasets['val'].copy()
    test_df = datasets['test'].copy()

    # 피처 타입 분류
    numeric_features = []
    categorical_features = []

    # 명시적으로 범주형으로 처리할 피처들
    force_categorical = ['protocol', 'directionType', 'jumboPayloadFlag', 'orgIDX']

    for feature in feature_names:
        if feature in train_df.columns:
            if feature in force_categorical:
                # 명시적으로 범주형으로 지정된 피처들
                categorical_features.append(feature)
            elif pd.api.types.is_numeric_dtype(train_df[feature]):
                numeric_features.append(feature)
            else:
                categorical_features.append(feature)

    print(f"   수치형 피처: {len(numeric_features)}개")
    print(f"   범주형 피처: {len(categorical_features)}개")

    # 전처리 파이프라인 구성
    preprocessors = []

    # 수치형 피처 스케일링
    if numeric_features:
        print("\n   수치형 피처 StandardScaler 적용:")
        for feat in numeric_features[:5]:  # 처음 5개만 출력
            mean_val = train_df[feat].mean()
            std_val = train_df[feat].std()
            print(f"      {feat}: 평균={mean_val:.2f}, 표준편차={std_val:.2f}")
        if len(numeric_features) > 5:
            print(f"      ... 및 {len(numeric_features)-5}개 추가")

        preprocessors.append(('num', StandardScaler(), numeric_features))

    # 범주형 피처 One-Hot Encoding
    if categorical_features:
        print("\n    범주형 피처 One-Hot Encoding 적용:")
        for feat in categorical_features:
            unique_count = train_df[feat].nunique()
            print(f"      {feat}: {unique_count}개 고유값")

            # 고차원 범주형 피처 처리 (100개 이상)
            if unique_count > 100:
                print("          고차원 피처: 상위 50개만 유지")
                # 상위 50개 카테고리만 유지, 나머지는 'OTHER'로 처리
                top_categories = train_df[feat].value_counts().head(50).index
                for name, df in datasets.items():
                    df[feat] = df[feat].where(df[feat].isin(top_categories), 'OTHER')

        preprocessors.append(('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features))

    # ColumnTransformer 생성
    if preprocessors:
        column_transformer = ColumnTransformer(
            transformers=preprocessors,
            remainder='passthrough'  # 나머지 컬럼은 그대로 유지
        )

        # 훈련 데이터에 fit
        print("\n   전처리기 학습 중...")
        X_train = train_df[feature_names]
        y_train = train_df['target']

        X_train_transformed = column_transformer.fit_transform(X_train)

        # 검증/테스트 데이터에 transform
        X_val_transformed = column_transformer.transform(val_df[feature_names])
        X_test_transformed = column_transformer.transform(test_df[feature_names])

        # 변환된 피처명 생성
        try:
            feature_names_out = column_transformer.get_feature_names_out()
        except:
            # 피처명 생성 실패시 기본명 사용
            n_features = X_train_transformed.shape[1]
            feature_names_out = [f'feature_{i}' for i in range(n_features)]

        # DataFrame으로 재구성
        datasets['train'] = pd.DataFrame(X_train_transformed, columns=feature_names_out, index=train_df.index)
        datasets['train']['target'] = y_train

        datasets['val'] = pd.DataFrame(X_val_transformed, columns=feature_names_out, index=val_df.index)
        datasets['val']['target'] = val_df['target']

        datasets['test'] = pd.DataFrame(X_test_transformed, columns=feature_names_out, index=test_df.index)
        datasets['test']['target'] = test_df['target']

        # 전처리기 저장
        joblib.dump(column_transformer, f"{OUTPUT_DIR}/column_transformer.pkl")

        # 새로운 피처명 리스트
        new_feature_names = list(feature_names_out)

        print("   전처리 완료:")
        print(f"      원본 피처: {len(feature_names)}개")
        print(f"      변환 피처: {len(new_feature_names)}개")
        print(f"      전처리기 저장: {OUTPUT_DIR}/column_transformer.pkl")

        return datasets, new_feature_names

    else:
        print("    적용할 전처리가 없습니다.")
        return datasets, feature_names

def save_preprocessed_datasets(datasets, feature_names):
    """전처리된 데이터셋 저장"""
    print("\n전처리된 데이터셋 저장")
    print("=" * 50)

    # 저장할 파일 정보
    save_files = {
        'train': f"{OUTPUT_DIR}/train_chronological_final.parquet",
        'val': f"{OUTPUT_DIR}/val_chronological_final.parquet",
        'test': f"{OUTPUT_DIR}/test_chronological_final.parquet"
    }

    total_size_gb = 0
    save_summary = {}

    for name, filepath in save_files.items():
        df = datasets[name]

        print(f"\n   {name} 데이터 저장 중...")
        start_time = time.time()

        # 저장
        df.to_parquet(filepath, compression='snappy', index=False)

        save_time = time.time() - start_time
        file_size_gb = os.path.getsize(filepath) / 1024**3
        total_size_gb += file_size_gb

        save_summary[name] = {
            'filepath': filepath,
            'rows': len(df),
            'size_gb': file_size_gb,
            'save_time': save_time
        }

        print(f"      완료: {len(df):,}행, {file_size_gb:.3f}GB, {save_time:.2f}초")

    print("\n모든 데이터셋 저장 완료:")
    print(f"   총 크기: {total_size_gb:.3f}GB")
    print(f"   위치: {OUTPUT_DIR}/")

    return save_summary

def save_preprocessing_metadata(datasets, feature_names, file_info, save_summary):
    """전처리 메타데이터 저장"""
    print("\n전처리 메타데이터 저장")
    print("=" * 50)

    # 1. 피처 목록 저장
    feature_df = pd.DataFrame({'feature': feature_names})
    feature_df.to_csv(f"{OUTPUT_DIR}/feature_names.txt", index=False, header=False)

    # 2. 상세 메타데이터 저장
    metadata = {
        'preprocessing_info': {
            'source_step': 'data_split',
            'preprocessing_date': pd.Timestamp.now().isoformat(),
            'chronological_split': True,
            'split_ratio': '6:2:2'
        },
        'feature_info': {
            'feature_names': feature_names,
            'num_features': len(feature_names),
            'excluded_features': ['detectStart_dt', 'detectEnd_dt', 'year'],
            'has_target': True
        },
        'dataset_info': {
            name: {
                'rows': info['rows'],
                'columns': info['columns'],
                'file_size_mb': info['file_size_mb'],
                'final_size_gb': save_summary[name]['size_gb']
            }
            for name, info in file_info.items()
        },
        'data_distribution': {}
    }

    # 타겟 분포 추가
    for name, df in datasets.items():
        if 'target' in df.columns:
            target_dist = df['target'].value_counts().sort_index()
            total = len(df)

            metadata['data_distribution'][name] = {
                'total_samples': total,
                'attack_samples': int(target_dist.get(0, 0)),
                'normal_samples': int(target_dist.get(1, 0)),
                'attack_ratio': float(target_dist.get(0, 0) / total),
                'normal_ratio': float(target_dist.get(1, 0) / total)
            }

    # 메타데이터 저장
    metadata_file = f"{OUTPUT_DIR}/preprocessing_metadata.pkl"
    joblib.dump(metadata, metadata_file)

    # JSON 형태로도 저장 (읽기 편의성)
    import json
    json_file = f"{OUTPUT_DIR}/preprocessing_metadata.json"

    # numpy 타입을 JSON 직렬화 가능하도록 변환
    def convert_numpy(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    # JSON 직렬화를 위해 딕셔너리 재귀적으로 변환
    def make_json_serializable(obj):
        if isinstance(obj, dict):
            return {k: make_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [make_json_serializable(v) for v in obj]
        else:
            return convert_numpy(obj)

    json_metadata = make_json_serializable(metadata)

    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(json_metadata, f, indent=2, ensure_ascii=False)

    print(f"   피처 목록: {OUTPUT_DIR}/feature_names.txt")
    print(f"   메타데이터: {OUTPUT_DIR}/preprocessing_metadata.pkl")
    print(f"   메타데이터(JSON): {OUTPUT_DIR}/preprocessing_metadata.json")

    # 요약 정보 출력
    print("\n최종 데이터셋 요약:")
    for name in ['train', 'val', 'test']:
        if name in metadata['data_distribution']:
            dist = metadata['data_distribution'][name]
            print(f"   {name:6s}: {dist['total_samples']:,}개 "
                  f"(정탐 {dist['normal_ratio']*100:.2f}%, "
                  f"오탐 {dist['attack_ratio']*100:.2f}%)")

def main():
    """메인 실행 함수"""
    print("시계열 분할 데이터 전처리 시작")
    print("=" * 60)

    overall_start_time = time.time()

    # 1. 시계열 분할 데이터 로드
    datasets, file_info = load_chronological_datasets()

    # 2. 데이터 일관성 검증
    feature_names = verify_data_consistency(datasets)

    # 3. 피처 분포 분석
    analyze_feature_distributions(datasets, feature_names)

    # 4. 고급 전처리 기법 적용 (범주형/수치형 처리)
    datasets, feature_names = apply_advanced_preprocessing(datasets, feature_names)

    # 5. 전처리된 데이터셋 저장
    save_summary = save_preprocessed_datasets(datasets, feature_names)

    # 6. 메타데이터 저장
    save_preprocessing_metadata(datasets, feature_names, file_info, save_summary)

    total_time = time.time() - overall_start_time

    print("\n시계열 데이터 전처리 완료!")
    print(f" 총 소요 시간: {total_time:.2f}초")
    print("출력 파일:")
    for name, summary in save_summary.items():
        print(f"   {name:6s}: {summary['filepath']} ({summary['rows']:,}개)")
    print(f"피처 수: {len(feature_names)}개")
    print("다음 단계: 04_train_base_models.py")

if __name__ == "__main__":
    # 0. 출력 디렉토리 설정
    setup_output_directory()

    # 메인 처리 실행
    main()