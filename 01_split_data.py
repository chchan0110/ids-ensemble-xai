"""
01. 시계열 데이터 분할

- training_set.parquet에서 시간 파생 피처(duration, hour, day_of_week, month) 생성
- 누설 위험 컬럼(analyResult, attackType 등) 제외, 네트워크 피처 12개 선택
- 탐지 시각(detectStart) 순으로 정렬한 뒤 Train/Validation/Test = 6:2:2 분할
- 출력: data_split/
"""

import pandas as pd
import time
import os
import gc
from pathlib import Path

# 출력 디렉토리 설정
OUTPUT_DIR = "data_split"

def setup_output_directory():
    """출력 디렉토리 생성"""
    Path(OUTPUT_DIR).mkdir(exist_ok=True)
    print(f"출력 디렉토리: {OUTPUT_DIR}/")

def load_and_process_chunked(chunk_size=2000000):
    """청크별 로드 및 시간 피처 생성 (메모리 효율적)"""
    print("청크별 데이터 처리 시작...")
    start_time = time.time()

    if not os.path.exists('training_set.parquet'):
        raise FileNotFoundError("training_set.parquet 파일이 없습니다!")

    # 전체 행 수 확인 (메타데이터만)
    df_info = pd.read_parquet('training_set.parquet', columns=['analyResult'])
    total_rows = len(df_info)
    del df_info
    gc.collect()

    print(f"   전체 행 수: {total_rows:,}개")
    print(f"   청크 크기: {chunk_size:,}개")

    num_chunks = (total_rows + chunk_size - 1) // chunk_size
    print(f"   예상 청크 수: {num_chunks}개")

    # 전체 데이터 로드 (청크 처리용)
    print("   전체 데이터 로드 중...")
    full_df = pd.read_parquet('training_set.parquet')
    load_time = time.time() - start_time

    print(f"로드 완료: {len(full_df):,}행, {len(full_df.columns)}컬럼, {load_time:.1f}초")

    # 청크별 시간 피처 생성
    processed_chunks = []

    for i in range(num_chunks):
        chunk_start = i * chunk_size
        chunk_end = min((i + 1) * chunk_size, total_rows)

        print(f"\n   청크 {i+1}/{num_chunks} 처리 중 ({chunk_start:,} ~ {chunk_end:,})")

        # 청크 추출
        chunk_df = full_df.iloc[chunk_start:chunk_end].copy()

        # 청크별 시간 피처 생성
        processed_chunk = create_time_features_chunk(chunk_df, chunk_num=i+1)
        processed_chunks.append(processed_chunk)

        # 진행상황 출력
        elapsed_time = time.time() - start_time
        progress = (i + 1) / num_chunks * 100
        print(f"      처리 완료: {len(processed_chunk):,}개 → 진행률 {progress:.1f}% ({elapsed_time:.1f}초)")

        # 메모리 정리
        del chunk_df, processed_chunk
        if i % 5 == 0:  # 5개 청크마다 가비지 컬렉션
            gc.collect()

    # 원본 데이터 메모리 해제
    del full_df
    gc.collect()

    # 청크 결합
    print("\n청크 결합 중...")
    combine_start = time.time()

    df_combined = pd.concat(processed_chunks, ignore_index=True)

    # 처리된 청크들 메모리 해제
    del processed_chunks
    gc.collect()

    combine_time = time.time() - combine_start
    total_time = time.time() - start_time

    print(f"청크 처리 완료: {len(df_combined):,}행, {total_time:.1f}초")
    print(f"   결합 시간: {combine_time:.1f}초")

    return df_combined

def create_time_features_chunk(chunk_df, chunk_num=1):
    """청크별 시간 피처 생성 (메모리 효율적)"""

    def fast_parse_timestamp(timestamp):
        """고속 타임스탬프 파싱 (YYYYMMDDHHMMSS)"""
        try:
            if pd.isna(timestamp):
                return pd.NaT
            timestamp_str = str(timestamp)
            if len(timestamp_str) == 14:
                year = int(timestamp_str[:4])
                month = int(timestamp_str[4:6])
                day = int(timestamp_str[6:8])
                hour = int(timestamp_str[8:10])
                minute = int(timestamp_str[10:12])
                second = int(timestamp_str[12:14])

                return pd.Timestamp(year=year, month=month, day=day,
                                  hour=hour, minute=minute, second=second)
            else:
                return pd.NaT
        except:
            return pd.NaT

    # 시간 컬럼 확인
    time_columns = ['detectStart', 'detectEnd']
    missing_cols = [col for col in time_columns if col not in chunk_df.columns]
    if missing_cols:
        raise ValueError(f"필수 시간 컬럼이 없습니다: {missing_cols}")

    # 타임스탬프 파싱 (청크별)
    chunk_df['detectStart_dt'] = chunk_df['detectStart'].apply(fast_parse_timestamp)
    chunk_df['detectEnd_dt'] = chunk_df['detectEnd'].apply(fast_parse_timestamp)

    # 주요 시간 피처 생성
    chunk_df['duration_seconds'] = (chunk_df['detectEnd_dt'] - chunk_df['detectStart_dt']).dt.total_seconds()
    chunk_df['duration_seconds'] = chunk_df['duration_seconds'].fillna(0)

    # 시간대별 피처 (detectStart 기준)
    chunk_df['hour'] = chunk_df['detectStart_dt'].dt.hour
    chunk_df['day_of_week'] = chunk_df['detectStart_dt'].dt.dayofweek
    chunk_df['month'] = chunk_df['detectStart_dt'].dt.month
    chunk_df['year'] = chunk_df['detectStart_dt'].dt.year

    # 결측값 처리 (시간 피처)
    time_features = ['hour', 'day_of_week', 'month', 'year']
    for feature in time_features:
        chunk_df[feature] = chunk_df[feature].fillna(0).astype(int)

    # 원본 문자열 컬럼 제거 (메모리 절약)
    chunk_df = chunk_df.drop(['detectStart', 'detectEnd'], axis=1)

    # problematic 컬럼 제거
    problematic_columns = [
        'payload',       # 페이로드 편향성 + 타입 문제
        'detectName',    # 비식별화된 탐지패턴명
        'attackType',    # 탐지시스템 추론 결과
        'sourceIP',      # 비식별화된 IP
        'destinationIP', # 비식별화된 IP
        'uid'           # 고유 키값
    ]

    # 존재하는 problematic 컬럼만 제거
    existing_problematic = [col for col in problematic_columns if col in chunk_df.columns]
    if existing_problematic:
        chunk_df = chunk_df.drop(existing_problematic, axis=1)

    # 순수 네트워크 피처 (12개)
    pure_network_features = [
        # 네트워크 패킷 자체의 속성
        'sourcePort', 'destinationPort', 'protocol', 'directionType',
        'packetSize', 'eventCount', 'jumboPayloadFlag', 'orgIDX',
        # 시간 정보 (패킷 발생/지속 시간)
        'duration_seconds', 'hour', 'day_of_week', 'month'
    ]

    # 시간 분석용 추가 컬럼 (최종 저장시 제외)
    analysis_columns = ['detectStart_dt', 'year']

    # 존재하는 피처만 선택 (analyResult + 시간분석용 컬럼 유지)
    available_features = [col for col in pure_network_features if col in chunk_df.columns]
    available_analysis = [col for col in analysis_columns if col in chunk_df.columns]
    required_cols = available_features + available_analysis + ['analyResult']

    # 누락된 필수 컬럼 확인
    missing_cols = [col for col in required_cols if col not in chunk_df.columns]
    if missing_cols:
        print(f"    누락된 컬럼: {missing_cols}")
        # 누락된 피처는 제외하고 진행
        available_required = [col for col in required_cols if col in chunk_df.columns]
        chunk_df = chunk_df[available_required].copy()
    else:
        chunk_df = chunk_df[required_cols].copy()

    # 전체 데이터 결측값 처리
    chunk_df = chunk_df.fillna(0)

    # orgIDX 특별 처리
    if 'orgIDX' in chunk_df.columns:
        chunk_df['orgIDX'] = chunk_df['orgIDX'].fillna(0)

    # 타겟 변수 변환 (1=정탐, 2=오탐 → 1=정탐, 0=오탐)
    if 'analyResult' in chunk_df.columns:
        chunk_df['target'] = (chunk_df['analyResult'] == 1).astype(int)
        chunk_df = chunk_df.drop('analyResult', axis=1)

    return chunk_df

def create_time_features(df):
    """시간 피처 생성"""
    print("\n시간 피처 생성 중...")
    start_time = time.time()

    def fast_parse_timestamp(timestamp):
        """고속 타임스탬프 파싱 (YYYYMMDDHHMMSS)"""
        try:
            if pd.isna(timestamp):
                return pd.NaT
            timestamp_str = str(timestamp)
            if len(timestamp_str) == 14:
                year = int(timestamp_str[:4])
                month = int(timestamp_str[4:6])
                day = int(timestamp_str[6:8])
                hour = int(timestamp_str[8:10])
                minute = int(timestamp_str[10:12])
                second = int(timestamp_str[12:14])

                return pd.Timestamp(year=year, month=month, day=day,
                                  hour=hour, minute=minute, second=second)
            else:
                return pd.NaT
        except:
            return pd.NaT

    # 시간 컬럼 확인
    time_columns = ['detectStart', 'detectEnd']
    missing_cols = [col for col in time_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"필수 시간 컬럼이 없습니다: {missing_cols}")

    print(f"   타임스탬프 컬럼: {time_columns}")

    # 타임스탬프 파싱
    print("   detectStart 파싱 중... (고속 모드)")
    df['detectStart_dt'] = df['detectStart'].apply(fast_parse_timestamp)

    print("   detectEnd 파싱 중... (고속 모드)")
    df['detectEnd_dt'] = df['detectEnd'].apply(fast_parse_timestamp)

    # NaT 처리 (결측값)
    nat_count_start = df['detectStart_dt'].isna().sum()
    nat_count_end = df['detectEnd_dt'].isna().sum()

    if nat_count_start > 0:
        print(f"    detectStart NaT: {nat_count_start:,}개 ({nat_count_start/len(df)*100:.2f}%)")
    if nat_count_end > 0:
        print(f"    detectEnd NaT: {nat_count_end:,}개 ({nat_count_end/len(df)*100:.2f}%)")

    # 주요 시간 피처 생성
    print("   시간 피처 계산 중...")

    # 지속 시간 (초)
    df['duration_seconds'] = (df['detectEnd_dt'] - df['detectStart_dt']).dt.total_seconds()
    df['duration_seconds'] = df['duration_seconds'].fillna(0)

    # 시간대별 피처 (detectStart 기준)
    df['hour'] = df['detectStart_dt'].dt.hour
    df['day_of_week'] = df['detectStart_dt'].dt.dayofweek  # 0=월요일
    df['month'] = df['detectStart_dt'].dt.month
    df['year'] = df['detectStart_dt'].dt.year

    # 결측값 처리 (시간 피처)
    time_features = ['hour', 'day_of_week', 'month', 'year']
    for feature in time_features:
        df[feature] = df[feature].fillna(0).astype(int)

    # 원본 문자열 컬럼 제거 (메모리 절약)
    df = df.drop(['detectStart', 'detectEnd'], axis=1)

    # 전체 데이터 결측값 처리
    print("   전체 결측값 처리 중...")
    df = df.fillna(0)

    # orgIDX 특별 처리
    if 'orgIDX' in df.columns:
        df['orgIDX'] = df['orgIDX'].fillna(0)

    create_time = time.time() - start_time
    print(f"시간 피처 생성 완료: {create_time:.1f}초")
    print("   생성된 피처: duration_seconds, hour, day_of_week, month, year")

    return df

def analyze_temporal_distribution(df):
    """시간적 분포 분석"""
    print("\n시간적 분포 분석")
    print("=" * 50)

    # 유효한 타임스탬프가 있는 데이터만 분석
    valid_df = df[df['detectStart_dt'].notna()].copy()
    print(f"   유효한 시간 데이터: {len(valid_df):,}개 ({len(valid_df)/len(df)*100:.1f}%)")

    if len(valid_df) == 0:
        print("유효한 시간 데이터가 없어 분석 불가")
        return df

    # 시간 범위
    start_min = valid_df['detectStart_dt'].min()
    start_max = valid_df['detectStart_dt'].max()
    time_span = start_max - start_min

    print("\n시간 범위:")
    print(f"   시작: {start_min}")
    print(f"   종료: {start_max}")
    print(f"   기간: {time_span.days}일 ({time_span.days/365.25:.1f}년)")

    # 연도별 분포
    print("\n연도별 데이터 분포:")
    year_counts = valid_df['year'].value_counts().sort_index()
    for year, count in year_counts.items():
        percentage = count / len(valid_df) * 100
        print(f"   {year}년: {count:,}개 ({percentage:.1f}%)")

    # 연도별 정탐/오탐 분포
    print("\n연도별 정탐/오탐 분포:")
    for year in sorted(year_counts.index):
        year_data = valid_df[valid_df['year'] == year]
        if len(year_data) > 0:
            # target 컬럼 사용 (1=정탐, 0=오탐)
            if 'target' in year_data.columns:
                attack_dist = year_data['target'].value_counts().sort_index()
                total = len(year_data)

                attack_count = attack_dist.get(0, 0)  # 오탐
                normal_count = attack_dist.get(1, 0)  # 정탐

                normal_pct = normal_count / total * 100
                attack_pct = attack_count / total * 100

                print(f"   {year}년: 정탐 {normal_pct:.2f}%, 오탐 {attack_pct:.2f}% (총 {total:,}개)")
            else:
                print(f"   {year}년: target 컬럼 없음 (총 {len(year_data):,}개)")

    return valid_df

def chronological_split_6_2_2(df):
    """시간 순서대로 6:2:2 분할"""
    print("\n순수 시계열 6:2:2 분할")
    print("=" * 50)

    # 시간 순서로 정렬 (NaT는 마지막으로)
    print("   시간 순서 정렬 중...")
    df_sorted = df.sort_values('detectStart_dt', na_position='last')

    # 6:2:2 분할점 계산
    total_size = len(df_sorted)
    train_size = int(total_size * 0.6)
    val_size = int(total_size * 0.2)
    test_size = total_size - train_size - val_size

    print(f"   총 데이터: {total_size:,}개")
    print(f"   학습: {train_size:,}개 (60.0%)")
    print(f"   검증: {val_size:,}개 (20.0%)")
    print(f"   테스트: {test_size:,}개 ({test_size/total_size*100:.1f}%)")

    # 데이터 분할
    train_data = df_sorted[:train_size].copy()
    val_data = df_sorted[train_size:train_size+val_size].copy()
    test_data = df_sorted[train_size+val_size:].copy()

    # 분할 결과 검증
    print("\n분할 완료:")
    print(f"   학습 데이터: {len(train_data):,}개")
    print(f"   검증 데이터: {len(val_data):,}개")
    print(f"   테스트 데이터: {len(test_data):,}개")
    print(f"   총합: {len(train_data) + len(val_data) + len(test_data):,}개")

    return train_data, val_data, test_data

def analyze_split_distributions(train_data, val_data, test_data):
    """분할된 데이터의 분포 분석"""
    print("\n분할 데이터 분포 분석")
    print("=" * 50)

    datasets = {
        '학습': train_data,
        '검증': val_data,
        '테스트': test_data
    }

    for name, data in datasets.items():
        print(f"\n{name} 데이터 분석:")

        # 기본 정보
        print(f"   크기: {len(data):,}개")

        # 시간 범위 (유효한 데이터만)
        valid_data = data[data['detectStart_dt'].notna()]
        if len(valid_data) > 0:
            time_min = valid_data['detectStart_dt'].min()
            time_max = valid_data['detectStart_dt'].max()
            print(f"   시간 범위: {time_min} ~ {time_max}")

        # 정탐/오탐 분포
        if 'target' in data.columns:
            result_dist = data['target'].value_counts().sort_index()
            total = len(data)

            for result, count in result_dist.items():
                label = "오탐" if result == 0 else "정탐" if result == 1 else f"기타({result})"
                percentage = count / total * 100
                print(f"   {label}: {count:,}개 ({percentage:.2f}%)")

def save_split_datasets(train_data, val_data, test_data):
    """분할된 데이터셋 저장"""
    print("\n분할 데이터셋 저장")
    print("=" * 50)

    # 저장용 데이터 준비 (시간 분석용 컬럼 제거)
    analysis_cols_to_remove = ['detectStart_dt', 'detectEnd_dt', 'year']

    def prepare_for_save(data):
        """저장용 데이터 준비 (분석용 컬럼 제거)"""
        cols_to_drop = [col for col in analysis_cols_to_remove if col in data.columns]
        if cols_to_drop:
            return data.drop(cols_to_drop, axis=1).copy()
        return data.copy()

    datasets = {
        'train_chronological.parquet': prepare_for_save(train_data),
        'val_chronological.parquet': prepare_for_save(val_data),
        'test_chronological.parquet': prepare_for_save(test_data)
    }

    total_size_gb = 0

    for filename, data in datasets.items():
        filepath = os.path.join(OUTPUT_DIR, filename)

        print(f"   {filename} 저장 중...")
        start_time = time.time()

        data.to_parquet(filepath, compression='snappy', index=False)

        save_time = time.time() - start_time
        file_size_gb = os.path.getsize(filepath) / 1024**3
        total_size_gb += file_size_gb

        print(f"     완료: {len(data):,}행, {file_size_gb:.2f}GB, {save_time:.1f}초")

    print("\n모든 데이터셋 저장 완료:")
    print(f"   총 크기: {total_size_gb:.2f}GB")
    print(f"   위치: {OUTPUT_DIR}/")

def save_split_metadata(train_data, val_data, test_data):
    """분할 메타데이터 저장"""
    print("\n분할 메타데이터 저장")

    metadata = {
        'split_method': 'chronological',
        'split_ratio': [0.6, 0.2, 0.2],
        'total_samples': len(train_data) + len(val_data) + len(test_data),
        'train_samples': len(train_data),
        'val_samples': len(val_data),
        'test_samples': len(test_data),
        'timestamp': pd.Timestamp.now().isoformat(),
        'time_feature_columns': ['detectStart_dt', 'duration_seconds', 'hour', 'day_of_week', 'month', 'year']
    }

    # JSON 저장
    import json
    metadata_path = os.path.join(OUTPUT_DIR, 'split_metadata.json')
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)

    print(f"   메타데이터 저장: {metadata_path}")

def main():
    """메인 실행 함수"""
    print("순수 시계열 데이터 분할 시작")
    print("=" * 60)

    total_start_time = time.time()

    try:
        # 0. 출력 디렉토리 설정
        setup_output_directory()

        # 1. 청크별 데이터 로드 및 시간 피처 생성 (메모리 효율적)
        df = load_and_process_chunked(chunk_size=2000000)

        # 2. 시간적 분포 분석
        df_analyzed = analyze_temporal_distribution(df)

        # 4. 시계열 기반 6:2:2 분할
        train_data, val_data, test_data = chronological_split_6_2_2(df)

        # 5. 분할 결과 분석
        analyze_split_distributions(train_data, val_data, test_data)

        # 6. 분할 데이터셋 저장
        save_split_datasets(train_data, val_data, test_data)

        # 7. 메타데이터 저장
        save_split_metadata(train_data, val_data, test_data)

        total_time = time.time() - total_start_time
        print("\n순수 시계열 분할 완료!")
        print(f"   총 소요 시간: {total_time:.1f}초 ({total_time/60:.1f}분)")
        print(f"   출력 디렉토리: {OUTPUT_DIR}/")
        print("   다음 단계: 03_preprocess.py")

    except Exception as e:
        print(f"오류 발생: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()