"""
02. 분할 결과 시각화

- 연도-월별 정탐/오탐 건수 막대그래프
- Train/Validation/Test 구간과 기간 표시
- 출력: split_figures/
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import json
from datetime import datetime
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정 (Windows)
plt.rcParams['font.family'] = 'Malgun Gothic'  # Windows 기본 한글 폰트
plt.rcParams['axes.unicode_minus'] = False

# 출력 디렉토리 설정
OUTPUT_DIR = "split_figures"

def setup_output_directory():
    """출력 디렉토리 생성"""
    Path(OUTPUT_DIR).mkdir(exist_ok=True)
    print(f"출력 디렉토리: {OUTPUT_DIR}/")

def load_split_datasets_with_exact_dates():
    """원본 데이터에서 정확한 날짜 정보와 함께 분할 데이터셋 로드"""
    print("정확한 날짜 정보를 포함한 분할 데이터셋 로드 중...")

    # 원본 데이터에서 시간 정보 로드
    print("   원본 데이터에서 시간 정보 추출 중...")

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

    # 원본 데이터에서 필요한 컬럼만 로드
    print("   training_set.parquet에서 시간 및 타겟 정보 로드...")
    original_df = pd.read_parquet('training_set.parquet', columns=['detectStart', 'analyResult'])

    # 시간 파싱 (정확한 날짜/시간)
    original_df['detectStart_dt'] = original_df['detectStart'].apply(fast_parse_timestamp)
    original_df['year'] = original_df['detectStart_dt'].dt.year
    original_df['month'] = original_df['detectStart_dt'].dt.month
    original_df['day'] = original_df['detectStart_dt'].dt.day
    original_df['year_month'] = original_df['year'].astype(str) + '-' + original_df['month'].astype(str).str.zfill(2)

    # 타겟 변환 (1=정탐, 2=오탐 → 1=정탐, 0=오탐)
    original_df['target'] = (original_df['analyResult'] == 1).astype(int)

    # 시간 순서로 정렬
    original_df = original_df.sort_values('detectStart_dt').reset_index(drop=True)

    # 메타데이터 로드
    data_dir = "data_split"
    metadata_path = os.path.join(data_dir, "split_metadata.json")
    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)

    print(f"   총 샘플: {metadata['total_samples']:,}개")
    print(f"   분할 비율: {metadata['split_ratio']}")

    # 6:2:2 분할점 계산
    total_size = len(original_df)
    train_size = int(total_size * 0.6)
    val_size = int(total_size * 0.2)

    # 데이터 분할 (원본과 동일한 방식)
    train_df = original_df[:train_size][['detectStart_dt', 'year', 'month', 'day', 'year_month', 'target']].copy()
    val_df = original_df[train_size:train_size+val_size][['detectStart_dt', 'year', 'month', 'day', 'year_month', 'target']].copy()
    test_df = original_df[train_size+val_size:][['detectStart_dt', 'year', 'month', 'day', 'year_month', 'target']].copy()

    datasets = {'train': train_df, 'val': val_df, 'test': test_df}

    # 정확한 분할 날짜 정보 추출
    split_info = {}
    for name, df in datasets.items():
        if len(df) > 0:
            start_time = df['detectStart_dt'].min()
            end_time = df['detectStart_dt'].max()
            split_info[name] = {
                'start': start_time,
                'end': end_time,
                'start_str': start_time.strftime('%Y-%m-%d'),
                'end_str': end_time.strftime('%Y-%m-%d'),
                'count': len(df)
            }
            print(f"     {name}: {len(df):,}개 ({split_info[name]['start_str']} ~ {split_info[name]['end_str']})")

    # 메모리 정리
    del original_df

    return datasets, metadata, split_info

def analyze_monthly_distribution(datasets):
    """연도-월별 분포 분석"""
    print("\n연도-월별 분포 분석")
    print("=" * 50)

    monthly_stats = {}

    for dataset_name, df in datasets.items():
        print(f"\n{dataset_name.upper()} 데이터셋:")

        # 연도-월별 집계
        monthly_counts = df.groupby(['year_month', 'target']).size().unstack(fill_value=0)
        monthly_counts.columns = ['오탐(0)', '정탐(1)']

        # 비율 계산
        monthly_counts['총계'] = monthly_counts.sum(axis=1)
        monthly_counts['정탐비율'] = monthly_counts['정탐(1)'] / monthly_counts['총계'] * 100
        monthly_counts['오탐비율'] = monthly_counts['오탐(0)'] / monthly_counts['총계'] * 100

        monthly_stats[dataset_name] = monthly_counts

        # 월별 결과 출력
        for year_month in sorted(monthly_counts.index):
            row = monthly_counts.loc[year_month]
            print(f"   {year_month}: 정탐 {row['정탐(1)']:,}개({row['정탐비율']:.1f}%), "
                  f"오탐 {row['오탐(0)']:,}개({row['오탐비율']:.1f}%), 총 {row['총계']:,}개")

    return monthly_stats

def create_monthly_bar_chart(monthly_stats, split_info):
    """연도-월별 정탐/오탐 막대그래프 생성 (정확한 날짜 기반 구간 표시)"""
    print("\n연도-월별 막대그래프 생성 중 (정확한 날짜 기반)...")

    # 2017-01부터 2018-12까지 모든 월 생성
    all_year_months = []
    for year in [2017, 2018]:
        for month in range(1, 13):
            all_year_months.append(f"{year}-{month:02d}")

    # 전체 월별 데이터 합계 계산
    monthly_totals = {}
    for year_month in all_year_months:
        normal_count = 0
        attack_count = 0
        for dataset_name, stats in monthly_stats.items():
            if year_month in stats.index:
                normal_count += stats.loc[year_month, '정탐(1)']
                attack_count += stats.loc[year_month, '오탐(0)']

        total = normal_count + attack_count
        monthly_totals[year_month] = {
            'normal': normal_count,
            'attack': attack_count,
            'total': total
        }

    # 정확한 날짜 기반으로 월별 구간 계산
    def calculate_month_position(date_str, year_month):
        """특정 날짜가 해당 월의 몇 % 지점인지 계산"""
        try:
            date = pd.Timestamp(date_str)
            year, month = int(year_month[:4]), int(year_month[5:7])

            # 해당 월의 첫날과 마지막날
            month_start = pd.Timestamp(year=year, month=month, day=1)
            if month == 12:
                month_end = pd.Timestamp(year=year+1, month=1, day=1) - pd.Timedelta(days=1)
            else:
                month_end = pd.Timestamp(year=year, month=month+1, day=1) - pd.Timedelta(days=1)

            # 해당 월 내에서의 비율 계산 (0.0 ~ 1.0)
            if date < month_start:
                return 0.0
            elif date > month_end:
                return 1.0
            else:
                total_days = (month_end - month_start).days + 1
                elapsed_days = (date - month_start).days
                return elapsed_days / total_days
        except:
            return 0.0

    # 그래프 생성
    fig, ax1 = plt.subplots(1, 1, figsize=(20, 10))

    # 데이터 준비
    year_months = list(monthly_totals.keys())
    normal_counts = [monthly_totals[ym]['normal'] for ym in year_months]
    attack_counts = [monthly_totals[ym]['attack'] for ym in year_months]

    width = 0.35
    x = np.arange(len(year_months))

    # 막대그래프 생성
    bars1 = ax1.bar(x - width/2, normal_counts, width,
                    label='True Positive (정탐)', color='#2ca02c', alpha=0.8)
    bars2 = ax1.bar(x + width/2, attack_counts, width,
                    label='False Positive (오탐)', color='#d62728', alpha=0.8)

    # 기본 설정 (폰트 사이즈 2배)
    ax1.set_xlabel('연도-월', fontsize=20)
    ax1.set_ylabel('건수', fontsize=20)
    ax1.set_title('연도-월별 정탐/오탐 분포 (2017-2018)\n'
                  'Train/Validation/Test 구간 표시', fontsize=24, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(x)
    ax1.set_xticklabels([ym.replace('-', '\n') for ym in year_months], rotation=0, fontsize=18)
    ax1.tick_params(axis='y', labelsize=18)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v / 1e6:.1f}M'))

    # 좌우 여백 제거
    ax1.set_xlim(-0.5, len(year_months) - 0.5)
    ax1.margins(x=0)

    # 연도 구분선 추가
    year_boundary = 11.5  # 2017년 12월과 2018년 1월 사이
    ax1.axvline(x=year_boundary, color='black', linestyle='--', alpha=0.5, linewidth=1)
    ax1.text(5.5, ax1.get_ylim()[1] * 0.95, '2017년', ha='center', fontsize=24, fontweight='bold')
    ax1.text(17.5, ax1.get_ylim()[1] * 0.95, '2018년', ha='center', fontsize=24, fontweight='bold')

    labels = {'train': 'Training', 'val': 'Validation', 'test': 'Test'}

    # 각 데이터셋별 정확한 구간 계산
    dataset_segments = {}

    for dataset_name, info in split_info.items():
        start_date = info['start_str']
        end_date = info['end_str']

        # 시작월과 끝월 찾기
        start_year_month = start_date[:7]  # YYYY-MM
        end_year_month = end_date[:7]      # YYYY-MM

        segments = []

        # 시작월부터 끝월까지 모든 월 처리
        current_date = pd.Timestamp(start_date)
        end_datetime = pd.Timestamp(end_date)

        while current_date <= end_datetime:
            year_month = f"{current_date.year}-{current_date.month:02d}"

            if year_month in year_months:
                month_idx = year_months.index(year_month)

                # 해당 월에서의 시작/끝 비율 계산
                if year_month == start_year_month and year_month == end_year_month:
                    # 시작월과 끝월이 같은 경우
                    start_pos = calculate_month_position(start_date, year_month)
                    end_pos = calculate_month_position(end_date, year_month)
                elif year_month == start_year_month:
                    # 시작월
                    start_pos = calculate_month_position(start_date, year_month)
                    end_pos = 1.0
                elif year_month == end_year_month:
                    # 끝월
                    start_pos = 0.0
                    end_pos = calculate_month_position(end_date, year_month)
                else:
                    # 중간월 (전체)
                    start_pos = 0.0
                    end_pos = 1.0

                segments.append({
                    'month_idx': month_idx,
                    'year_month': year_month,
                    'start_pos': start_pos,
                    'end_pos': end_pos
                })

            # 다음 월로 이동
            if current_date.month == 12:
                current_date = pd.Timestamp(year=current_date.year + 1, month=1, day=1)
            else:
                current_date = pd.Timestamp(year=current_date.year, month=current_date.month + 1, day=1)

        dataset_segments[dataset_name] = segments

    # 구간 음영 표시 (정확한 날짜 기준) + 기간은 하단 범례로 분리해 눈금 라벨과 겹치지 않게 함
    span_colors = {'train': '#1f77b4', 'val': '#ff7f0e', 'test': '#9467bd'}
    span_handles = []
    for dataset_name, segments in dataset_segments.items():
        if not segments:
            continue
        first_segment = segments[0]
        last_segment = segments[-1]
        overall_start = first_segment['month_idx'] - 0.5 + first_segment['start_pos']
        overall_end = last_segment['month_idx'] - 0.5 + last_segment['end_pos']
        span = ax1.axvspan(overall_start, overall_end, color=span_colors[dataset_name],
                           alpha=0.16, zorder=0, linewidth=0,
                           label=f"{labels[dataset_name]} ({split_info[dataset_name]['start_str']}"
                                 f" ~ {split_info[dataset_name]['end_str']})")
        span_handles.append(span)
        if dataset_name != 'test':
            ax1.axvline(x=overall_end, color=span_colors[dataset_name], linestyle=':',
                        alpha=0.6, linewidth=1.5)

    bar_legend = ax1.legend(handles=[bars1, bars2], fontsize=20, loc='upper left')
    ax1.add_artist(bar_legend)
    ax1.legend(handles=span_handles, fontsize=18, loc='upper center',
               bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)

    # 값 표시
    for i, bar in enumerate(bars1):
        height = bar.get_height()
        if height > 0:
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height/1000)}K' if height >= 1000 else f'{int(height)}',
                    ha='center', va='bottom', fontsize=14)

    for i, bar in enumerate(bars2):
        height = bar.get_height()
        if height > 0:
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height/1000)}K' if height >= 1000 else f'{int(height)}',
                    ha='center', va='bottom', fontsize=14)

    plt.tight_layout()

    # 저장
    chart_path = os.path.join(OUTPUT_DIR, 'monthly_distribution_with_splits.png')
    plt.savefig(chart_path, dpi=300, bbox_inches='tight')
    print(f"   연도-월별 막대그래프 저장: {chart_path}")
    plt.close()

    return chart_path, split_info

def create_quarterly_charts(monthly_stats, split_info):
    """분기별 차트 생성 (A1 포스터 최적화)"""
    print("\n분기별 차트 생성 중 (A1 포스터 최적화)...")

    # 분기 정의
    quarters = [
        ('2017 Q1', ['2017-01', '2017-02', '2017-03']),
        ('2017 Q2', ['2017-04', '2017-05', '2017-06']),
        ('2017 Q3', ['2017-07', '2017-08', '2017-09']),
        ('2017 Q4', ['2017-10', '2017-11', '2017-12']),
        ('2018 Q1', ['2018-01', '2018-02', '2018-03']),
        ('2018 Q2', ['2018-04', '2018-05', '2018-06']),
        ('2018 Q3', ['2018-07', '2018-08', '2018-09']),
        ('2018 Q4', ['2018-10', '2018-11', '2018-12'])
    ]

    # A1 크기 최적화 (84.1 x 59.4 cm, 300 DPI)
    fig = plt.figure(figsize=(33, 23))  # A1 크기에 맞춤
    fig.suptitle('네트워크 보안 데이터셋 월별 분포 및 시계열 분할 구간\n(2017-2018, 총 25.4M 샘플)',
                 fontsize=40, fontweight='bold', y=0.95)

    # 2x4 그리드 설정
    for i, (quarter_name, months) in enumerate(quarters):
        ax = fig.add_subplot(2, 4, i+1)

        # 해당 분기의 월별 데이터 집계
        quarter_data = {}
        for month in months:
            normal_count = 0
            attack_count = 0
            for dataset_name, stats in monthly_stats.items():
                if month in stats.index:
                    normal_count += stats.loc[month, '정탐(1)']
                    attack_count += stats.loc[month, '오탐(0)']
            quarter_data[month] = {'normal': normal_count, 'attack': attack_count}

        # 월 라벨 (짧게)
        month_labels = [month.split('-')[1] + '월' for month in months]
        x_pos = np.arange(len(months))
        width = 0.35

        # 데이터 준비
        normal_counts = [quarter_data[month]['normal'] for month in months]
        attack_counts = [quarter_data[month]['attack'] for month in months]

        # 막대그래프 그리기
        bars1 = ax.bar(x_pos - width/2, normal_counts, width,
                      label='True Positive (정탐)', color='#2E86AB', alpha=0.8)
        bars2 = ax.bar(x_pos + width/2, attack_counts, width,
                      label='False Positive (오탐)', color='#F24236', alpha=0.8)

        # 축 설정
        ax.set_title(quarter_name, fontsize=32, fontweight='bold', pad=20)
        ax.set_xlabel('월', fontsize=24, fontweight='bold')
        ax.set_ylabel('샘플 수', fontsize=24, fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(month_labels, fontsize=28)

        # 좌우 여백 제거
        ax.set_xlim(-0.5, len(months) - 0.5)
        ax.margins(x=0)

        # Y축 레이블을 K/M 단위로 표시
        max_val = max(max(normal_counts), max(attack_counts))
        if max_val >= 1000000:
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1000000:.1f}M'))
        else:
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1000:.0f}K'))

        ax.tick_params(axis='y', labelsize=24)
        ax.grid(True, alpha=0.3)

        # 각 막대 위에 값 표시 (간소화)
        for bar in bars1:
            height = bar.get_height()
            if height > 0:
                if height >= 1000000:
                    label = f'{height/1000000:.1f}M'
                else:
                    label = f'{height/1000:.0f}K'
                ax.text(bar.get_x() + bar.get_width()/2., height + max_val*0.01,
                       label, ha='center', va='bottom', fontsize=20, fontweight='bold')

        for bar in bars2:
            height = bar.get_height()
            if height > 0:
                if height >= 1000000:
                    label = f'{height/1000000:.1f}M'
                else:
                    label = f'{height/1000:.0f}K'
                ax.text(bar.get_x() + bar.get_width()/2., height + max_val*0.01,
                       label, ha='center', va='bottom', fontsize=20, fontweight='bold')

        # 분할 구간 표시 (해당하는 분기에만)
        quarter_start_year = int(quarter_name[:4])
        quarter_num = int(quarter_name[-1])
        quarter_start_month = (quarter_num - 1) * 3 + 1
        quarter_end_month = quarter_num * 3

        # 해당 분기와 겹치는 분할 구간 찾기
        for split_name, info in split_info.items():
            start_date = info['start']
            end_date = info['end']

            # 해당 분기와 겹치는지 확인
            quarter_start = pd.Timestamp(quarter_start_year, quarter_start_month, 1)
            if quarter_end_month == 12:
                quarter_end = pd.Timestamp(quarter_start_year + 1, 1, 1) - pd.Timedelta(days=1)
            else:
                quarter_end = pd.Timestamp(quarter_start_year, quarter_end_month + 1, 1) - pd.Timedelta(days=1)

            # 겹치는 구간이 있으면 표시
            if start_date <= quarter_end and end_date >= quarter_start:
                colors = {'train': '#4CAF50', 'val': '#FF9800', 'test': '#9C27B0'}
                y_bottom = ax.get_ylim()[0]

                # 분기 내에서 해당 구간의 시작/끝 월 위치 계산
                overlap_start = max(start_date, quarter_start)
                overlap_end = min(end_date, quarter_end)

                # 월 인덱스로 변환
                start_month_idx = (overlap_start.month - quarter_start_month) if overlap_start.year == quarter_start_year else 0
                end_month_idx = (overlap_end.month - quarter_start_month) if overlap_end.year == quarter_start_year else 2

                start_month_idx = max(0, min(2, start_month_idx))
                end_month_idx = max(0, min(2, end_month_idx))

                if start_month_idx <= end_month_idx:
                    bracket_width = end_month_idx - start_month_idx + 0.8
                    bracket_center = (start_month_idx + end_month_idx) / 2

                    # 구간 표시
                    bracket_height = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.08
                    bracket_y = y_bottom - bracket_height * 0.5

                    # ㄷ자 모양 브라켓
                    ax.plot([bracket_center - bracket_width/2, bracket_center - bracket_width/2,
                            bracket_center + bracket_width/2, bracket_center + bracket_width/2],
                           [bracket_y, bracket_y + bracket_height*0.3, bracket_y + bracket_height*0.3, bracket_y],
                           color=colors[split_name], linewidth=3, solid_capstyle='butt')

                    # 라벨
                    labels = {'train': 'Training', 'val': 'Validation', 'test': 'Test'}
                    ax.text(bracket_center, bracket_y - bracket_height*0.3, labels[split_name],
                           ha='center', va='top', fontsize=24, fontweight='bold',
                           color=colors[split_name])

        # 범례 (첫 번째 차트에만)
        if i == 0:
            ax.legend(loc='upper right', fontsize=28, framealpha=0.9)

    plt.tight_layout()
    plt.subplots_adjust(top=0.9, hspace=0.3, wspace=0.3)

    # 저장
    quarterly_path = os.path.join(OUTPUT_DIR, "chronological_quarterly_chart.png")
    plt.savefig(quarterly_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"   분기별 차트 저장: {quarterly_path}")

    return quarterly_path

def create_large_monthly_chart(monthly_stats, split_info):
    """A1 포스터 최적화된 대형 월별 차트 생성"""
    print("\nA1 포스터 최적화 월별 차트 생성 중...")

    # 2017-01부터 2018-12까지 모든 월 생성
    all_year_months = []
    for year in [2017, 2018]:
        for month in range(1, 13):
            all_year_months.append(f"{year}-{month:02d}")

    # 전체 월별 데이터 합계 계산
    monthly_totals = {}
    for year_month in all_year_months:
        normal_count = 0
        attack_count = 0
        for dataset_name, stats in monthly_stats.items():
            if year_month in stats.index:
                normal_count += stats.loc[year_month, '정탐(1)']
                attack_count += stats.loc[year_month, '오탐(0)']

        total = normal_count + attack_count
        monthly_totals[year_month] = {
            'normal': normal_count,
            'attack': attack_count,
            'total': total
        }

    # A1 크기 최적화 (더 큰 사이즈)
    fig, ax = plt.subplots(figsize=(40, 20))  # 더 큰 크기

    # 데이터 준비
    months = all_year_months
    month_labels = [f"{m[:4]}\n{m[5:7]}월" for m in months]  # 연도와 월 분리 표시
    x_pos = np.arange(len(months))
    width = 0.35

    normal_counts = [monthly_totals[month]['normal'] for month in months]
    attack_counts = [monthly_totals[month]['attack'] for month in months]

    # 막대그래프 그리기
    bars1 = ax.bar(x_pos - width/2, normal_counts, width,
                  label='True Positive (정탐)', color='#2E86AB', alpha=0.8)
    bars2 = ax.bar(x_pos + width/2, attack_counts, width,
                  label='False Positive (오탐)', color='#F24236', alpha=0.8)

    # 제목과 축 설정 (대형 폰트)
    ax.set_title('네트워크 보안 데이터셋 월별 분포 및 시계열 분할 구간\n(2017-2018, 총 25.4M 샘플)',
                fontsize=48, fontweight='bold', pad=40)
    ax.set_xlabel('년도-월', fontsize=32, fontweight='bold')
    ax.set_ylabel('샘플 수', fontsize=32, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(month_labels, fontsize=32, rotation=0)

    # 좌우 여백 제거
    ax.set_xlim(-0.5, len(months) - 0.5)
    ax.margins(x=0)

    # Y축 레이블을 K/M 단위로 표시 (대형 폰트)
    max_val = max(max(normal_counts), max(attack_counts))
    if max_val >= 1000000:
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1000000:.1f}M'))
    else:
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1000:.0f}K'))

    ax.tick_params(axis='y', labelsize=36)
    ax.grid(True, alpha=0.3, linewidth=0.8)

    # 각 막대 위에 값 표시 (대형 폰트)
    for bar in bars1:
        height = bar.get_height()
        if height > 0:
            if height >= 1000000:
                label = f'{height/1000000:.1f}M'
            else:
                label = f'{height/1000:.0f}K'
            ax.text(bar.get_x() + bar.get_width()/2., height + max_val*0.01,
                   label, ha='center', va='bottom', fontsize=28, fontweight='bold')

    for bar in bars2:
        height = bar.get_height()
        if height > 0:
            if height >= 1000000:
                label = f'{height/1000000:.1f}M'
            else:
                label = f'{height/1000:.0f}K'
            ax.text(bar.get_x() + bar.get_width()/2., height + max_val*0.01,
                   label, ha='center', va='bottom', fontsize=28, fontweight='bold')

    # 범례 (대형 폰트)
    ax.legend(loc='upper left', fontsize=40, framealpha=0.9)

    # 정확한 날짜 기반 분할 구간 표시 (대형 사이즈)
    colors = {'train': '#4CAF50', 'val': '#FF9800', 'test': '#9C27B0'}
    labels = {'train': 'Training', 'val': 'Validation', 'test': 'Test'}

    y_bottom = ax.get_ylim()[0]
    bracket_height = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.06

    for i, (split_name, info) in enumerate(split_info.items()):
        start_date = info['start']
        end_date = info['end']

        # 시작/끝 월 찾기
        start_month_idx = None
        end_month_idx = None

        for j, month in enumerate(months):
            month_year = int(month[:4])
            month_num = int(month[5:7])
            month_start = pd.Timestamp(year=month_year, month=month_num, day=1)

            if month_num == 12:
                month_end = pd.Timestamp(year=month_year+1, month=1, day=1) - pd.Timedelta(days=1)
            else:
                month_end = pd.Timestamp(year=month_year, month=month_num+1, day=1) - pd.Timedelta(days=1)

            # 해당 월과 겹치는지 확인
            if start_date <= month_end and end_date >= month_start:
                if start_month_idx is None:
                    start_month_idx = j
                end_month_idx = j

        if start_month_idx is not None and end_month_idx is not None:
            # 브라켓 그리기
            bracket_center = (start_month_idx + end_month_idx) / 2
            bracket_width = end_month_idx - start_month_idx + 0.8
            bracket_y = y_bottom - bracket_height * (1.5 + i * 0.8)

            # ㄷ자 모양 브라켓 (굵게)
            ax.plot([bracket_center - bracket_width/2, bracket_center - bracket_width/2,
                    bracket_center + bracket_width/2, bracket_center + bracket_width/2],
                   [bracket_y, bracket_y + bracket_height*0.4, bracket_y + bracket_height*0.4, bracket_y],
                   color=colors[split_name], linewidth=6, solid_capstyle='butt')

            # 라벨 (대형 폰트)
            ax.text(bracket_center, bracket_y - bracket_height*0.3,
                   f"{labels[split_name]}\n({info['start_str']} ~ {info['end_str']})",
                   ha='center', va='top', fontsize=32, fontweight='bold',
                   color=colors[split_name])

    plt.tight_layout()

    # 저장 (고해상도)
    large_chart_path = os.path.join(OUTPUT_DIR, "chronological_large_monthly_chart.png")
    plt.savefig(large_chart_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"   대형 월별 차트 저장: {large_chart_path}")

    return large_chart_path

def create_quarterly_aggregated_chart(monthly_stats, split_info):
    """정확히 분할된 데이터 기반 연속 분포 곡선 그래프 생성 (1% 단위 구간별)"""
    print("\n정확히 분할된 데이터 기반 연속 분포 곡선 그래프 생성 중...")

    # 정확히 분할된 데이터 로드
    print("   분할된 데이터 파일 로드 중...")

    datasets = {
        'train': pd.read_parquet('data_split/train_chronological.parquet', columns=['target']),
        'val': pd.read_parquet('data_split/val_chronological.parquet', columns=['target']),
        'test': pd.read_parquet('data_split/test_chronological.parquet', columns=['target'])
    }

    print(f"   Train: {len(datasets['train']):,}개")
    print(f"   Val: {len(datasets['val']):,}개")
    print(f"   Test: {len(datasets['test']):,}개")

    # 1% 단위로 세분화 (100개 구간)
    x_percentiles = []
    normal_counts = []
    attack_counts = []

    print("   1% 단위 구간별 정확한 분포 계산 중...")

    # Train 구간 (0%-60%): 60개 세그먼트
    train_df = datasets['train']
    train_segment_size = len(train_df) // 60

    for i in range(60):
        start_idx = i * train_segment_size
        if i == 59:  # 마지막 Train 세그먼트
            end_idx = len(train_df)
        else:
            end_idx = (i + 1) * train_segment_size

        segment_data = train_df.iloc[start_idx:end_idx]
        normal_count = (segment_data['target'] == 1).sum()
        attack_count = (segment_data['target'] == 0).sum()

        x_percentiles.append(i + 0.5)
        normal_counts.append(normal_count)
        attack_counts.append(attack_count)

    # Validation 구간 (60%-80%): 20개 세그먼트
    val_df = datasets['val']
    val_segment_size = len(val_df) // 20

    for i in range(20):
        start_idx = i * val_segment_size
        if i == 19:  # 마지막 Val 세그먼트
            end_idx = len(val_df)
        else:
            end_idx = (i + 1) * val_segment_size

        segment_data = val_df.iloc[start_idx:end_idx]
        normal_count = (segment_data['target'] == 1).sum()
        attack_count = (segment_data['target'] == 0).sum()

        x_percentiles.append(60 + i + 0.5)
        normal_counts.append(normal_count)
        attack_counts.append(attack_count)

    # Test 구간 (80%-100%): 20개 세그먼트
    test_df = datasets['test']
    test_segment_size = len(test_df) // 20

    for i in range(20):
        start_idx = i * test_segment_size
        if i == 19:  # 마지막 Test 세그먼트
            end_idx = len(test_df)
        else:
            end_idx = (i + 1) * test_segment_size

        segment_data = test_df.iloc[start_idx:end_idx]
        normal_count = (segment_data['target'] == 1).sum()
        attack_count = (segment_data['target'] == 0).sum()

        x_percentiles.append(80 + i + 0.5)
        normal_counts.append(normal_count)
        attack_counts.append(attack_count)

    print("   정확한 1% 단위 분할 완료: 100개 구간")

    # A1 포스터 최적화 면적 그래프 생성
    fig, ax = plt.subplots(figsize=(24, 12))

    # 실제 데이터 기반 면적 그래프 그리기
    ax.fill_between(x_percentiles, 0, normal_counts,
                   label='True Positive (정탐)', color='#F24236', alpha=0.7)
    ax.fill_between(x_percentiles, 0, attack_counts,
                   label='False Positive (오탐)', color='#2E86AB', alpha=0.7)

    # 경계선 추가
    ax.plot(x_percentiles, normal_counts, color='#d63031', linewidth=2)
    ax.plot(x_percentiles, attack_counts, color='#1a5f7a', linewidth=2)

    # 최대값 계산
    max_y = max(max(normal_counts), max(attack_counts))

    # 메모리 정리
    del datasets

    # Train/Validation/Test 구간 구분선 추가 (정확한 데이터 비율 기준)
    train_boundary = 60.0  # 60% 지점
    val_boundary = 80.0    # 80% 지점

    # 구분선 그리기
    ax.axvline(x=train_boundary, color='black', linestyle='--', linewidth=2, alpha=0.8)
    ax.axvline(x=val_boundary, color='black', linestyle='--', linewidth=2, alpha=0.8)

    # 구간 라벨 추가 (Training 라벨 높이 낮춤)
    ax.text(30, max_y * 0.75, 'Training (60%)', ha='center', va='top', fontsize=32,
            fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgray', alpha=0.7))
    ax.text(70, max_y * 0.95, 'Validation (20%)', ha='center', va='top', fontsize=32,
            fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgreen', alpha=0.7))
    ax.text(90, max_y * 0.95, 'Test (20%)', ha='center', va='top', fontsize=32,
            fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", facecolor='lightcoral', alpha=0.7))

    # 분할 지점에 정확한 날짜 표시
    ax.text(train_boundary, max_y * 0.05, '2018-09-07\n15:58:22', ha='center', va='bottom',
            fontsize=24, fontweight='bold', rotation=90,
            bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.8))
    ax.text(val_boundary, max_y * 0.05, '2018-10-29\n06:07:22', ha='center', va='bottom',
            fontsize=24, fontweight='bold', rotation=90,
            bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.8))

    # 제목과 축 설정 (대형 폰트)
    ax.set_title('네트워크 보안 데이터셋 월별 분포 및 시계열 분할 구간\n(2017-2018, 총 25.4M 샘플)',
                fontsize=40, fontweight='bold', pad=30)
    ax.set_xlabel('누적 데이터 비율 (%)', fontsize=28, fontweight='bold')
    ax.set_ylabel('샘플 수', fontsize=28, fontweight='bold')

    # X축 설정 (데이터 비율 기준) - 완전한 좌우 여백 제거
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xticklabels(['0%', '20%', '40%', '60%\n(Train|Val)', '80%\n(Val|Test)', '100%'], fontsize=28)

    # Y축 레이블을 K 단위로 표시 (전체 스케일 사용)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1000:.0f}K'))
    ax.tick_params(axis='y', labelsize=28)
    ax.grid(True, alpha=0.3, linewidth=0.8)

    # 좌우 여백 완전 제거
    ax.margins(x=0)
    ax.set_xlim(0, 100)  # 0%부터 100%까지 표시

    # 주요 지점에 값 표시 (실제 데이터 기반)
    highlight_indices = [19, 49, 74, 89]  # 20%, 50%, 75%, 90% 지점에 해당하는 인덱스
    for idx in highlight_indices:
        if idx < len(normal_counts):
            x_point = x_percentiles[idx]
            normal_val = normal_counts[idx]
            attack_val = attack_counts[idx]

            # 정탐 값 표시
            if normal_val >= 1000:
                normal_label = f'{normal_val/1000:.0f}K'
                ax.text(x_point, normal_val + max_y*0.02,
                       normal_label, ha='center', va='bottom', fontsize=20, fontweight='bold',
                       color='#d63031')
            elif normal_val > 0:
                ax.text(x_point, normal_val + max_y*0.02,
                       f'{normal_val}', ha='center', va='bottom', fontsize=20, fontweight='bold',
                       color='#d63031')

            # 오탐 값 표시
            if attack_val >= 1000:
                attack_label = f'{attack_val/1000:.0f}K'
                ax.text(x_point, attack_val + max_y*0.02,
                       attack_label, ha='center', va='bottom', fontsize=20, fontweight='bold',
                       color='#1a5f7a')
            elif attack_val > 0:
                ax.text(x_point, attack_val + max_y*0.02,
                       f'{attack_val}', ha='center', va='bottom', fontsize=20, fontweight='bold',
                       color='#1a5f7a')

    # 범례
    ax.legend(loc='upper left', fontsize=32, framealpha=0.9)

    plt.tight_layout()

    # 저장
    aggregated_path = os.path.join(OUTPUT_DIR, "chronological_quarterly_aggregated.png")
    plt.savefig(aggregated_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"   연속적인 데이터 분포 곡선 그래프 저장: {aggregated_path}")

    return aggregated_path

def save_analysis_summary(monthly_stats, split_info):
    """분석 요약 저장"""
    print("\n분석 요약 저장 중...")

    summary = []
    summary.append("=" * 50)
    summary.append("시계열 데이터 분할 시각화 결과 (정확한 날짜 기반)")
    summary.append("=" * 50)
    summary.append(f"생성일시: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    summary.append("")

    # 데이터셋별 정확한 날짜 구간 정보
    summary.append("데이터셋 분할 구간 (정확한 날짜):")
    for dataset_name in ['train', 'val', 'test']:
        if dataset_name in split_info:
            info = split_info[dataset_name]
            label = {'train': 'Training  ', 'val': 'Validation', 'test': 'Test      '}[dataset_name]
            summary.append(f"  {label}: {info['start_str']} ~ {info['end_str']} ({info['count']:,}개)")

    summary.append("")
    summary.append("구간 특징:")
    summary.append("  - 겹치는 부분 없음: 정확한 날짜/시간 기준 분할")
    summary.append("  - Training: 2017년 전체 + 2018년 9월 7일까지")
    summary.append("  - Validation: 2018년 9월 7일 ~ 10월 29일")
    summary.append("  - Test: 2018년 10월 29일 ~ 12월 31일")
    summary.append("")

    # 전체 통계
    total_samples = sum(stats['총계'].sum() for stats in monthly_stats.values())
    total_normal = sum(stats['정탐(1)'].sum() for stats in monthly_stats.values())
    total_attack = sum(stats['오탐(0)'].sum() for stats in monthly_stats.values())

    summary.append("전체 데이터 요약:")
    summary.append(f"  총 샘플: {total_samples:,}개")
    summary.append(f"  정탐: {total_normal:,}개 ({total_normal/total_samples*100:.2f}%)")
    summary.append(f"  오탐: {total_attack:,}개 ({total_attack/total_samples*100:.2f}%)")

    # 파일 저장
    summary_path = os.path.join(OUTPUT_DIR, 'analysis_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(summary))

    print(f"   분석 요약 저장: {summary_path}")
    return summary_path

def main():
    """메인 실행 함수"""
    print("시계열 분할 데이터 시각화 시작")
    print("=" * 50)

    try:
        # 1. 출력 디렉토리 설정
        setup_output_directory()

        # 2. 정확한 날짜 정보를 포함한 분할 데이터셋 로드
        datasets, metadata, split_info = load_split_datasets_with_exact_dates()

        # 3. 연도-월별 분포 분석
        monthly_stats = analyze_monthly_distribution(datasets)

        # 4. 연도-월별 막대그래프 생성 (정확한 날짜 기반 구간 표시)
        chart_path, updated_split_info = create_monthly_bar_chart(monthly_stats, split_info)

        # 5. 분기별 차트 생성 (A1 포스터 최적화)
        quarterly_path = create_quarterly_charts(monthly_stats, updated_split_info)

        # 6. 대형 월별 차트 생성 (A1 포스터 최적화)
        large_chart_path = create_large_monthly_chart(monthly_stats, updated_split_info)

        # 7. 연속적인 데이터 분포 곡선 그래프 생성 (6:2:2 분할 기준)
        aggregated_path = create_quarterly_aggregated_chart(monthly_stats, updated_split_info)

        # 8. 분석 요약 저장
        summary_path = save_analysis_summary(monthly_stats, updated_split_info)

        print("\n시각화 완료!")
        print(f"   출력 디렉토리: {OUTPUT_DIR}/")
        print("   생성된 파일:")
        print(f"   - {chart_path}")
        print(f"   - {quarterly_path}")
        print(f"   - {large_chart_path}")
        print(f"   - {aggregated_path}")
        print(f"   - {summary_path}")

        print("\n정확한 구간 정보:")
        for dataset_name, info in split_info.items():
            label = {'train': 'Training', 'val': 'Validation', 'test': 'Test'}[dataset_name]
            print(f"   • {label}: {info['start_str']} ~ {info['end_str']} ({info['count']:,}개)")

        print("\n발표자료 추천: monthly_distribution_with_splits.png")
        print("   주요 개선사항:")
        print("     • 정확한 날짜 기반 구간 표시 (겹치지 않음)")
        print("     • 2년 데이터(2017-2018) 완전 표시")
        print("     • 한글 폰트 적용 및 명확한 구간 시각화")

    except Exception as e:
        print(f"오류 발생: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()