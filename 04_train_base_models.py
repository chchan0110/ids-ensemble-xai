#!/usr/bin/env python3
"""
04. 베이스 모델 학습

- XGBoost, LightGBM, CatBoost를 GPU로 학습
- 검증 구간 기준 Early Stopping(50 rounds)
- 테스트 구간 성능 및 추론 속도 측정
- 출력: base_models/
"""

import pandas as pd
import numpy as np
import time
import warnings
import gc
import joblib
import os
from pathlib import Path

# ML 모델들 - GPU 최적화
import xgboost as xgb
import lightgbm as lgb
try:
    import catboost as cb
    CATBOOST_AVAILABLE = True
    print("CatBoost GPU 라이브러리 로드 성공!")
except ImportError:
    CATBOOST_AVAILABLE = False
    print("CatBoost 없음")

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# cuML GPU 모델들 (RAPIDS) - Windows에서 사용 불가
CUML_AVAILABLE = False
print("Windows에서 cuML 사용 불가 - ExtraTrees 제외")

warnings.filterwarnings('ignore')

# 설정
OUTPUT_DIR = "base_models"
INPUT_DIR = "preprocessed"

def setup_output_directory():
    """출력 디렉토리 생성"""
    Path(OUTPUT_DIR).mkdir(exist_ok=True)
    print(f"출력 디렉토리: {OUTPUT_DIR}/")

def check_gpu_availability():
    """GPU 가용성 확인"""
    print("\nGPU 환경 확인")
    print("=" * 50)

    # CUDA 확인
    try:
        import cupy as cp
        gpu_count = cp.cuda.runtime.getDeviceCount()
        print(f"   CUDA GPU: {gpu_count}개 감지")

        for i in range(gpu_count):
            cp.cuda.Device(i).use()
            meminfo = cp.cuda.MemoryInfo()
            total_mb = meminfo.total / 1024**2
            free_mb = meminfo.free / 1024**2
            print(f"      GPU {i}: {total_mb:.0f}MB 총용량, {free_mb:.0f}MB 여유")
    except:
        print("   CUDA 정보 확인 실패")

    # cuML 상태 (Windows 제한)
    print("   cuML: Windows에서 사용 불가 (Linux/WSL2 전용)")

    print()

def load_chronological_datasets():
    """03단계에서 준비된 시계열 분할 데이터 로드"""
    print("\n시계열 분할 데이터 로드")
    print("=" * 50)

    datasets = {}
    load_info = {}

    files = {
        'train': f"{INPUT_DIR}/train_chronological_final.parquet",
        'val': f"{INPUT_DIR}/val_chronological_final.parquet",
        'test': f"{INPUT_DIR}/test_chronological_final.parquet"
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

        # 피처와 타겟 분리
        feature_columns = [col for col in df.columns if col != 'target']
        X = df[feature_columns]
        y = df['target']

        datasets[name] = {'X': X, 'y': y}

        # 정보 수집
        file_size_mb = os.path.getsize(filepath) / 1024**2
        memory_mb = df.memory_usage(deep=True).sum() / 1024**2
        target_dist = y.value_counts()
        normal_ratio = target_dist.get(1, 0) / len(y) * 100
        attack_ratio = target_dist.get(0, 0) / len(y) * 100

        load_info[name] = {
            'rows': len(df),
            'features': len(feature_columns),
            'file_size_mb': file_size_mb,
            'memory_mb': memory_mb,
            'load_time': load_time,
            'normal_ratio': normal_ratio,
            'attack_ratio': attack_ratio
        }

        print(f"      완료: {len(df):,}행 × {len(feature_columns)}피처")
        print(f"      {file_size_mb:.1f}MB → {memory_mb:.1f}MB")
        print(f"      정탐 {normal_ratio:.2f}%, 오탐 {attack_ratio:.2f}%")
        print(f"       {load_time:.2f}초")

    print(f"\n전체 로드 완료: {total_load_time:.2f}초")
    print(f"   총 데이터: {sum(info['rows'] for info in load_info.values()):,}행")

    # 피처명 추출 (모든 데이터셋 동일하다고 가정)
    feature_columns = datasets['train']['X'].columns.tolist()
    print(f"   피처 수: {len(feature_columns)}개")

    return datasets, feature_columns, load_info

def define_gpu_models():
    """GPU 최적화 베이스라인 모델들 정의"""
    print("\nGPU 베이스라인 모델 정의")
    print("=" * 50)

    models = {
        'XGBoost_GPU': {
            'model': xgb.XGBClassifier(
                tree_method='gpu_hist',  # GPU 사용
                device='cuda:0',  # XGBoost 3.0+ 새 문법
                n_estimators=500,
                learning_rate=0.1,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                eval_metric='logloss',
                early_stopping_rounds=50
            ),
            'supports_early_stopping': True,
            'device': 'GPU'
        },

        'LightGBM_GPU': {
            'model': lgb.LGBMClassifier(
                device='gpu',  # GPU 활성화
                gpu_platform_id=0,
                gpu_device_id=0,
                n_estimators=500,
                learning_rate=0.1,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbose=-1,
                objective='binary'
            ),
            'supports_early_stopping': True,
            'device': 'GPU'
        }
    }

    # CatBoost GPU 모델 추가 (Windows 호환)
    if CATBOOST_AVAILABLE:
        models.update({
            'CatBoost_GPU': {
                'model': cb.CatBoostClassifier(
                    task_type='GPU',  # GPU 사용
                    devices='0',  # 단일 GPU만 사용
                    gpu_ram_part=0.3,  # 메모리 30%만 사용 (더 안전)
                    iterations=500,
                    learning_rate=0.1,
                    depth=6,
                    random_seed=42,
                    verbose=False,
                    early_stopping_rounds=50,
                    allow_writing_files=False,  # 임시 파일 생성 방지
                    train_dir=None  # 훈련 디렉토리 방지
                ),
                'supports_early_stopping': True,
                'device': 'GPU (CatBoost 안전모드)'
            }
        })

    # ExtraTrees 제거 (Windows GPU 지원 불가)

    print(f"   정의된 모델: {list(models.keys())}")
    for name, config in models.items():
        early_stop = "O" if config['supports_early_stopping'] else "X"
        device = config['device']
        print(f"      {name}: {device}, 조기 중단 {early_stop}")

    return models

def convert_to_cuml_format(X, y):
    """cuML 호환 형식으로 데이터 변환 (필요시)"""
    if CUML_AVAILABLE:
        try:
            import cupy as cp
            import cudf

            # NumPy → CuPy 변환 (GPU 메모리로)
            if isinstance(X, pd.DataFrame):
                X_gpu = cp.asarray(X.values, dtype=cp.float32)
            else:
                X_gpu = cp.asarray(X, dtype=cp.float32)

            if isinstance(y, pd.Series):
                y_gpu = cp.asarray(y.values, dtype=cp.int32)
            else:
                y_gpu = cp.asarray(y, dtype=cp.int32)

            return X_gpu, y_gpu, True
        except Exception as e:
            print(f"   cuML 변환 실패: {str(e)}, CPU 형식 사용")
            return X, y, False
    else:
        return X, y, False

def train_gpu_models(datasets, models, feature_columns):
    """GPU 모델 학습 (검증 데이터 활용)"""
    print("\nGPU 모델 학습 시작")
    print("=" * 50)

    X_train = datasets['train']['X']
    y_train = datasets['train']['y']
    X_val = datasets['val']['X']
    y_val = datasets['val']['y']

    print(f"   학습 데이터: {len(X_train):,}개")
    print(f"   검증 데이터: {len(X_val):,}개")
    print(f"   피처 수: {len(feature_columns)}개")

    trained_models = {}
    training_results = {}

    for model_name, model_config in models.items():
        print(f"\n{model_name} 학습 중...")
        model = model_config['model']
        supports_early_stopping = model_config['supports_early_stopping']
        device = model_config['device']

        print(f"   디바이스: {device}")

        # 기존 모델 확인
        model_filepath = f'{OUTPUT_DIR}/{model_name}_chronological.pkl'

        if os.path.exists(model_filepath):
            print(f"   기존 모델 발견: {model_filepath}")
            try:
                model = joblib.load(model_filepath)
                print("   기존 모델 로드 완료")
                trained_models[model_name] = model

                # 간단한 검증 성능 체크
                if 'cuML' in device:
                    X_val_gpu, y_val_gpu, gpu_converted = convert_to_cuml_format(X_val, y_val)
                    if gpu_converted:
                        val_pred = model.predict(X_val_gpu)
                        # GPU → CPU 변환
                        if hasattr(val_pred, 'get'):
                            val_pred = val_pred.get()
                        if hasattr(y_val_gpu, 'get'):
                            y_val_check = y_val_gpu.get()
                        else:
                            y_val_check = y_val
                    else:
                        val_pred = model.predict(X_val)
                        y_val_check = y_val
                else:
                    val_pred = model.predict(X_val)
                    y_val_check = y_val

                val_accuracy = accuracy_score(y_val_check, val_pred)
                training_results[model_name] = {
                    'training_time': 0.0,
                    'val_accuracy': val_accuracy,
                    'loaded_from_file': True,
                    'device': device
                }
                print(f"   검증 정확도: {val_accuracy:.4f}")
                continue

            except Exception as e:
                print(f"   모델 로드 실패: {str(e)}")
                print("   새로 학습합니다...")

        # 새로 학습
        start_time = time.time()

        try:
            # cuML 모델의 경우 데이터 형식 변환
            if 'cuML' in device:
                X_train_model, y_train_model, train_gpu_converted = convert_to_cuml_format(X_train, y_train)
                X_val_model, y_val_model, val_gpu_converted = convert_to_cuml_format(X_val, y_val)
                print(f"   GPU 데이터 변환: {'성공' if train_gpu_converted else '실패'}")
            else:
                X_train_model, y_train_model = X_train, y_train
                X_val_model, y_val_model = X_val, y_val

            if supports_early_stopping:
                # 조기 중단 지원 모델 (XGBoost, LightGBM, CatBoost)
                print("   조기 중단 활성화 (50 rounds)")

                if 'XGBoost' in model_name:
                    model.fit(
                        X_train_model, y_train_model,
                        eval_set=[(X_val_model, y_val_model)],
                        verbose=False
                    )
                elif 'LightGBM' in model_name:
                    model.fit(
                        X_train_model, y_train_model,
                        eval_set=[(X_val_model, y_val_model)],
                        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
                    )
                elif 'CatBoost' in model_name:
                    # CatBoost의 조기 중단 방식
                    model.fit(
                        X_train_model, y_train_model,
                        eval_set=[(X_val_model, y_val_model)],
                        verbose=False,
                        use_best_model=True
                    )

                # 조기 중단 정보
                if hasattr(model, 'best_iteration'):
                    print(f"   최적 반복: {model.best_iteration}")
                elif hasattr(model, 'best_iteration_'):
                    print(f"   최적 반복: {model.best_iteration_}")
                elif hasattr(model, 'tree_count_'):
                    print(f"   최적 반복: {model.tree_count_}")

            else:
                # cuML 모델 (RandomForest, ExtraTrees)
                print("   전체 에포크 학습")
                model.fit(X_train_model, y_train_model)

            training_time = time.time() - start_time

            # 검증 성능 평가
            val_pred = model.predict(X_val_model)

            # cuML 결과 CPU로 변환
            if 'cuML' in device and hasattr(val_pred, 'get'):
                val_pred = val_pred.get()
                y_val_check = y_val_model.get() if hasattr(y_val_model, 'get') else y_val
            else:
                y_val_check = y_val

            val_accuracy = accuracy_score(y_val_check, val_pred)

            # 결과 저장
            trained_models[model_name] = model
            training_results[model_name] = {
                'training_time': training_time,
                'val_accuracy': val_accuracy,
                'loaded_from_file': False,
                'device': device
            }

            # 모델 저장
            joblib.dump(model, model_filepath)

            print(f"   학습 완료: {training_time:.2f}초")
            print(f"   검증 정확도: {val_accuracy:.4f}")
            print(f"   모델 저장: {model_filepath}")

        except Exception as e:
            print(f"   {model_name} 학습 실패: {str(e)}")
            continue

        # 메모리 정리
        gc.collect()
        if CUML_AVAILABLE:
            try:
                import cupy as cp
                cp.get_default_memory_pool().free_all_blocks()
            except:
                pass

    print(f"\n모든 모델 학습 완료: {len(trained_models)}개")
    return trained_models, training_results

def evaluate_gpu_models(trained_models, datasets, feature_columns, training_results):
    """GPU 모델 최종 평가 (테스트 데이터)"""
    print("\n최종 성능 평가 (테스트 데이터)")
    print("=" * 50)

    X_test = datasets['test']['X']
    y_test = datasets['test']['y']

    print(f"   테스트 데이터: {len(X_test):,}개")
    print("   시계열 순서: 2018년 10-12월 (미래 데이터)")

    evaluation_results = {}

    for model_name, model in trained_models.items():
        print(f"\n{model_name} 평가 중...")
        device = training_results[model_name]['device']
        print(f"   디바이스: {device}")

        try:
            # cuML 모델의 경우 데이터 형식 변환
            if 'cuML' in device:
                X_test_model, y_test_model, test_gpu_converted = convert_to_cuml_format(X_test, y_test)
            else:
                X_test_model, y_test_model = X_test, y_test

            # 추론 시간 측정
            start_time = time.time()
            test_pred = model.predict(X_test_model)
            inference_time = time.time() - start_time

            # cuML 결과 CPU로 변환
            if 'cuML' in device and hasattr(test_pred, 'get'):
                test_pred = test_pred.get()
                y_test_eval = y_test_model.get() if hasattr(y_test_model, 'get') else y_test
            else:
                y_test_eval = y_test

            # 확률 예측 (AUC 계산용)
            try:
                if 'cuML' in device:
                    # cuML은 predict_proba 지원 안 할 수 있음
                    auc_score = None
                else:
                    test_pred_proba = model.predict_proba(X_test_model)[:, 1]
                    auc_score = roc_auc_score(y_test_eval, test_pred_proba)
            except:
                auc_score = None

            # 성능 지표 계산
            accuracy = accuracy_score(y_test_eval, test_pred)
            precision = precision_score(y_test_eval, test_pred, zero_division=0)
            recall = recall_score(y_test_eval, test_pred, zero_division=0)
            f1 = f1_score(y_test_eval, test_pred, zero_division=0)

            # 결과 저장
            evaluation_results[model_name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'auc_score': auc_score,
                'inference_time': inference_time,
                'inference_samples_per_sec': len(X_test) / inference_time,
                'device': device
            }

            print("   평가 완료:")
            print(f"      정확도: {accuracy:.4f}")
            print(f"      정밀도: {precision:.4f}")
            print(f"      재현율: {recall:.4f}")
            print(f"      F1점수: {f1:.4f}")
            if auc_score:
                print(f"      AUC: {auc_score:.4f}")
            print(f"      추론시간: {inference_time:.2f}초")
            print(f"      처리속도: {len(X_test)/inference_time:,.0f} 샘플/초")

            # 편향-분산 분해 비활성화 - 기본값 설정
            evaluation_results[model_name].update({
                'bias': 0.0, 'variance': 0.0, 'noise': 0.0,
                'total_error': 0.0, 'actual_mean_error': 0.0,
                'bias_variance_method': 'Disabled'
            })

        except Exception as e:
            print(f"   {model_name} 평가 실패: {str(e)}")
            continue

    return evaluation_results

def generate_gpu_performance_report(training_results, evaluation_results, load_info):
    """GPU 성능 보고서 생성"""
    print("\nGPU 종합 성능 보고서")
    print("=" * 50)

    # 데이터셋 정보 요약
    print("\n데이터셋 정보:")
    for name, info in load_info.items():
        print(f"   {name:5s}: {info['rows']:,}개 "
              f"(정탐 {info['normal_ratio']:.2f}%, 오탐 {info['attack_ratio']:.2f}%)")

    # 모델별 성능 요약
    print("\n모델 성능 순위 (테스트 정확도 기준):")

    # 성능으로 정렬
    sorted_models = sorted(
        evaluation_results.items(),
        key=lambda x: x[1]['accuracy'],
        reverse=True
    )

    print(f"{'순위':<4} {'모델명':<20} {'디바이스':<12} {'정확도':<8} {'F1점수':<8} {'추론시간':<10}")
    print("-" * 75)

    for rank, (model_name, results) in enumerate(sorted_models, 1):
        device = results['device']
        print(f"{rank:<4} {model_name:<20} {device:<12} {results['accuracy']:<8.4f} "
              f"{results['f1_score']:<8.4f} {results['inference_time']:<10.2f}")

    # GPU vs CPU 성능 비교
    gpu_models = [(k, v) for k, v in evaluation_results.items() if 'GPU' in v['device']]
    cpu_models = [(k, v) for k, v in evaluation_results.items() if 'CPU' in v['device']]

    if gpu_models and cpu_models:
        print("\nGPU vs CPU 성능 비교:")

        avg_gpu_speed = np.mean([v['inference_samples_per_sec'] for _, v in gpu_models])
        avg_cpu_speed = np.mean([v['inference_samples_per_sec'] for _, v in cpu_models])
        speedup = avg_gpu_speed / avg_cpu_speed if avg_cpu_speed > 0 else 0

        print(f"   GPU 평균 처리속도: {avg_gpu_speed:,.0f} 샘플/초")
        print(f"   CPU 평균 처리속도: {avg_cpu_speed:,.0f} 샘플/초")
        print(f"   GPU 가속비: {speedup:.1f}x")

    # 학습 시간 비교
    print("\n 학습 시간 비교:")
    for model_name in training_results:
        if model_name in evaluation_results:
            train_time = training_results[model_name]['training_time']
            device = training_results[model_name]['device']
            loaded = training_results[model_name]['loaded_from_file']
            status = "(로드됨)" if loaded else "(새 학습)"
            print(f"   {model_name:<20}: {train_time:8.2f}초 {device} {status}")

    # 추론 속도 비교
    print("\n추론 속도 비교:")
    for model_name, results in evaluation_results.items():
        samples_per_sec = results['inference_samples_per_sec']
        device = results['device']
        print(f"   {model_name:<20}: {samples_per_sec:10,.0f} 샘플/초 ({device})")


def main():
    """메인 실행 함수"""
    print("GPU 최적화 시계열 베이스라인 모델 학습 시작")
    print("=" * 60)

    overall_start_time = time.time()

    # 전체 단계 정보
    total_steps = 8
    current_step = 0

    # 1. 출력 디렉토리 설정
    current_step += 1
    print(f"\n[{current_step}/{total_steps}] 출력 디렉토리 설정 중...")
    setup_output_directory()

    # 2. GPU 환경 확인
    current_step += 1
    print(f"\n[{current_step}/{total_steps}] GPU 환경 확인 중...")
    check_gpu_availability()

    # 3. 시계열 분할 데이터 로드
    current_step += 1
    print(f"\n[{current_step}/{total_steps}] 시계열 분할 데이터 로드 중...")
    datasets, feature_columns, load_info = load_chronological_datasets()

    # 4. GPU 베이스라인 모델 정의
    current_step += 1
    print(f"\n[{current_step}/{total_steps}] GPU 베이스라인 모델 정의 중...")
    models = define_gpu_models()

    # 5. 모델 학습 (검증 데이터 활용)
    current_step += 1
    print(f"\n[{current_step}/{total_steps}] 모델 학습 시작 (가장 오래 걸리는 단계)...")
    step_start = time.time()
    trained_models, training_results = train_gpu_models(
        datasets, models, feature_columns
    )
    step_time = time.time() - step_start
    step_min, step_sec = divmod(int(step_time), 60)
    print(f"   모델 학습 완료! 소요시간: {step_min:02d}:{step_sec:02d}")

    # 6. 최종 평가 (테스트 데이터)
    current_step += 1
    print(f"\n[{current_step}/{total_steps}] 최종 평가 중...")
    step_start = time.time()
    evaluation_results = evaluate_gpu_models(
        trained_models, datasets, feature_columns, training_results
    )
    step_time = time.time() - step_start
    step_min, step_sec = divmod(int(step_time), 60)
    print(f"   최종 평가 완료! 소요시간: {step_min:02d}:{step_sec:02d}")

    # 7. GPU 성능 보고서 생성
    current_step += 1
    print(f"\n[{current_step}/{total_steps}] GPU 성능 보고서 생성 중...")
    generate_gpu_performance_report(training_results, evaluation_results, load_info)

    # 8. 종합 결과 저장
    current_step += 1
    print(f"\n[{current_step}/{total_steps}] 종합 결과 저장 중...")
    comprehensive_results = {
        'experiment_info': {
            'experiment_type': 'chronological_gpu_baseline_models',
            'input_source': 'preprocessed',
            'total_features': len(feature_columns),
            'chronological_split': '6:2:2',
            'gpu_optimized': True,
            'cuml_available': CUML_AVAILABLE,
            'timestamp': pd.Timestamp.now().isoformat()
        },
        'dataset_info': load_info,
        'feature_columns': feature_columns,
        'training_results': training_results,
        'evaluation_results': evaluation_results
    }

    # 결과 저장
    results_pkl = f"{OUTPUT_DIR}/chronological_gpu_results.pkl"
    joblib.dump(comprehensive_results, results_pkl)
    print(f"\nGPU 결과 저장: {results_pkl}")

    performance_df = pd.DataFrame(evaluation_results).T
    performance_csv = f"{OUTPUT_DIR}/gpu_model_performance_summary.csv"
    performance_df.to_csv(performance_csv)
    print(f"GPU 성능 요약: {performance_csv}")

    total_time = time.time() - overall_start_time
    total_min, total_sec = divmod(int(total_time), 60)

    print("\nGPU 최적화 모델 학습 완료!")
    print(f" 총 소요 시간: {total_min:02d}:{total_sec:02d} ({total_time:.1f}초)")
    print(f"학습된 모델: {len(trained_models)}개")
    print(f"출력 디렉토리: {OUTPUT_DIR}/")
    print("다음 단계: 05_train_ensembles.py")

if __name__ == "__main__":
    main()