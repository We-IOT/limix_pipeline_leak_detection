#!/usr/bin/env python
"""
城市供水管网泄漏检测系统 - 主入口

基于 LimiX 数据大模型的实时泄漏检测和定位系统。
流程：
1. 数据加载和特征提取 (111 维)
2. LimiX 模型推理
3. 实时泄漏监控
4. 泄漏定位演示
"""

import os
import sys
import json
import time
import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.preprocessing import MinMaxScaler

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

from src.feature_extraction import prepare_windowed_dataset
from src.real_time_monitor import RealTimeLeakMonitor
from src.leak_locator import LeakLocator

DATA_PATH = os.path.join(ROOT_DIR, 'data', 'raw', 'pipeline_sensor_data.csv')
MODEL_PATH = os.path.join(ROOT_DIR, 'models', 'LimiX-2M.ckpt')
CONFIG_PATH = os.path.join(ROOT_DIR, 'config', 'cls_default_noretrieval.json')

WINDOW_SIZE = 30
SLIDE_STEP = 10
PIPELINE_LENGTH = 2000.0


def load_and_prepare_data(data_path, window_size, slide_step):
    """加载数据和提取特征"""
    print('=' * 80)
    print('Step 1: 加载数据并提取特征')
    print('=' * 80)

    df = pd.read_csv(data_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    print(f'原始数据：{df.shape[0]} 条记录')
    print(f'时间范围：{df["timestamp"].min()} 到 {df["timestamp"].max()}')
    print(f'\n标签分布:')
    print(df['leak_label'].value_counts())

    X, y, feature_names, label_encoder = prepare_windowed_dataset(
        df,
        window_size=window_size,
        slide_step=slide_step,
        label_col='leak_label'
    )

    nan_mask = np.isnan(X)
    if nan_mask.any():
        nan_count = nan_mask.sum()
        print(f'\n警告：发现 {nan_count} 个 NaN, 进行中值填充...')
        for col in range(X.shape[1]):
            col_nans = nan_mask[:, col]
            if col_nans.any():
                median_val = np.nanmedian(X[:, col])
                X[col_nans, col] = median_val

    scaler = MinMaxScaler(feature_range=(0, 1))
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f'\n训练集：{X_train.shape[0]} 样本')
    print(f'测试集：{X_test.shape[0]} 样本')
    print(f'特征维度：{len(feature_names)}')

    return df, X_train, X_test, y_train, y_test, feature_names, label_encoder, scaler


def run_inference(X_train, y_train, X_test, y_test, label_encoder):
    """运行 LimiX 推理和评估"""
    print('\n' + '=' * 80)
    print('Step 2: LimiX 模型推理')
    print('=' * 80)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备：{device}')

    with open(CONFIG_PATH, 'r') as f:
        config = json.load(f)

    print(f'估计器数量：{len(config)}')
    print(f'配置文件：{CONFIG_PATH}')

    from inference.predictor import LimiXPredictor

    classifier = LimiXPredictor(
        device=device,
        model_path=MODEL_PATH,
        inference_config=config,
        mix_precision=True
    )

    print('\n开始推理...')
    start_time = time.time()
    y_pred_proba = classifier.predict(
        X_train, y_train, X_test, task_type='Classification'
    )
    inference_time = time.time() - start_time

    print(f'推理完成！耗时：{inference_time:.2f} 秒')

    y_pred = np.argmax(y_pred_proba, axis=1)
    y_test_labels = label_encoder.inverse_transform(y_test)
    y_pred_labels = label_encoder.inverse_transform(y_pred)

    print('\n【整体指标】')
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average='macro')
    print(f'  准确率 (Accuracy): {acc:.4f}')
    print(f'  F1 分数 (Macro):   {f1_macro:.4f}')

    print('\n【分类报告】')
    print(classification_report(y_test_labels, y_pred_labels, digits=4))

    print('\n【混淆矩阵】')
    cm = confusion_matrix(y_test_labels, y_pred_labels)
    print(cm)
    print(f'  类别顺序：{list(label_encoder.classes_)}')

    confidences = np.max(y_pred_proba, axis=1)
    print(f'\n【置信度分析】')
    print(f'  平均置信度：{np.mean(confidences):.4f}')
    print(f'  中位数置信度：{np.median(confidences):.4f}')

    metric = {'accuracy': acc, 'f1_macro': f1_macro}

    return classifier, y_pred_labels, y_test_labels, confidences, metric


def run_real_time_monitor(df, X_train, y_train, label_encoder, scaler):
    """实时泄漏监控演示"""
    print('\n' + '=' * 80)
    print('Step 3: 实时泄漏监控演示')
    print('=' * 80)

    monitor = RealTimeLeakMonitor(
        model_path=MODEL_PATH,
        config_path=CONFIG_PATH,
        X_train=X_train,
        y_train=y_train,
        label_encoder=label_encoder,
        scaler=scaler,
        window_size=WINDOW_SIZE,
        confidence_threshold=0.5,
        pipeline_length=PIPELINE_LENGTH,
    )

    monitor.alarm_strategy.alarm_duration_threshold = 1
    monitor.alarm_strategy.alarm_cooldown = 5
    monitor.alarm_strategy.min_confidence = 0.5

    print('\n模拟实时数据流（基于真实数据）...')
    print('-' * 80)

    fault_indices = {}
    for fault_type in df['leak_label'].unique():
        fault_indices[fault_type] = df[df['leak_label'] == fault_type].index.tolist()

    test_sequence = [
        # 正常数据 (20 点)
        fault_indices['正常'][:20],
        # 微泄漏 (12 点)
        fault_indices['微泄漏'][:12],
        # 正常数据 (10 点)
        fault_indices['正常'][20:30],
        # 中度泄漏 (12 点)
        fault_indices['中度泄漏'][:12],
        # 正常数据 (10 点)
        fault_indices['正常'][30:40],
        # 大泄漏 (12 点)
        fault_indices['大泄漏'][:12],
        # 正常数据 (10 点)
        fault_indices['正常'][40:50],
        # 阀门异常 (12 点)
        fault_indices['阀门异常'][:12],
    ]
    test_sequence = [idx for sublist in test_sequence for idx in sublist]

    data_points = []
    for idx in test_sequence:
        row = df.iloc[idx]
        data_points.append({
            'pipeline_id': row['pipeline_id'],
            'pressure_in': row['pressure_in'],
            'pressure_out': row['pressure_out'],
            'flow_inlet': row['flow_inlet'],
            'flow_outlet': row['flow_outlet'],
            'temperature': row['temperature'],
            'acoustic_rms': row['acoustic_rms'],
            'night_min_flow': row['night_min_flow'],
        })

    print('测试序列:')
    print('  [0-19]  正常 (20 点)')
    print('  [20-31] 微泄漏 (12 点)')
    print('  [32-41] 正常 (10 点)')
    print('  [42-53] 中度泄漏 (12 点)')
    print('  [54-63] 正常 (10 点)')
    print('  [64-75] 大泄漏 (12 点)')
    print('  [76-85] 正常 (10 点)')
    print('  [86-97] 阀门异常 (12 点)')
    print('-' * 80)

    predictions = []

    for i, data_point in enumerate(data_points):
        if len(monitor.buffer) < monitor.window_size:
            monitor.add_data_point(data_point)
            continue

        pred_class, confidence, alarm, leak_estimate = monitor.add_data_point(data_point)

        status_icon = '⚠️' if alarm else '•'
        print(f'[{i:3d}] {status_icon} {pred_class:10s} 置信度：{confidence:.4f}', end='')

        if alarm:
            print(f' [ALARM: {alarm["alarm_name"]}]')
            if leak_estimate and 'location' in leak_estimate:
                loc = leak_estimate['location']
                if loc.get('detected'):
                    print(f'       定位：距上游 {loc["leak_distance_from_upstream"]:.1f}m (置信度：{loc["confidence"]:.4f})')
        else:
            print()

        if pred_class is not None:
            predictions.append({
                'index': i,
                'label': pred_class,
                'confidence': confidence,
                'alarm': alarm is not None,
                'leak_estimate': leak_estimate,
            })

    stats = monitor.get_statistics()
    print('\n' + '-' * 80)
    print(f'\n监控统计:')
    print(f'  总预测次数：{stats["total_predictions"]}')
    print(f'  总报警次数：{stats["total_alarms"]}')
    print(f'  报警率：{stats["alarm_rate"]:.2%}')

    return monitor, predictions


def demonstrate_leak_locator(df):
    """泄漏定位演示"""
    print('\n' + '=' * 80)
    print('Step 4: 泄漏定位演示')
    print('=' * 80)

    locator = LeakLocator(
        pipeline_length=PIPELINE_LENGTH,
        wave_speed=1100.0,
        upstream_col='pressure_in',
        downstream_col='pressure_out',
        sampling_interval=60.0,
        detection_threshold=3.0,
    )

    for leak_type in ['中度泄漏', '大泄漏']:
        leak_indices = df[df['leak_label'] == leak_type].index.tolist()
        if not leak_indices:
            continue

        start_idx = leak_indices[0]
        window_data = df.iloc[start_idx:start_idx + WINDOW_SIZE]

        print(f'\n{leak_type} 定位演示:')
        print(f'  数据窗口：{window_data["timestamp"].min()} 到 {window_data["timestamp"].max()}')

        result = locator.locate(window_data)
        print(locator.format_result(result))


def main():
    print('\n' + '=' * 80)
    print('城市供水管网泄漏检测系统')
    print('基于 LimiX 数据大模型的实时检测与定位')
    print('=' * 80)

    if not os.path.exists(DATA_PATH):
        print(f'\n错误：找不到数据文件')
        print('请先运行数据生成脚本:')
        print('  python data/generate_pipeline_data.py')
        return

    if not os.path.exists(MODEL_PATH):
        print(f'\n错误：找不到模型文件：{MODEL_PATH}')
        return

    df, X_train, X_test, y_train, y_test, feature_names, label_encoder, scaler = (
        load_and_prepare_data(DATA_PATH, WINDOW_SIZE, SLIDE_STEP)
    )

    classifier, y_pred_labels, y_test_labels, confidences, metrics = (
        run_inference(X_train, y_train, X_test, y_test, label_encoder)
    )

    monitor, predictions = run_real_time_monitor(
        df, X_train, y_train, label_encoder, scaler
    )

    demonstrate_leak_locator(df)

    print('\n' + '=' * 80)
    print('演示完成!')
    print('=' * 80)
    print(f'\n系统性能:')
    print(f'  模型：LimiX-2M')
    print(f'  特征维度：{len(feature_names)}')
    print(f'  故障类型：{len(label_encoder.classes_)} 类')
    print(f'  准确率：{metrics["accuracy"]:.4f}')
    print(f'  F1 分数：{metrics["f1_macro"]:.4f}')


if __name__ == '__main__':
    main()