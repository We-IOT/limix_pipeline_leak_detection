#!/usr/bin/env python
"""
城市供水管网泄漏检测 - 模拟数据生成器

基于供水管网水力学原理生成模拟传感器数据，包含5种工况：
1. 正常运行 (500条)
2. 微泄漏 (<2% 流量损失) (150条)
3. 中度泄漏 (2-5% 流量损失) (150条)
4. 大泄漏/爆管 (>5% 流量损失) (100条)
5. 阀门/接头异常 (100条)
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')
np.random.seed(42)

SENSOR_COLUMNS = [
    'pressure_in', 'pressure_out', 'flow_inlet',
    'flow_outlet', 'temperature', 'acoustic_rms', 'night_min_flow'
]


def _demand_factor(hour):
    if 6 <= hour <= 9:
        return 1.3
    elif 17 <= hour <= 21:
        return 1.2
    elif 23 <= hour or hour <= 5:
        return 0.4
    return 1.0


def _make_record(ts, pid, p_in, p_out, f_in, f_out, temp, acou, nmf, label):
    return {
        'timestamp': ts,
        'pipeline_id': pid,
        'pressure_in': round(max(0, p_in), 4),
        'pressure_out': round(max(0, p_out), 4),
        'flow_inlet': round(max(0, f_in), 2),
        'flow_outlet': round(max(0, f_out), 2),
        'temperature': round(temp, 2),
        'acoustic_rms': round(max(0, acou), 3),
        'night_min_flow': round(max(0, nmf), 2),
        'leak_label': label,
    }


def generate_normal_data(n, t0):
    """生成正常运行数据"""
    data = []
    for i in range(n):
        ts = t0 + timedelta(minutes=i)
        h = ts.hour
        df = _demand_factor(h)
        flow = 50.0 * df
        p_loss = 0.07 * (flow / 50.0) ** 1.852
        data.append(_make_record(
            ts, 'PL-A001',
            0.35 + np.random.normal(0, 0.005),
            0.35 - p_loss + np.random.normal(0, 0.005),
            flow + np.random.normal(0, 0.3),
            flow + np.random.normal(0, 0.3),
            15.0 + 2.0 * np.sin(h / 24.0 * 2 * np.pi) + np.random.normal(0, 0.3),
            3.0 + np.random.normal(0, 0.5),
            5.0 * df + np.random.normal(0, 0.3),
            '正常',
        ))
    return data


def generate_micro_leak_data(n, t0):
    """生成微泄漏数据 (<2% 流量损失)"""
    data = []
    for i in range(n):
        ts = t0 + timedelta(minutes=i)
        h = ts.hour
        df = _demand_factor(h)
        flow = 50.0 * df
        leak_flow = flow * 0.015 * (1 + i * 0.0005)
        p_loss = 0.07 * (flow / 50.0) ** 1.852 + 0.005
        data.append(_make_record(
            ts, 'PL-A001',
            0.35 - 0.003 + np.random.normal(0, 0.008),
            0.35 - p_loss - 0.005 + np.random.normal(0, 0.008),
            flow + leak_flow + np.random.normal(0, 0.5),
            flow - leak_flow * 0.3 + np.random.normal(0, 0.5),
            15.0 + 2.0 * np.sin(h / 24.0 * 2 * np.pi) + np.random.normal(0, 0.4),
            12.0 + 2.0 * np.sin(i * 0.05) + np.random.normal(0, 1.5),
            5.0 * df + leak_flow * 0.5 + np.random.normal(0, 0.4),
            '微泄漏',
        ))
    return data


def generate_moderate_leak_data(n, t0):
    """生成中度泄漏数据 (2-5% 流量损失)"""
    data = []
    for i in range(n):
        ts = t0 + timedelta(minutes=i)
        h = ts.hour
        df = _demand_factor(h)
        flow = 50.0 * df
        leak_flow = flow * 0.035 * (1 + i * 0.001)
        p_loss = 0.07 * (flow / 50.0) ** 1.852 + 0.015
        data.append(_make_record(
            ts, 'PL-A001',
            0.35 - 0.015 + np.random.normal(0, 0.01),
            0.35 - p_loss - 0.02 + np.random.normal(0, 0.01),
            flow + leak_flow * 1.2 + np.random.normal(0, 0.8),
            flow - leak_flow * 0.8 + np.random.normal(0, 0.8),
            15.0 - 0.5 + 2.0 * np.sin(h / 24.0 * 2 * np.pi) + np.random.normal(0, 0.6),
            35.0 + 5.0 * np.sin(i * 0.08) + np.random.normal(0, 3.0),
            5.0 * df + leak_flow * 0.8 + np.random.normal(0, 0.6),
            '中度泄漏',
        ))
    return data


def generate_large_leak_data(n, t0):
    """生成大泄漏/爆管数据 (>5% 流量损失)"""
    data = []
    for i in range(n):
        ts = t0 + timedelta(minutes=i)
        h = ts.hour
        df = _demand_factor(h)
        flow = 50.0 * df
        leak_flow = flow * 0.10 * (1 + i * 0.002)
        burst_effect = 0.08 * max(0, (5 - min(i, 5))) / 5.0
        data.append(_make_record(
            ts, 'PL-A001',
            0.35 - 0.04 - burst_effect + np.random.normal(0, 0.02),
            0.35 - 0.07 - 0.10 - burst_effect * 2 + np.random.normal(0, 0.02),
            flow + leak_flow * 1.5 + np.random.normal(0, 1.5),
            flow - leak_flow * 1.0 + np.random.normal(0, 1.5),
            15.0 - 2.0 + 2.0 * np.sin(h / 24.0 * 2 * np.pi) + np.random.normal(0, 1.0),
            100.0 + 15.0 * np.sin(i * 0.15) + np.random.normal(0, 8.0),
            5.0 * df + leak_flow * 1.5 + np.random.normal(0, 1.0),
            '大泄漏',
        ))
    return data


def generate_valve_fault_data(n, t0):
    """生成阀门/接头异常数据"""
    data = []
    for i in range(n):
        ts = t0 + timedelta(minutes=i)
        h = ts.hour
        df = _demand_factor(h)
        flow = 50.0 * df
        osc = 0.015 * np.sin(i * 0.05)
        data.append(_make_record(
            ts, 'PL-A001',
            0.35 + 0.01 + osc + np.random.normal(0, 0.008),
            0.35 - 0.07 - 0.015 + osc + np.random.normal(0, 0.008),
            flow + np.random.normal(0, 0.4),
            flow - 0.3 + np.random.normal(0, 0.4),
            16.0 + np.random.normal(0, 0.5),
            8.0 + 3.0 * np.sin(i * 0.1) + np.random.normal(0, 1.5),
            5.0 * df + 0.5 + np.random.normal(0, 0.4),
            '阀门异常',
        ))
    return data


def generate_dataset():
    """生成完整供水管网泄漏检测数据集"""
    print('开始生成城市供水管网泄漏检测模拟数据...')

    all_data = []
    t = datetime(2024, 1, 1, 0, 0, 0)

    print('  - 生成正常运行数据 (500条)...')
    all_data.extend(generate_normal_data(500, t))
    t += timedelta(minutes=500)

    print('  - 生成微泄漏数据 (150条)...')
    all_data.extend(generate_micro_leak_data(150, t))
    t += timedelta(minutes=150)

    print('  - 生成中度泄漏数据 (150条)...')
    all_data.extend(generate_moderate_leak_data(150, t))
    t += timedelta(minutes=150)

    print('  - 生成大泄漏/爆管数据 (100条)...')
    all_data.extend(generate_large_leak_data(100, t))
    t += timedelta(minutes=100)

    print('  - 生成阀门异常数据 (100条)...')
    all_data.extend(generate_valve_fault_data(100, t))

    df = pd.DataFrame(all_data)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df = df.sort_values('timestamp').reset_index(drop=True)

    output_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'raw', 'pipeline_sensor_data.csv'
    )
    df.to_csv(output_path, index=False)

    print(f'\n数据集生成完成!')
    print(f'  文件路径：{output_path}')
    print(f'  总样本数：{len(df)}')
    print(f'\n各类别分布:')
    print(df['leak_label'].value_counts())
    print(f'\n数据统计:')
    for col in SENSOR_COLUMNS:
        print(f'  {col:20s}: mean={df[col].mean():.4f}, std={df[col].std():.4f}, '
              f'range=[{df[col].min():.4f}, {df[col].max():.4f}]')

    return df


if __name__ == '__main__':
    generate_dataset()
