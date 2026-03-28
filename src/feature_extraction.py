#!/usr/bin/env python
"""
管道泄漏检测 - 特征提取模块

在温振传感器特征提取器基础上扩展，支持管道传感器数据列名，
并新增14维供水管网领域特征：
- 压力空间特征（上下游压差）
- 流量平衡特征（入口-出口流量差）
- 负压波特征（压力突降速率）
- 声学关联特征（声学-压力耦合）
- 多参数融合特征（综合泄漏指数）
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple


SENSOR_KEYWORDS = ['temp', 'pressure', 'flow', 'acoustic', 'night', 'vib']


class PipelineFeatureExtractor:
    """管道泄漏检测特征提取器"""

    def __init__(self, window_size: int = 30, slide_step: int = 1):
        self.window_size = window_size
        self.slide_step = slide_step

    def _is_sensor_col(self, col: str) -> bool:
        return any(kw in col for kw in SENSOR_KEYWORDS)

    def extract_features(self, data_window: pd.DataFrame) -> Dict[str, float]:
        """
        提取滑动窗口特征

        Args:
            data_window: DataFrame with shape (window_size, n_features)

        Returns:
            dict of features
        """
        features = {}

        for col in data_window.columns:
            if not self._is_sensor_col(col):
                continue
            values = data_window[col].values

            # 1. 基础统计特征 (6维/列)
            features[f'{col}_mean'] = float(np.mean(values))
            features[f'{col}_std'] = float(np.std(values))
            features[f'{col}_min'] = float(np.min(values))
            features[f'{col}_max'] = float(np.max(values))
            features[f'{col}_range'] = float(np.max(values) - np.min(values))
            features[f'{col}_median'] = float(np.median(values))

            # 2. 趋势特征 (1维/列)
            if len(values) > 1:
                trend = np.polyfit(np.arange(len(values)), values, 1)[0]
                features[f'{col}_trend'] = float(trend)

            # 3. 变化率特征 (2维/列)
            if len(values) > 1:
                features[f'{col}_change_rate'] = float(
                    (values[-1] - values[0]) / (abs(values[0]) + 1e-6)
                )
                features[f'{col}_diff_mean'] = float(np.mean(np.diff(values)))

            # 4. 高阶统计特征 (2维/列)
            if len(values) > 3:
                std_val = np.std(values) + 1e-6
                mean_val = np.mean(values)
                features[f'{col}_skew'] = float(
                    np.mean(((values - mean_val) / std_val) ** 3)
                )
                features[f'{col}_kurtosis'] = float(
                    np.mean(((values - mean_val) / std_val) ** 4) - 3
                )

            # 5. 异常特征 (3维/列)
            mean_val = np.mean(values)
            std_val = np.std(values) + 1e-6
            z_scores = np.abs((values - mean_val) / std_val)
            features[f'{col}_anomaly_count'] = float(np.sum(z_scores > 2.0))
            features[f'{col}_anomaly_ratio'] = float(np.sum(z_scores > 2.0) / len(values))
            features[f'{col}_max_zscore'] = float(np.max(z_scores))

        # 6. 压力空间特征 (3维)
        p_in_cols = [c for c in data_window.columns if 'pressure_in' in c]
        p_out_cols = [c for c in data_window.columns if 'pressure_out' in c]
        if p_in_cols and p_out_cols:
            p_in_vals = data_window[p_in_cols[0]].values
            p_out_vals = data_window[p_out_cols[0]].values
            p_diff = p_in_vals - p_out_vals
            features['pressure_diff_mean'] = float(np.mean(p_diff))
            features['pressure_diff_std'] = float(np.std(p_diff))
            features['pressure_diff_trend'] = float(
                np.polyfit(np.arange(len(p_diff)), p_diff, 1)[0]
            ) if len(p_diff) > 1 else 0.0

        # 7. 流量平衡特征 (4维)
        f_in_cols = [c for c in data_window.columns if 'flow_inlet' in c]
        f_out_cols = [c for c in data_window.columns if 'flow_outlet' in c]
        if f_in_cols and f_out_cols:
            f_in_vals = data_window[f_in_cols[0]].values
            f_out_vals = data_window[f_out_cols[0]].values
            f_balance = f_in_vals - f_out_vals
            features['flow_balance_mean'] = float(np.mean(f_balance))
            f_in_mean = np.mean(f_in_vals) + 1e-6
            features['flow_balance_ratio'] = float(np.mean(f_balance) / f_in_mean)
            features['flow_balance_trend'] = float(
                np.polyfit(np.arange(len(f_balance)), f_balance, 1)[0]
            ) if len(f_balance) > 1 else 0.0

        # 夜间最小流量偏差
        nmf_cols = [c for c in data_window.columns if 'night_min_flow' in c]
        if nmf_cols:
            nmf_vals = data_window[nmf_cols[0]].values
            nmf_mean = np.mean(nmf_vals)
            features['nmf_deviation'] = float(abs(nmf_mean - 5.0))

        # 8. 负压波特征 (1维)
        if p_in_cols:
            p_in_vals = data_window[p_in_cols[0]].values
            if len(p_in_vals) > 1:
                p_diffs = np.diff(p_in_vals)
                features['pressure_drop_rate'] = float(np.min(p_diffs))

        # 9. 声学关联特征 (1维)
        acou_cols = [c for c in data_window.columns if 'acoustic' in c]
        if acou_cols and p_in_cols:
            acou_vals = data_window[acou_cols[0]].values
            p_in_vals = data_window[p_in_cols[0]].values
            if len(acou_vals) > 1:
                features['acoustic_pressure_corr'] = float(
                    np.corrcoef(acou_vals, p_in_vals)[0, 1]
                )

        # 10. 多参数融合特征 (3维)
        if f_in_cols and f_out_cols and p_in_cols:
            f_balance = data_window[f_in_cols[0]].values - data_window[f_out_cols[0]].values
            p_in_vals = data_window[p_in_cols[0]].values

            if f_in_cols and f_out_cols:
                features['flow_pressure_corr'] = float(
                    np.corrcoef(f_balance, data_window[p_in_cols[0]].values)[0, 1]
                ) if len(f_balance) > 1 else 0.0

            temp_cols = [c for c in data_window.columns if 'temp' in c]
            if temp_cols:
                temp_vals = data_window[temp_cols[0]].values
                features['temp_pressure_corr'] = float(
                    np.corrcoef(temp_vals, p_in_vals)[0, 1]
                ) if len(temp_vals) > 1 else 0.0

            if acou_cols:
                acou_mean = np.mean(data_window[acou_cols[0]].values)
                features['leak_indicator'] = float(
                    abs(np.mean(f_balance)) * acou_mean
                )

        # 11. 声学总能量 (1维)
        if acou_cols:
            features['acoustic_mean_overall'] = float(
                np.mean(data_window[acou_cols[0]].values)
            )

        return features


def prepare_windowed_dataset(
    df: pd.DataFrame,
    window_size: int = 30,
    slide_step: int = 10,
    label_col: str = 'leak_label'
) -> Tuple[np.ndarray, np.ndarray, List[str], object]:
    """
    从时间序列数据准备带标签的窗口数据集

    Args:
        df: 原始数据 DataFrame
        window_size: 窗口大小
        slide_step: 滑动步长
        label_col: 标签列名

    Returns:
        X: 特征 numpy 数组
        y: 标签 numpy 数组
        feature_names: 特征名列表
        label_encoder: 标签编码器
    """
    from sklearn.preprocessing import LabelEncoder

    extractor = PipelineFeatureExtractor(window_size=window_size)

    feature_list = []
    label_list = []

    feature_cols = [
        col for col in df.columns
        if col not in ['timestamp', 'device_id', 'pipeline_id', label_col]
    ]

    for i in range(window_size, len(df), slide_step):
        window = df.iloc[i - window_size:i][feature_cols]
        label = df.iloc[i][label_col]

        features = extractor.extract_features(window)
        feature_list.append(features)
        label_list.append(label)

    X_df = pd.DataFrame(feature_list)
    y = np.array(label_list)

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    feature_names = list(X_df.columns)
    X = X_df.values.astype(np.float32)

    print(f'数据集准备完成:')
    print(f'  样本数：{len(X)}')
    print(f'  特征数：{X.shape[1]}')
    print(f'  标签类别：{label_encoder.classes_}')
    print(f'  各类别样本数:')
    for cls in label_encoder.classes_:
        count = np.sum(y == cls)
        print(f'    {cls}: {count}')

    return X, y_encoded, feature_names, label_encoder


if __name__ == '__main__':
    df = pd.read_csv(
        '/Users/gaoshine/projects/2026/mCoding/limix_pipeline_leak_detection/data/raw/pipeline_sensor_data.csv'
    )
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    X, y, features, le = prepare_windowed_dataset(df, window_size=30, slide_step=10)
    print(f'\n前 5 个特征：{features[:5]}')
    print(f'\n标签映射：{dict(zip(le.classes_, le.transform(le.classes_)))}')
    print(f'\n特征总数：{len(features)}')
