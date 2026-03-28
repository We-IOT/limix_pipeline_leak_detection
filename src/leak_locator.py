#!/usr/bin/env python
"""
管道泄漏定位模块

基于上下游压力波互相关时延差估算泄漏位置。
原理：泄漏发生时产生负压波向两端传播，通过计算到达上下游测点的时延差，
结合压力波传播速度（水中约1100m/s）估算泄漏点距上游的距离。

公式：leak_pos = (L - v * dt) / 2
  - L: 管段长度 (m)
  - v: 压力波传播速度 (m/s)
  - dt: 压力波到达上下游的时延差 (s)
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple


WAVE_SPEED_WATER = 1100.0


class LeakLocator:
    """泄漏定位器"""

    def __init__(
        self,
        pipeline_length: float = 2000.0,
        wave_speed: float = WAVE_SPEED_WATER,
        upstream_col: str = 'pressure_in',
        downstream_col: str = 'pressure_out',
        sampling_interval: float = 60.0,
        detection_threshold: float = 3.0,
    ):
        """
        Args:
            pipeline_length: 管段长度 (m)
            wave_speed: 压力波传播速度 (m/s)，水中约1100
            upstream_col: 上游压力列名
            downstream_col: 下游压力列名
            sampling_interval: 采样间隔 (s)
            detection_threshold: Z-score 突变检测阈值
        """
        self.pipeline_length = pipeline_length
        self.wave_speed = wave_speed
        self.upstream_col = upstream_col
        self.downstream_col = downstream_col
        self.sampling_interval = sampling_interval
        self.detection_threshold = detection_threshold

    def _detect_pressure_drop(
        self, pressure: np.ndarray
    ) -> Tuple[Optional[int], float]:
        """
        检测压力突变点

        Args:
            pressure: 压力时序数据

        Returns:
            (突变点索引, 突变幅度)
        """
        if len(pressure) < 3:
            return None, 0.0

        diffs = np.diff(pressure)
        mean_diff = np.mean(diffs)
        std_diff = np.std(diffs) + 1e-8
        z_scores = (diffs - mean_diff) / std_diff

        drop_indices = np.where(z_scores < -self.detection_threshold)[0]

        if len(drop_indices) == 0:
            return None, 0.0

        idx = drop_indices[np.argmin(z_scores[drop_indices])]
        magnitude = abs(diffs[idx])

        return idx, magnitude

    def _cross_correlation_delay(
        self,
        upstream: np.ndarray,
        downstream: np.ndarray,
    ) -> Tuple[float, float]:
        """
        通过互相关函数计算上下游压力波时延差

        Args:
            upstream: 上游压力时序
            downstream: 下游压力时序

        Returns:
            (时延差(样本数), 互相关峰值)
        """
        up = upstream - np.mean(upstream)
        down = downstream - np.mean(downstream)

        up_std = np.std(up) + 1e-8
        down_std = np.std(down) + 1e-8
        up = up / up_std
        down = down / down_std

        n = len(up)
        max_lag = min(n // 2, 50)

        best_lag = 0
        best_corr = -1.0

        for lag in range(-max_lag, max_lag + 1):
            if lag >= 0:
                corr = np.mean(up[lag:] * down[:n - lag]) if lag < n else 0.0
            else:
                corr = np.mean(up[:n + lag] * down[-lag:]) if n + lag > 0 else 0.0

            if corr > best_corr:
                best_corr = corr
                best_lag = lag

        return float(best_lag), best_corr

    def locate(
        self,
        data_window: pd.DataFrame,
    ) -> Dict:
        """
        定位泄漏点

        Args:
            data_window: 包含上下游压力的 DataFrame

        Returns:
            定位结果字典
        """
        if self.upstream_col not in data_window.columns:
            return self._empty_result('缺少上游压力数据')
        if self.downstream_col not in data_window.columns:
            return self._empty_result('缺少下游压力数据')

        upstream = data_window[self.upstream_col].values
        downstream = data_window[self.downstream_col].values

        up_drop_idx, up_magnitude = self._detect_pressure_drop(upstream)
        down_drop_idx, down_magnitude = self._detect_pressure_drop(downstream)

        if up_drop_idx is None and down_drop_idx is None:
            return self._empty_result('未检测到压力突变')

        lag_samples, corr_peak = self._cross_correlation_delay(upstream, downstream)

        dt_seconds = lag_samples * self.sampling_interval

        leak_distance = (self.pipeline_length - self.wave_speed * dt_seconds) / 2.0

        leak_distance = np.clip(leak_distance, 0, self.pipeline_length)

        magnitude = max(up_magnitude, down_magnitude)
        confidence = min(corr_peak, 1.0) * min(magnitude / 0.05, 1.0)

        return {
            'detected': True,
            'leak_distance_from_upstream': round(float(leak_distance), 1),
            'leak_distance_from_downstream': round(
                float(self.pipeline_length - leak_distance), 1
            ),
            'pipeline_length': self.pipeline_length,
            'time_delay_samples': lag_samples,
            'time_delay_seconds': round(dt_seconds, 4),
            'wave_speed': self.wave_speed,
            'correlation_peak': round(float(corr_peak), 4),
            'pressure_drop_magnitude': round(float(magnitude), 6),
            'confidence': round(float(confidence), 4),
            'upstream_drop_index': up_drop_idx,
            'downstream_drop_index': down_drop_idx,
            'message': '定位成功',
        }

    def _empty_result(self, message: str) -> Dict:
        return {
            'detected': False,
            'leak_distance_from_upstream': None,
            'leak_distance_from_downstream': None,
            'pipeline_length': self.pipeline_length,
            'time_delay_samples': None,
            'time_delay_seconds': None,
            'wave_speed': self.wave_speed,
            'correlation_peak': None,
            'pressure_drop_magnitude': None,
            'confidence': 0.0,
            'upstream_drop_index': None,
            'downstream_drop_index': None,
            'message': message,
        }

    def format_result(self, result: Dict) -> str:
        """格式化定位结果为可读字符串"""
        if not result['detected']:
            return f"泄漏定位：{result['message']}"

        lines = [
            "泄漏定位结果：",
            f"  距上游：{result['leak_distance_from_upstream']:.1f} m",
            f"  距下游：{result['leak_distance_from_downstream']:.1f} m",
            f"  管段长度：{result['pipeline_length']:.0f} m",
            f"  时延差：{result['time_delay_samples']:.0f} 样本 ({result['time_delay_seconds']:.4f} s)",
            f"  互相关峰值：{result['correlation_peak']:.4f}",
            f"  压降幅度：{result['pressure_drop_magnitude']:.6f} MPa",
            f"  定位置信度：{result['confidence']:.4f}",
        ]
        return '\n'.join(lines)
