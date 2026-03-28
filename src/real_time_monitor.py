import sys
import time
import json
import os
import torch
import numpy as np
import pandas as pd
from collections import deque
from datetime import datetime
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.predictor import LimiXPredictor
from src.feature_extraction import PipelineFeatureExtractor
from src.leak_locator import LeakLocator

DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'config', 'cls_default_2M_retrieval.json'
)
DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'models', 'LimiX-2M.ckpt'
)

SENSOR_COLUMNS = [
    'pressure_in', 'pressure_out', 'flow_inlet',
    'flow_outlet', 'temperature', 'acoustic_rms', 'night_min_flow'
]

LEAK_LEVELS = {
    '正常': {'level': 0, 'name': '正常', 'cooldown': 0},
    '微泄漏': {'level': 1, 'name': '提示', 'cooldown': 300},
    '中度泄漏': {'level': 2, 'name': '预警', 'cooldown': 180},
    '大泄漏': {'level': 3, 'name': '报警', 'cooldown': 120},
    '阀门异常': {'level': 1, 'name': '提示', 'cooldown': 300},
}


class LeakAlarmStrategy:
    """智能报警策略"""

    def __init__(
        self,
        min_confidence: float = 0.7,
        alarm_duration_threshold: int = 3,
        base_cooldown: int = 60,
        level_cooldowns: Dict[str, int] = None,
    ):
        self.min_confidence = min_confidence
        self.alarm_duration_threshold = alarm_duration_threshold
        self.base_cooldown = base_cooldown
        self.level_cooldowns = level_cooldowns or {}

        self.alarm_counter = {}
        self.last_alarm_time = {}
        self.alarm_history = []
        self.prediction_count = 0

    def get_cooldown(self, leak_type: str) -> int:
        if leak_type in self.level_cooldowns:
            return self.level_cooldowns[leak_type]
        if leak_type in LEAK_LEVELS:
            return LEAK_LEVELS[leak_type].get('cooldown', self.base_cooldown)
        return self.base_cooldown

    def check_alarm(
        self,
        pred_class: str,
        confidence: float,
        pipeline_id: str = 'PL-A001',
    ) -> Optional[Dict]:
        """
        智能报警检查

        Args:
            pred_class: 预测的泄漏类型
            confidence: 置信度
            pipeline_id: 管道标识

        Returns:
            报警信息字典，如果无需报警返回 None
        """
        now = time.time()

        if confidence < self.min_confidence:
            if pipeline_id in self.alarm_counter:
                self.alarm_counter[pipeline_id] = 0
            return None

        if pred_class == '正常':
            if pipeline_id in self.alarm_counter:
                self.alarm_counter[pipeline_id] = 0
            return None

        cooldown = self.get_cooldown(pred_class)

        if (pipeline_id in self.last_alarm_time and
                now - self.last_alarm_time[pipeline_id] < cooldown):
            return None

        if pipeline_id not in self.alarm_counter:
            self.alarm_counter[pipeline_id] = 0

        self.alarm_counter[pipeline_id] += 1

        if self.alarm_counter[pipeline_id] >= self.alarm_duration_threshold:
            self.last_alarm_time[pipeline_id] = now
            reset_val = 0 if cooldown > 0 else self.alarm_duration_threshold
            self.alarm_counter[pipeline_id] = reset_val

            alarm = {
                'timestamp': datetime.now(),
                'pipeline_id': pipeline_id,
                'leak_type': pred_class,
                'confidence': confidence,
                'alarm_level': LEAK_LEVELS.get(pred_class, {}).get('level', 1),
                'alarm_name': LEAK_LEVELS.get(pred_class, {}).get('name', '提示'),
                'cooldown_seconds': cooldown,
            }

            self.alarm_history.append(alarm)
            return alarm

        return None

    def get_statistics(self) -> Dict:
        return {
            'total_predictions': self.prediction_count,
            'total_alarms': len(self.alarm_history),
            'unique_alarms': len(set(a['leak_type'] for a in self.alarm_history)),
            'recent_alarms': len([a for a in self.alarm_history if
                                 (time.time() - self.last_alarm_time.get(
                                     a['pipeline_id'], 0)) < 3600]),
        }


class RealTimeLeakMonitor:
    """实时泄漏监控系统"""

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        config_path: str = DEFAULT_CONFIG_PATH,
        X_train: np.ndarray = None,
        y_train: np.ndarray = None,
        label_encoder: object = None,
        scaler: object = None,
        window_size: int = 30,
        confidence_threshold: float = 0.7,
        device: torch.device = None,
        pipeline_length: float = 2000.0,
    ):
        with open(config_path, 'r') as f:
            inference_config = json.load(f)

        if device is None:
            device = torch.device(
                'cuda' if torch.cuda.is_available() else 'cpu'
            )

        self.device = device
        self.model = LimiXPredictor(
            device=device,
            model_path=model_path,
            inference_config=inference_config,
            mix_precision=True
        )

        self.label_encoder = label_encoder
        self.scaler = scaler
        self.window_size = window_size
        self.confidence_threshold = confidence_threshold

        self.buffer = deque(maxlen=window_size)

        self.alarm_strategy = LeakAlarmStrategy(
            min_confidence=confidence_threshold,
            alarm_duration_threshold=3,
            base_cooldown=60,
            level_cooldowns={},
        )

        self.feature_extractor = PipelineFeatureExtractor(window_size=window_size)

        self.X_train = X_train
        self.y_train = y_train

        self.leak_locator = LeakLocator(pipeline_length=pipeline_length)

        self.feature_cols = SENSOR_COLUMNS

        self.prediction_count = 0
        self.alarm_count = 0

        print(f'漏水监控器初始化完成')
        print(f'  设备：{device}')
        print(f'  窗口大小：{window_size}')
        print(f'  置信度阈值：{confidence_threshold}')
        print(f'  训练样本数：{len(X_train)}')
        print(f'  管段长度：{pipeline_length:.0f} m')

    def add_data_point(
        self,
        data_point: Dict,
    ) -> Tuple[Optional[str], float, Optional[Dict], Optional[Dict]]:
        """
        添加新的数据点并进行预测

        Args:
            data_point: 数据点字典

        Returns:
            (预测类型，置信度，报警信息，定位信息)
        """
        self.buffer.append(data_point)

        if len(self.buffer) < self.window_size:
            return None, 0.0, None, None

        window_df = pd.DataFrame(list(self.buffer))
        features = self.feature_extractor.extract_features(window_df)

        feature_names = sorted(features.keys())
        features_array = np.array([list(features[f] for f in feature_names)])
        features_normalized = self.scaler.transform(features_array)

        y_pred_proba = self.model.predict(
            self.X_train,
            self.y_train,
            features_normalized,
            task_type="Classification",
        )

        pred_class_idx = np.argmax(y_pred_proba, axis=1)[0]
        confidence = np.max(y_pred_proba, axis=1)[0]
        pred_class = self.label_encoder.inverse_transform([pred_class_idx])[0]

        self.prediction_count += 1
        self.alarm_strategy.prediction_count += 1

        if confidence < self.confidence_threshold:
            return pred_class, confidence, None, None

        pipeline_id = data_point.get('pipeline_id', 'PL-A001')
        alarm = self.alarm_strategy.check_alarm(pred_class, confidence, pipeline_id)

        leak_estimate = None
        if pred_class in ['微泄漏', '中度泄漏', '大泄漏']:
            estimated_flow_loss = self._estimate_leak_flow(window_df)
            leak_estimate = {
                'leak_type': pred_class,
                'estimated_flow_loss': round(float(estimated_flow_loss), 2),
                'estimated_percentage': round(
                    float(estimated_flow_loss / 50.0 * 100), 1
                ),
            }

        if alarm:
            loc_result = self.leak_locator.locate(window_df)
            leak_estimate['location'] = loc_result

            distance = loc_result.get('leak_distance_from_upstream')
            if distance is not None:
                alarm['leak_distance_m'] = round(distance, 1)

            self.alarm_count += 1

        return pred_class, confidence, alarm, leak_estimate

    def _estimate_leak_flow(self, window_df: pd.DataFrame) -> float:
        f_in = window_df.get('flow_inlet', []).values
        f_out = window_df.get('flow_outlet', []).values
        if len(f_in) == 0 or len(f_out) == 0:
            return 0.0
        return float(max(0, np.mean(f_in - f_out)))

    def get_statistics(self) -> Dict:
        return {
            'total_predictions': self.prediction_count,
            'total_alarms': self.alarm_count,
            'alarm_rate': self.alarm_count / max(1, self.prediction_count),
            'buffer_size': len(self.buffer),
            'alarm_history': self.alarm_strategy.get_statistics(),
        }

    def reset_buffer(self):
        self.buffer.clear()


if __name__ == '__main__':
    print('漏水监控模块加载成功')