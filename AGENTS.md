# AGENTS.md - 城市供水管网泄漏检测系统

## 运行命令

### 数据生成
```bash
python data/generate_pipeline_data.py  # 生成 1000 条模拟数据
```

### 主程序（完整演示）
```bash
python main.py  # 数据加载 + 推理 + 实时监控 + 泄漏定位
```

### 测试脚本
```bash
python test_detection.py  # 仅推理和评估
```

### 特征提取测试
```bash
python -m src.feature_extraction
```

## 配置路径

- 数据：`data/raw/pipeline_sensor_data.csv`
- 模型：`models/LimiX-2M.ckpt`
- 配置：`config/cls_default_2M_retrieval.json`

## 特征工程

### 111 维特征体系

| 类别 | 维度 | 说明 |
|------|------|------|
| 通用统计特征 | 42 维 | 7 个传感器的 mean/std/min/max/range/median |
| 趋势特征 | 7 维 | 线性拟合斜率 |
| 变化率特征 | 14 维 | 变化率 + 差分均值 |
| 高阶统计特征 | 14 维 | 偏度 + 峰度 |
| 异常特征 | 21 维 | Z-score 异常点统计 |
| 压力空间特征 | 3 维 | 上下游压差 |
| 流量平衡特征 | 5 维 | 进出口流量差 |
| 负压波特征 | 1 维 | 压力突降速率 |
| 声学关联特征 | 1 维 | 声学 - 压力相关性 |
| 多参数融合 | 3 维 | 综合泄漏指数 |
| 声学总能量 | 1 维 | 声学 RMS 均值 |

## 环境变量（必需）

```python
os.environ['RANK'] = '0'
os.environ['WORLD_SIZE'] = '1'
os.environ['MASTER_ADDR'] = '127.0.0.1'
os.environ['MASTER_PORT'] = '29500'
```

## 项目结构

```
limix_pipeline_leak_detection/
├── main.py                          # 主入口
├── test_detection.py               # 测试脚本
├── AGENTS.md                       # 本文件
├── config/
│   ├── cls_default_2M_retrieval.json
│   └── cls_default_noretrieval.json
├── data/
│   ├── generate_pipeline_data.py   # 数据生成
│   ├── raw/
│   │   └── pipeline_sensor_data.csv
│   └── processed/
├── models/
│   └── LimiX-2M.ckpt
├── src/
│   ├── __init__.py
│   ├── feature_extraction.py       # 111 维特征提取
│   ├── leak_locator.py             # 泄漏定位
│   └── real_time_monitor.py        # 实时监控
├── inference/                      # LimiX 推理
│   ├── predictor.py
│   ├── preprocess.py
│   └── inference_method.py
├── utils/                          # 工具
│   ├── data_utils.py
│   ├── inference_utils.py
│   ├── loading.py
│   └── retrieval_utils.py
└── model/                          # LimiX 模型定义
    ├── encoders.py
    ├── layer.py
    └── transformer.py
```

## 数据列说明

| 列名 | 单位 | 说明 |
|------|------|------|
| timestamp | datetime | 时间戳 |
| pipeline_id | str | 管道标识 (PL-A001) |
| pressure_in | MPa | 上游入口压力 |
| pressure_out | MPa | 下游出口压力 |
| flow_inlet | m³/h | 入口流量 |
| flow_outlet | m³/h | 出口流量 |
| temperature | °C | 水温 |
| acoustic_rms | mV | 声学信号 RMS |
| night_min_flow | m³/h | 夜间最小流量 |
| leak_label | str | 泄漏标签 |

## 泄漏分类

| 标签 | 流量损失 | 数据特征 |
|------|---------|----------|
| 正常 | ~0% | 流量平衡，压力稳定 |
| 微泄漏 | <2% | 流量差略增，声学 12mV，NMF 上升 |
| 中度泄漏 | 2-5% | 压差增大，声学 35mV，流量失衡 |
| 大泄漏 | >5% | 压力骤降，声学 100mV，流量严重失衡 |
| 阀门异常 | ~0% | 压力波动，流量平衡，声学间歇 |

## 报警等级

| 等级 | 泄漏类型 | 冷却期 (秒) |
|------|---------|-----------|
| 0 | 正常 | 无 |
| 1 提示 | 微泄漏/阀门异常 | 300 |
| 2 预警 | 中度泄漏 | 180 |
| 3 报警 | 大泄漏 | 120 |

## 依赖

torch >= 2.0.0
numpy >= 1.24.0
pandas >= 2.0.0
scikit-learn >= 1.3.0

## 常见问题

### Q1: 数据文件不存在？
A: 运行 `python data/generate_pipeline_data.py`

### Q2: 特征数量是 111 维而不是 80 维？
A: 管道场景扩展了 14 维领域特征

### Q3: 如何调整报警阈值？
A: 修改 `real_time_monitor.py` 中的 `confidence_threshold`

### Q4: 定位功能精度？
A: 基于互相关时延差，取决于压力传感器部署间距

## 性能预期

- 准确率：>95%
- 推理延迟：~2 秒
- 定位精度：±50-100m
