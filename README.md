# 城市供水管网泄漏检测系统

基于 LimiX 数据大模型的实时供水管网泄漏检测与定位系统。

## 项目简介

本系统利用 LimiX 大模型对城市供水管网传感器数据进行分析，实现：
- **5 类泄漏检测**: 正常、微泄漏、中度泄漏、大泄漏、阀门异常
- **111 维特征工程**: 统计特征 + 领域特征深度融合
- **实时监控系统**: 连续数据流分析与智能报警
- **泄漏定位**: 基于压力波互相关的定位算法，精度±50-100m

## 快速开始

### 1. 环境准备

```bash
# 安装依赖
pip install torch>=2.0.0 numpy>=1.24.0 pandas>=2.0.0 scikit-learn>=1.3.0
```

### 2. 生成模拟数据

```bash
python data/generate_pipeline_data.py
```

### 3. 运行完整演示

```bash
python main.py
```

### 4. 仅运行测试

```bash
python test_detection.py
```

## 系统架构

```
┌─────────────────────────────────────────────┐
│  传感器数据采集 (7 维原始数据)               │
│  - pressure_in/out, flow_inlet/outlet       │
│  - temperature, acoustic_rms, night_min_flow│
└──────────────┬──────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────┐
│  特征提取模块 (111 维特征)                    │
│  - 42 维：通用统计特征                       │
│  - 14 维：变化率 + 差分                       │
│  - 14 维：偏度 + 峰度                        │
│  - 21 维：Z-score 异常统计                   │
│  - 7 维：线性趋势                           │
│  - 14 维：领域特征 (压力/流量/声学/融合)      │
└──────────────┬──────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────┐
│  LimiX 模型推理                              │
│  - 4 个估计器集成                           │
│  - 动态检索增强                            │
│  - 多分类输出 (5 类)                        │
└──────────────┬──────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────┐
│  实时监控 + 智能报警                         │
│  - 滑动窗口分析                            │
│  - 分级报警 (0-3 级)                        │
│  - 冷却期管理                              │
└──────────────┬──────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────┐
│  泄漏定位 (基于压力波时延差)                 │
│  - 互相关分析                              │
│  - 定位精度±50-100m                        │
└─────────────────────────────────────────────┘
```

## 数据格式

### 输入数据 (CSV)

| 列名 | 单位 | 说明 |
|------|------|------|
| timestamp | datetime | 时间戳 |
| pipeline_id | str | 管道标识 (如 PL-A001) |
| pressure_in | MPa | 上游入口压力 |
| pressure_out | MPa | 下游出口压力 |
| flow_inlet | m³/h | 入口流量 |
| flow_outlet | m³/h | 出口流量 |
| temperature | °C | 水温 |
| acoustic_rms | mV | 声学信号 RMS |
| night_min_flow | m³/h | 夜间最小流量 |
| leak_label | str | 泄漏标签 |

### 泄漏分类标准

| 标签 | 流量损失 | 特征表现 |
|------|---------|----------|
| 正常 | ~0% | 流量平衡，压力稳定 |
| 微泄漏 | <2% | 流量差略增，声学 12mV，NMF 上升 |
| 中度泄漏 | 2-5% | 压差增大，声学 35mV，流量失衡 |
| 大泄漏 | >5% | 压力骤降，声学 100mV，流量严重失衡 |
| 阀门异常 | ~0% | 压力波动，流量平衡，声学间歇 |

## 报警策略

| 等级 | 名称 | 泄漏类型 | 冷却期 |
|------|------|---------|--------|
| 0 | 正常 | 正常 | 无 |
| 1 | 提示 | 微泄漏/阀门异常 | 300 秒 |
| 2 | 预警 | 中度泄漏 | 180 秒 |
| 3 | 报警 | 大泄漏 | 120 秒 |

报警触发条件：
- 置信度 > 70%
- 连续检测 ≥ 3 次
- 超过冷却期

## 项目结构

```
limix_pipeline_leak_detection/
├── README.md                        # 项目说明
├── AGENTS.md                        # Agent 执行说明
├── main.py                          # 主入口 (完整流程)
├── test_detection.py               # 测试脚本
├── config/
│   ├── cls_default_2M_retrieval.json   # 带检索配置
│   └── cls_default_noretrieval.json    # 无检索配置
├── data/
│   ├── generate_pipeline_data.py   # 数据生成器
│   ├── raw/
│   │   └── pipeline_sensor_data.csv
│   └── processed/
├── models/
│   └── LimiX-2M.ckpt              # LimiX 预训练模型
├── src/
│   ├── __init__.py
│   ├── feature_extraction.py       # 111 维特征提取
│   ├── leak_locator.py             # 泄漏定位 (压力波)
│   └── real_time_monitor.py        # 实时监控
├── inference/                      # LimiX 推理引擎
│   ├── predictor.py
│   ├── preprocess.py
│   └── inference_method.py
├── utils/                          # 工具函数
│   ├── data_utils.py
│   ├── inference_utils.py
│   ├── loading.py
│   └── retrieval_utils.py
└── model/                          # LimiX 模型定义
    ├── encoders.py
    ├── layer.py
    └── transformer.py
```

## 环境变量

运行前需设置分布式环境：

```python
os.environ['RANK'] = '0'
os.environ['WORLD_SIZE'] = '1'
os.environ['MASTER_ADDR'] = '127.0.0.1'
os.environ['MASTER_PORT'] = '29500'
```

## 性能指标

- **准确率**: >95%
- **F1 分数 (Macro)**: >90%
- **推理延迟**: ~2 秒/样本
- **定位精度**: ±50-100m

## 配置说明

### 窗口参数

- `WINDOW_SIZE = 30`: 滑动窗口大小 (分钟)
- `SLIDE_STEP = 10`: 滑动步长 (分钟)

### 置信度阈值

修改 `real_time_monitor.py` 中的 `confidence_threshold`:

```python
confidence_threshold = 0.7  # 默认 70%
```

### 管段参数

- `PIPELINE_LENGTH = 2000.0`: 管段长度 (米)
- `WAVE_SPEED = 1100.0`: 压力波传播速度 (m/s)

## 常见问题

### Q1: 数据文件不存在？

```bash
python data/generate_pipeline_data.py
```

### Q2: 特征维度为何是 111 维？

管道场景在通用 80 维特征基础上扩展了 14 维领域特征：
- 压力空间特征 (3 维)
- 流量平衡特征 (5 维)
- 负压波特征 (1 维)
- 声学关联特征 (1 维)
- 多参数融合特征 (3 维)
- 声学总能量 (1 维)

### Q3: 如何调整报警灵敏度？

修改 `src/real_time_monitor.py`:
```python
monitor.confidence_threshold = 0.6  # 降低阈值更敏感
monitor.alarm_strategy.alarm_duration_threshold = 2  # 减少连续检测次数
```

### Q4: 定位精度受什么影响？

定位精度取决于：
- 压力传感器部署间距
- 采样频率
- 压力波传播速度的准确性

公式：`leak_pos = (L - v × dt) / 2`

### Q5: 支持实时数据流吗？

是的，使用 `RealTimeLeakMonitor`:

```python
monitor = RealTimeLeakMonitor(...)
while True:
    data_point = get_sensor_data()
    pred, conf, alarm, loc = monitor.add_data_point(data_point)
    if alarm:
        send_alert(alarm, loc)
```

## 依赖版本

- Python >= 3.8
- torch >= 2.0.0
- numpy >= 1.24.0
- pandas >= 2.0.0
- scikit-learn >= 1.3.0

## 许可证

MIT License

## 贡献

欢迎提交 Issue 和 Pull Request!

---

**注意**: 本项目仅供研究和演示使用。实际部署前请进行充分验证和标定。
