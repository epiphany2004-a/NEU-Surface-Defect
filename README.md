# 基于深度学习的工业金属表面缺陷识别系统

## 项目简介

本项目是一个完整的工业视觉缺陷检测系统，使用深度学习技术自动识别金属表面的6类缺陷。系统采用PyTorch构建模型，FastAPI提供API服务，Redis作为缓存层，实现了从数据预处理到模型部署的完整流程。

## 技术栈

- **深度学习**: PyTorch, ResNet18 (迁移学习)
- **图像处理**: NumPy, OpenCV, PIL
- **Web框架**: FastAPI (异步API)
- **缓存**: Redis
- **评估指标**: Precision, Recall, F1-score

## 项目结构

```
.
├── preprocess.py          # NumPy图像预处理模块
├── model.py               # ResNet18模型定义
├── train.py               # 模型训练脚本
├── evaluate.py            # 模型评估脚本
├── api.py                 # FastAPI接口 + Redis缓存
├── requirements.txt       # 依赖包
├── README.md              # 项目说明
├── train/                 # 训练数据
│   └── images/
│       ├── crazing/
│       ├── inclusion/
│       ├── patches/
│       ├── pitted_surface/
│       ├── rolled-in_scale/
│       └── scratches/
└── validation/            # 验证数据
    └── images/
        └── [同上结构]
```

## 缺陷类别

系统可识别以下6类缺陷：

1. **Crazing** (龟裂)
2. **Inclusion** (夹杂)
3. **Patches** (斑块)
4. **Pitted Surface** (麻面)
5. **Rolled-in Scale** (氧化铁皮压入)
6. **Scratches** (划痕)

## 快速开始

### 1. 环境配置

```bash
# 安装依赖
pip install -r requirements.txt
```

### 2. 数据准备

使用NEU-DET数据集，将数据按以下结构组织：

```
train/images/
  ├── crazing/
  ├── inclusion/
  ├── patches/
  ├── pitted_surface/
  ├── rolled-in_scale/
  └── scratches/

validation/images/
  └── [同上结构]
```

**注意**: 由于数据集文件较大，GitHub仓库中不包含数据集文件。请从以下方式获取：
- 搜索 "NEU surface defect database" 下载官方数据集
- 或使用其他公开的工业缺陷检测数据集
- 下载后解压到项目根目录，确保目录结构如上所示

### 3. 模型训练

```bash
python train.py
```

训练参数可在 `train.py` 中调整：
- `num_epochs`: 训练轮数（默认20）
- `batch_size`: 批次大小（默认32）
- `learning_rate`: 学习率（默认0.001）
- `use_weighted_sampler`: 是否使用加权采样器处理样本不均衡
- `use_class_weights`: 是否使用类别权重

训练完成后，模型会保存在 `checkpoints/best_model.pth`。

### 4. 模型评估

```bash
python evaluate.py
```

评估脚本会计算：
- 总体准确率
- 各类别的Precision、Recall、F1-score
- 混淆矩阵
- 宏平均和加权平均指标

在工业场景下，Recall（召回率）至关重要，因为漏检（把有缺陷的产品当成合格品）比误检后果更严重。

### 5. 启动API服务

#### 5.1 启动Redis（可选）

```bash
# Windows
redis-server

# Linux/Mac
sudo systemctl start redis
```

#### 5.2 启动FastAPI服务

```bash
python api.py
```

或使用uvicorn：

```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

服务启动后，访问 http://localhost:8000/docs 查看API文档。
前端展示
<img width="1340" height="980" alt="image" src="https://github.com/user-attachments/assets/022cc4f0-0aee-42d7-b13c-41416612a11a" />


### 6. API使用示例

#### 单张图片检测

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@test_image.jpg" \
  -F "item_id=part_001"
```

#### 查询检测结果（从Redis）

```bash
curl "http://localhost:8000/result/part_001"
```

#### 健康检查

```bash
curl "http://localhost:8000/health"
```

## 核心特性

### 1. NumPy高效图像预处理

`preprocess.py` 使用NumPy进行图像预处理：
- 灰度转换
- CLAHE对比度增强（矩阵实现）
- 图像归一化
- 批量处理

利用NumPy的向量化操作，比逐像素循环快百倍。

### 2. 迁移学习

使用预训练的ResNet18模型，只替换最后的全连接层：
- 快速收敛
- 高准确率
- 适合工业部署（轻量级、推理快）

### 3. 样本不均衡处理

- **WeightedRandomSampler**: 加权随机采样
- **类别权重**: 在损失函数中调整权重
- **数据增强**: 随机旋转、翻转、颜色抖动

### 4. 完整的评估指标

不仅看准确率，还关注：
- **Precision** (精确率)
- **Recall** (召回率) - 工业场景最关键
- **F1-score** (调和平均)

### 5. 高性能部署

- **FastAPI**: 异步处理，高并发
- **Redis缓存**: 
  - 缓存检测结果（Key: 零件ID）
  - 降低IO延迟
  - 支持结果查询


