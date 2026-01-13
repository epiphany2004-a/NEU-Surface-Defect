"""
配置文件
用于统一管理项目配置
"""
import os
from typing import List

# 类别名称
CLASS_NAMES: List[str] = [
    'crazing',           # 龟裂
    'inclusion',         # 夹杂
    'patches',           # 斑块
    'pitted_surface',    # 麻面
    'rolled-in_scale',   # 氧化铁皮压入
    'scratches'          # 划痕
]

# 数据路径
TRAIN_DIR = "train/images"
VAL_DIR = "validation/images"

# 模型配置
MODEL_PATH = "checkpoints/best_model.pth"
NUM_CLASSES = len(CLASS_NAMES)
PRETRAINED = True

# 训练配置
NUM_EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001
USE_WEIGHTED_SAMPLER = True
USE_CLASS_WEIGHTS = True

# 图像配置
IMAGE_SIZE = (224, 224)
NORMALIZE_MEAN = [0.485, 0.456, 0.406]  # ImageNet均值
NORMALIZE_STD = [0.229, 0.224, 0.225]   # ImageNet标准差

# Redis配置
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
REDIS_DB = int(os.getenv("REDIS_DB", 0))
REDIS_TTL = 3600  # 缓存过期时间（秒）

# API配置
API_HOST = "0.0.0.0"
API_PORT = 8000
