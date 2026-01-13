"""
图像预处理模块
使用NumPy进行图像矩阵操作和预处理
"""
import cv2
import numpy as np
from typing import Tuple, Optional


def read_image(image_path: str) -> np.ndarray:
    """
    使用OpenCV读取图片，返回NumPy数组
    
    Args:
        image_path: 图片路径
        
    Returns:
        BGR格式的NumPy数组 (H, W, 3)
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"无法读取图片: {image_path}")
    return img


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """
    将BGR图像转换为灰度图
    
    Args:
        img: BGR格式图像 (H, W, 3)
        
    Returns:
        灰度图像 (H, W)
    """
    # 使用OpenCV的转换（内部也是NumPy优化）
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return gray


def clahe_enhancement(img: np.ndarray, clip_limit: float = 2.0, 
                     tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """
    使用CLAHE（对比度受限的自适应直方图均衡化）增强对比度
    
    Args:
        img: 输入图像（灰度或BGR）
        clip_limit: 对比度限制阈值
        tile_grid_size: 网格大小
        
    Returns:
        增强后的图像
    """
    # 如果是彩色图像，转换为灰度
    if len(img.shape) == 3:
        img = to_grayscale(img)
    
    # 创建CLAHE对象
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    
    # 应用CLAHE（底层使用NumPy矩阵操作）
    enhanced = clahe.apply(img)
    
    return enhanced


def normalize_image(img: np.ndarray, target_range: Tuple[float, float] = (0.0, 1.0)) -> np.ndarray:
    """
    图像归一化 - 将像素值缩放到指定范围
    
    Args:
        img: 输入图像（可以是uint8或float）
        target_range: 目标范围 (min, max)，默认(0.0, 1.0)
        
    Returns:
        归一化后的图像（float类型）
    """
    # 转换为float类型
    img_float = img.astype(np.float32)
    
    # 获取当前像素值范围
    img_min = np.min(img_float)
    img_max = np.max(img_float)
    
    # 避免除零
    if img_max == img_min:
        return np.full_like(img_float, target_range[0], dtype=np.float32)
    
    # 归一化到0-1范围（使用NumPy向量化操作）
    normalized = (img_float - img_min) / (img_max - img_min)
    
    # 缩放到目标范围
    target_min, target_max = target_range
    normalized = normalized * (target_max - target_min) + target_min
    
    return normalized


def standard_normalize(img: np.ndarray) -> np.ndarray:
    """
    标准归一化：将像素值除以255.0（最常见的深度学习预处理方式）
    
    Args:
        img: 输入图像（uint8格式，0-255）
        
    Returns:
        归一化后的图像（float32，0-1范围）
    """
    # 使用NumPy的向量化除法，一次性处理整个矩阵
    normalized = img.astype(np.float32) / 255.0
    return normalized


def resize_image(img: np.ndarray, target_size: Tuple[int, int], 
                interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
    """
    调整图像大小（使用NumPy兼容的OpenCV函数）
    
    Args:
        img: 输入图像
        target_size: 目标尺寸 (width, height)
        interpolation: 插值方法
        
    Returns:
        调整大小后的图像
    """
    resized = cv2.resize(img, target_size, interpolation=interpolation)
    return resized


def preprocess_for_training(image_path: str, target_size: Tuple[int, int] = (224, 224),
                           use_clahe: bool = False, use_grayscale: bool = False) -> np.ndarray:
    """
    完整的训练预处理流程
    
    Args:
        image_path: 图片路径
        target_size: 目标尺寸
        use_clahe: 是否使用CLAHE增强
        use_grayscale: 是否转换为灰度图
        
    Returns:
        预处理后的图像（归一化到0-1，float32类型）
    """
    # 1. 读取图片（返回NumPy数组）
    img = read_image(image_path)
    
    # 2. 转换为灰度图（如果需要）
    if use_grayscale or use_clahe:
        img = to_grayscale(img)
        # 如果是灰度图，需要添加通道维度以保持一致性
        if len(img.shape) == 2:
            img = np.expand_dims(img, axis=2)
    
    # 3. CLAHE对比度增强（如果需要）
    if use_clahe:
        # CLAHE需要2D输入
        img_2d = img.squeeze() if len(img.shape) == 3 else img
        enhanced = clahe_enhancement(img_2d)
        img = np.expand_dims(enhanced, axis=2) if len(enhanced.shape) == 2 else enhanced
    
    # 4. 调整大小
    if len(img.shape) == 3:
        img = resize_image(img, target_size)
    else:
        img = resize_image(img, target_size)
    
    # 5. 归一化到0-1范围（深度学习标准预处理）
    img = standard_normalize(img)
    
    return img


def batch_preprocess(image_paths: list, target_size: Tuple[int, int] = (224, 224),
                    use_clahe: bool = False, use_grayscale: bool = False) -> np.ndarray:
    """
    批量预处理图像
    
    Args:
        image_paths: 图片路径列表
        target_size: 目标尺寸
        use_clahe: 是否使用CLAHE
        use_grayscale: 是否使用灰度图
        
    Returns:
        批量图像数组 (N, H, W, C)
    """
    processed_images = []
    
    for img_path in image_paths:
        img = preprocess_for_training(img_path, target_size, use_clahe, use_grayscale)
        processed_images.append(img)
    
    # 使用NumPy的stack函数将列表转换为数组（向量化操作）
    batch = np.stack(processed_images, axis=0)
    
    return batch


if __name__ == "__main__":
    # 测试代码
    import os
    
    # 测试单张图片预处理
    test_image_path = "train/images/scratches/scratches_1.jpg"
    if os.path.exists(test_image_path):
        print("测试图像预处理...")
        processed = preprocess_for_training(test_image_path, use_clahe=True, use_grayscale=True)
        print(f"预处理后图像形状: {processed.shape}")
        print(f"像素值范围: [{np.min(processed):.3f}, {np.max(processed):.3f}]")
        print("✓ 预处理测试通过")
    else:
        print("测试图片不存在，跳过测试")
