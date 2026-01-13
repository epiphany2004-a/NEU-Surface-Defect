"""
模型训练脚本
包含数据增强、样本不均衡处理、训练循环等
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
import os
import numpy as np
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import json
from model import create_model
from preprocess import preprocess_for_training


class DefectDataset(Dataset):
    """
    缺陷数据集类
    """
    
    def __init__(self, data_dir: str, class_names: List[str], 
                 transform: Optional[transforms.Compose] = None,
                 is_training: bool = True):
        """
        Args:
            data_dir: 数据目录（包含各个类别子文件夹）
            class_names: 类别名称列表
            transform: 数据增强变换
            is_training: 是否为训练模式
        """
        self.data_dir = data_dir
        self.class_names = class_names
        self.transform = transform
        self.is_training = is_training
        
        # 收集所有图片路径和标签
        self.samples = []
        self.labels = []
        
        for class_idx, class_name in enumerate(class_names):
            class_dir = os.path.join(data_dir, class_name)
            if not os.path.exists(class_dir):
                continue
            
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(class_dir, img_name)
                    self.samples.append(img_path)
                    self.labels.append(class_idx)
        
        print(f"加载了 {len(self.samples)} 张图片，{len(class_names)} 个类别")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path = self.samples[idx]
        label = self.labels[idx]
        
        # 读取图片
        img = Image.open(img_path).convert('RGB')
        
        # 应用数据增强
        if self.transform:
            img = self.transform(img)
        
        return img, label


def get_data_transforms():
    """
    获取数据增强变换
    """
    # 训练时的数据增强
    train_transform = transforms.Compose([
        transforms.RandomRotation(15),  # 随机旋转
        transforms.RandomHorizontalFlip(p=0.5),  # 水平翻转
        transforms.RandomVerticalFlip(p=0.3),  # 垂直翻转
        transforms.ColorJitter(brightness=0.2, contrast=0.2),  # 颜色抖动
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])  # ImageNet标准化
    ])
    
    # 验证时只做标准化
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform


def calculate_class_weights(labels: List[int], num_classes: int) -> torch.Tensor:
    """
    计算类别权重（用于处理样本不均衡）
    
    Args:
        labels: 所有样本的标签列表
        num_classes: 类别数量
        
    Returns:
        每个类别的权重
    """
    # 统计每个类别的样本数
    class_counts = np.bincount(labels, minlength=num_classes)
    
    # 计算权重：总样本数 / (类别数 * 该类样本数)
    total_samples = len(labels)
    weights = total_samples / (num_classes * class_counts)
    
    # 归一化权重
    weights = weights / weights.sum() * num_classes
    
    return torch.FloatTensor(weights)


def create_weighted_sampler(labels: List[int], num_classes: int) -> WeightedRandomSampler:
    """
    创建加权随机采样器（解决样本不均衡）
    """
    weights = calculate_class_weights(labels, num_classes)
    
    # 为每个样本分配权重
    sample_weights = [weights[label] for label in labels]
    
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    return sampler


def train_epoch(model: nn.Module, dataloader: DataLoader, 
               criterion: nn.Module, optimizer: optim.Optimizer,
               device: torch.device) -> Tuple[float, float]:
    """
    训练一个epoch
    
    Returns:
        (平均损失, 准确率)
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc="训练中")
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        # 前向传播
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 统计
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # 更新进度条
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100 * correct / total:.2f}%'
        })
    
    avg_loss = running_loss / len(dataloader)
    accuracy = 100 * correct / total
    
    return avg_loss, accuracy


def validate(model: nn.Module, dataloader: DataLoader, 
            criterion: nn.Module, device: torch.device) -> Tuple[float, float]:
    """
    验证模型
    
    Returns:
        (平均损失, 准确率)
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="验证中"):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    avg_loss = running_loss / len(dataloader)
    accuracy = 100 * correct / total
    
    return avg_loss, accuracy


def train_model(train_dir: str, val_dir: str, 
               class_names: List[str],
               num_epochs: int = 20,
               batch_size: int = 32,
               learning_rate: float = 0.001,
               use_weighted_sampler: bool = True,
               use_class_weights: bool = True,
               save_dir: str = "checkpoints"):
    """
    完整的训练流程
    """
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 数据变换
    train_transform, val_transform = get_data_transforms()
    
    # 数据集
    train_dataset = DefectDataset(train_dir, class_names, train_transform, is_training=True)
    val_dataset = DefectDataset(val_dir, class_names, val_transform, is_training=False)
    
    # 数据加载器
    if use_weighted_sampler:
        # 使用加权采样器处理样本不均衡
        sampler = create_weighted_sampler(train_dataset.labels, len(class_names))
        train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                                sampler=sampler, num_workers=4)
    else:
        train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                                shuffle=True, num_workers=4)
    
    val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                          shuffle=False, num_workers=4)
    
    # 模型
    model = create_model(num_classes=len(class_names), pretrained=True, device=device)
    
    # 损失函数（带类别权重）
    if use_class_weights:
        class_weights = calculate_class_weights(train_dataset.labels, len(class_names))
        class_weights = class_weights.to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print(f"使用类别权重: {class_weights.cpu().numpy()}")
    else:
        criterion = nn.CrossEntropyLoss()
    
    # 优化器
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    
    # 训练历史
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }
    
    best_val_acc = 0.0
    
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    
    # 训练循环
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 50)
        
        # 训练
        train_loss, train_acc = train_epoch(model, train_loader, criterion, 
                                           optimizer, device)
        
        # 验证
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # 更新学习率
        scheduler.step()
        
        # 记录历史
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.2f}%")
        print(f"验证损失: {val_loss:.4f}, 验证准确率: {val_acc:.2f}%")
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'class_names': class_names
            }, os.path.join(save_dir, 'best_model.pth'))
            print(f"✓ 保存最佳模型 (验证准确率: {val_acc:.2f}%)")
    
    # 保存训练历史
    with open(os.path.join(save_dir, 'history.json'), 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    
    print(f"\n训练完成！最佳验证准确率: {best_val_acc:.2f}%")
    
    return model, history


if __name__ == "__main__":
    # 类别名称（NEU-DET数据集的6个类别）
    CLASS_NAMES = [
        'crazing',           # 龟裂
        'inclusion',         # 夹杂
        'patches',           # 斑块
        'pitted_surface',    # 麻面
        'rolled-in_scale',   # 氧化铁皮压入
        'scratches'          # 划痕
    ]
    
    # 训练参数
    TRAIN_DIR = "train/images"
    VAL_DIR = "validation/images"
    
    # 开始训练
    model, history = train_model(
        train_dir=TRAIN_DIR,
        val_dir=VAL_DIR,
        class_names=CLASS_NAMES,
        num_epochs=20,
        batch_size=32,
        learning_rate=0.001,
        use_weighted_sampler=True,  # 使用加权采样器
        use_class_weights=True,     # 使用类别权重
        save_dir="checkpoints"
    )
