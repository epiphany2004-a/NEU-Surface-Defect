"""
模型评估脚本
计算Precision、Recall、F1-score等详细指标
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
import os
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import json
from typing import List, Dict, Tuple
from model import create_model
from train import DefectDataset, get_data_transforms


def load_model(model_path: str, num_classes: int, device: torch.device):
    """
    加载训练好的模型
    
    Args:
        model_path: 模型权重路径
        num_classes: 类别数量
        device: 设备
        
    Returns:
        加载的模型
    """
    model = create_model(num_classes=num_classes, pretrained=False, device=device)
    
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model


def evaluate_model(model: nn.Module, dataloader: DataLoader, 
                  device: torch.device, class_names: List[str]) -> Dict:
    """
    评估模型，计算详细指标
    
    Returns:
        包含所有指标的字典
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    # 转换为numpy数组
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # 计算准确率
    accuracy = np.mean(all_preds == all_labels)
    
    # 使用sklearn计算详细指标
    report = classification_report(
        all_labels, all_preds, 
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )
    
    # 混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    
    # 计算每个类别的Precision和Recall
    per_class_metrics = {}
    for i, class_name in enumerate(class_names):
        per_class_metrics[class_name] = {
            'precision': report[class_name]['precision'],
            'recall': report[class_name]['recall'],
            'f1-score': report[class_name]['f1-score'],
            'support': report[class_name]['support']
        }
    
    # 计算宏平均和加权平均
    macro_avg = {
        'precision': report['macro avg']['precision'],
        'recall': report['macro avg']['recall'],
        'f1-score': report['macro avg']['f1-score']
    }
    
    weighted_avg = {
        'precision': report['weighted avg']['precision'],
        'recall': report['weighted avg']['recall'],
        'f1-score': report['weighted avg']['f1-score']
    }
    
    results = {
        'accuracy': accuracy,
        'per_class_metrics': per_class_metrics,
        'macro_avg': macro_avg,
        'weighted_avg': weighted_avg,
        'confusion_matrix': cm.tolist(),
        'class_names': class_names
    }
    
    return results


def print_evaluation_results(results: Dict):
    """
    打印评估结果（格式化输出）
    """
    print("\n" + "="*60)
    print("模型评估结果")
    print("="*60)
    
    print(f"\n总体准确率: {results['accuracy']*100:.2f}%")
    
    print("\n" + "-"*60)
    print("各类别详细指标:")
    print("-"*60)
    print(f"{'类别':<20} {'Precision':<12} {'Recall':<12} {'F1-score':<12} {'Support':<10}")
    print("-"*60)
    
    for class_name, metrics in results['per_class_metrics'].items():
        print(f"{class_name:<20} "
              f"{metrics['precision']:<12.4f} "
              f"{metrics['recall']:<12.4f} "
              f"{metrics['f1-score']:<12.4f} "
              f"{int(metrics['support']):<10}")
    
    print("\n" + "-"*60)
    print("平均指标:")
    print("-"*60)
    print(f"宏平均 Precision: {results['macro_avg']['precision']:.4f}")
    print(f"宏平均 Recall:    {results['macro_avg']['recall']:.4f}")
    print(f"宏平均 F1-score:  {results['macro_avg']['f1-score']:.4f}")
    print()
    print(f"加权平均 Precision: {results['weighted_avg']['precision']:.4f}")
    print(f"加权平均 Recall:    {results['weighted_avg']['recall']:.4f}")
    print(f"加权平均 F1-score:  {results['weighted_avg']['f1-score']:.4f}")
    
    print("\n" + "="*60)
    print("工业场景分析:")
    print("="*60)
    print("在工业缺陷检测中，Recall（召回率）至关重要")
    print("漏检（把有缺陷的产品当成合格品）比误检后果更严重")
    print("建议重点关注各类别的Recall指标，确保关键缺陷不被遗漏")
    
    # 找出Recall最低的类别（需要改进）
    min_recall_class = min(
        results['per_class_metrics'].items(),
        key=lambda x: x[1]['recall']
    )
    print(f"\n⚠️  Recall最低的类别: {min_recall_class[0]} "
          f"(Recall: {min_recall_class[1]['recall']:.4f})")
    print("建议增加该类别样本或调整损失函数权重。")


def save_evaluation_results(results: Dict, save_path: str):
    """
    保存评估结果到JSON文件
    """
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n评估结果已保存到: {save_path}")


def main():
    """
    主评估函数
    """
    # 类别名称
    CLASS_NAMES = [
        'crazing',
        'inclusion',
        'patches',
        'pitted_surface',
        'rolled-in_scale',
        'scratches'
    ]
    
    # 配置
    MODEL_PATH = "checkpoints/best_model.pth"
    VAL_DIR = "validation/images"
    BATCH_SIZE = 32
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 检查模型文件
    if not os.path.exists(MODEL_PATH):
        print(f"错误: 模型文件不存在: {MODEL_PATH}")
        print("请先运行 train.py 训练模型")
        return
    
    # 加载模型
    print("加载模型...")
    model = load_model(MODEL_PATH, num_classes=len(CLASS_NAMES), device=device)
    
    # 数据加载
    _, val_transform = get_data_transforms()
    val_dataset = DefectDataset(VAL_DIR, CLASS_NAMES, val_transform, is_training=False)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    # 评估
    print("开始评估...")
    results = evaluate_model(model, val_loader, device, CLASS_NAMES)
    
    # 打印结果
    print_evaluation_results(results)
    
    # 保存结果
    save_evaluation_results(results, "evaluation_results.json")


if __name__ == "__main__":
    main()
