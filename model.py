"""
基于PyTorch的ResNet18迁移学习模型
用于工业金属表面缺陷识别（6分类任务）
"""
import torch
import torch.nn as nn
from torchvision import models
from typing import Optional


class DefectClassifier(nn.Module):
    """
    基于ResNet18的缺陷分类器
    使用迁移学习，只替换最后的全连接层
    """
    
    def __init__(self, num_classes: int = 6, pretrained: bool = True, 
                 freeze_backbone: bool = False):
        """
        初始化模型
        
        Args:
            num_classes: 分类数量（6类缺陷）
            pretrained: 是否使用ImageNet预训练权重
            freeze_backbone: 是否冻结backbone（用于微调策略）
        """
        super(DefectClassifier, self).__init__()
        
        # 加载预训练的ResNet18
        self.backbone = models.resnet18(pretrained=pretrained)
        
        # 获取特征维度
        num_ftrs = self.backbone.fc.in_features
        
        # 替换最后的全连接层为6分类
        self.backbone.fc = nn.Linear(num_ftrs, num_classes)
        
        # 可选：冻结backbone参数（用于分阶段训练）
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            # 只训练分类头
            for param in self.backbone.fc.parameters():
                param.requires_grad = True
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 (B, C, H, W)
            
        Returns:
            分类logits (B, num_classes)
        """
        return self.backbone(x)
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        提取特征（用于特征可视化或迁移学习）
        
        Args:
            x: 输入张量
            
        Returns:
            特征向量 (B, num_ftrs)
        """
        # 移除最后的全连接层，只提取特征
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        
        return x


def create_model(num_classes: int = 6, pretrained: bool = True, 
                device: Optional[torch.device] = None) -> DefectClassifier:
    """
    创建并返回模型实例
    
    Args:
        num_classes: 分类数量
        pretrained: 是否使用预训练权重
        device: 设备（CPU或CUDA）
        
    Returns:
        模型实例
    """
    model = DefectClassifier(num_classes=num_classes, pretrained=pretrained)
    
    if device is not None:
        model = model.to(device)
    
    return model


if __name__ == "__main__":
    # 测试模型
    print("测试模型创建...")
    
    # 创建模型
    model = create_model(num_classes=6, pretrained=True)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"可训练参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # 测试前向传播
    dummy_input = torch.randn(2, 3, 224, 224)  # batch_size=2
    output = model(dummy_input)
    print(f"输入形状: {dummy_input.shape}")
    print(f"输出形状: {output.shape}")
    print("✓ 模型测试通过")
