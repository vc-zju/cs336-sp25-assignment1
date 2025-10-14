#!/usr/bin/env python3
"""
诊断数据和模型配置不匹配的问题
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'cs336_basics'))

import torch
import numpy as np
from cs336_basics.train.train import TrainingConfig, load_datasets
from cs336_basics.functions import data_loading


def check_data_integrity():
    """检查数据完整性和范围"""
    print("🔍 检查数据完整性")
    print("=" * 60)
    
    config = TrainingConfig()
    config.vocab_size = 10000  # 您当前使用的配置
    
    try:
        # 加载数据
        print("加载训练和验证数据...")
        train_data, val_data = load_datasets(config)
        
        print(f"训练数据形状: {train_data.shape}")
        print(f"验证数据形状: {val_data.shape}")
        
        # 检查训练数据范围
        print(f"\n📊 训练数据统计:")
        train_min = np.min(train_data)
        train_max = np.max(train_data)
        print(f"最小值: {train_min}")
        print(f"最大值: {train_max}")
        print(f"数据类型: {train_data.dtype}")
        
        # 检查验证数据范围
        print(f"\n📊 验证数据统计:")
        val_min = np.min(val_data)
        val_max = np.max(val_data)
        print(f"最小值: {val_min}")
        print(f"最大值: {val_max}")
        print(f"数据类型: {val_data.dtype}")

        for data in train_data:
            if data >= 10000:
                print("train", data)
        for data in val_data:
            if data >= 10000:
                print("val", data)
        

        
        # 检查是否超出vocab_size范围
        print(f"\n🚨 范围检查 (vocab_size={config.vocab_size}):")
        
        if train_max >= config.vocab_size:
            print(f"❌ 训练数据超出范围! 最大值 {train_max} >= vocab_size {config.vocab_size}")
        else:
            print(f"✅ 训练数据在范围内: {train_max} < {config.vocab_size}")
            
        if val_max >= config.vocab_size:
            print(f"❌ 验证数据超出范围! 最大值 {val_max} >= vocab_size {config.vocab_size}")
        else:
            print(f"✅ 验证数据在范围内: {val_max} < {config.vocab_size}")
        
        if train_min < 0:
            print(f"❌ 训练数据有负值! 最小值 {train_min}")
        else:
            print(f"✅ 训练数据无负值")
            
        if val_min < 0:
            print(f"❌ 验证数据有负值! 最小值 {val_min}")
        else:
            print(f"✅ 验证数据无负值")
        
        return train_data, val_data, config
        
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        return None, None, None


def test_data_loading_batch(train_data, config):
    """测试批量数据加载"""
    print(f"\n🧪 测试批量数据加载")
    print("=" * 60)
    
    try:
        # 测试几个批次
        for i in range(3):
            print(f"\n测试批次 {i+1}:")
            
            inputs, targets = data_loading(
                train_data, 
                config.batch_size, 
                config.context_length, 
                config.device
            )
            
            print(f"  Inputs形状: {inputs.shape}")
            print(f"  Targets形状: {targets.shape}")
            print(f"  Inputs范围: [{inputs.min().item()}, {inputs.max().item()}]")
            print(f"  Targets范围: [{targets.min().item()}, {targets.max().item()}]")
            
            # 检查是否有超出范围的值
            if inputs.max().item() >= config.vocab_size:
                print(f"  ❌ Inputs超出范围! 最大值 {inputs.max().item()} >= {config.vocab_size}")
            if targets.max().item() >= config.vocab_size:
                print(f"  ❌ Targets超出范围! 最大值 {targets.max().item()} >= {config.vocab_size}")
            if inputs.min().item() < 0:
                print(f"  ❌ Inputs有负值! 最小值 {inputs.min().item()}")
            if targets.min().item() < 0:
                print(f"  ❌ Targets有负值! 最小值 {targets.min().item()}")
                
        print("✅ 批量数据加载测试完成")
        
    except Exception as e:
        print(f"❌ 批量数据加载失败: {e}")
        import traceback
        traceback.print_exc()


def suggest_fixes():
    """建议修复方案"""
    print(f"\n💡 修复建议")
    print("=" * 60)
    
    print("1. 🔧 如果数据超出vocab_size范围:")
    print("   方案A: 增加config.vocab_size到实际最大token_id + 1")
    print("   方案B: 重新预处理数据确保token_id < vocab_size")
    print()
    
    print("2. 🔧 如果有负值token_id:")
    print("   检查数据预处理流程，确保所有token_id >= 0")
    print()
    
    print("3. 🔧 安全的embedding实现:")
    print("   在embedding lookup前添加范围检查")
    print()
    
    print("4. 🔧 临时修复 (用于测试):")
    print("   # 在embedding forward中添加:")
    print("   # token_ids = torch.clamp(token_ids, 0, self.weight.shape[0] - 1)")


def create_safe_embedding():
    """创建带范围检查的安全embedding"""
    print(f"\n🛡️  创建安全的embedding实现")
    print("=" * 60)
    
    safe_embedding_code = '''
class SafeEmbedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, 
                 device: torch.device = None, dtype: torch.dtype = None):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.weight = nn.Parameter(
            torch.empty((num_embeddings, embedding_dim),
                       requires_grad=True, device=device, dtype=dtype)
        )
        nn.init.trunc_normal_(self.weight, mean=0, std=1, a=-3, b=3)
    
    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # 🛡️ 范围检查和修正
        if token_ids.min() < 0:
            print(f"⚠️  发现负值token_id: {token_ids.min().item()}")
        if token_ids.max() >= self.num_embeddings:
            print(f"⚠️  发现超范围token_id: {token_ids.max().item()} >= {self.num_embeddings}")
        
        # 安全clamp
        token_ids = torch.clamp(token_ids, 0, self.num_embeddings - 1)
        return self.weight[token_ids]
'''
    
    print(safe_embedding_code)
    
    # 保存到文件
    with open('safe_embedding.py', 'w') as f:
        f.write("import torch\nimport torch.nn as nn\n\n")
        f.write(safe_embedding_code)
    
    print("✅ 安全embedding代码已保存到 safe_embedding.py")


def main():
    """运行完整的诊断"""
    print("🔍 数据配置不匹配问题诊断")
    print("=" * 60)
    
    # 1. 检查数据完整性
    train_data, val_data, config = check_data_integrity()
    
    if train_data is not None:
        # 2. 测试批量数据加载
        test_data_loading_batch(train_data, config)
    
    # 3. 建议修复方案
    suggest_fixes()
    
    # 4. 创建安全embedding
    create_safe_embedding()
    
    print(f"\n📝 下一步行动:")
    print("1. 查看上面的诊断结果")
    print("2. 根据建议修复数据或配置问题")
    print("3. 可选：使用安全embedding进行临时测试")


if __name__ == "__main__":
    main()
