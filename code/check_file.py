import torch
import os

checkpoint_path = 'checkpoints/best_model.pth'

if not os.path.exists(checkpoint_path):
    print("❌ 找不到模型文件！")
else:
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    print(f"✓ 找到模型文件")
    print(f"保存的 epoch: {checkpoint.get('epoch', '未知')}")
    print(f"最佳准确率: {checkpoint.get('best_acc', '未知')}%")
    print(f"训练历史: {checkpoint.get('history', '无')}")