import torch

checkpoint = torch.load('checkpoints/best_model.pth', map_location='cpu')

print(f"保存的 Epoch: {checkpoint.get('epoch', 'unknown')}")
print(f"最佳准确率: {checkpoint.get('best_acc', 'unknown')}%")
print(f"\n训练历史:")
history = checkpoint.get('history', {})
for key in ['train_loss', 'train_acc', 'val_loss', 'val_acc']:
    if key in history:
        print(f"  {key}: {history[key]}")