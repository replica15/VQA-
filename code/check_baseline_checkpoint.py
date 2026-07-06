import torch

checkpoint = torch.load('checkpoints/baseline/best_model.pth', map_location='cpu')

print(f"Epoch: {checkpoint.get('epoch', 'unknown')}")
print(f"Best Acc: {checkpoint.get('best_acc', 'unknown')}%")

history = checkpoint.get('history', {})
print(f"\n历史轮数: {len(history.get('val_acc', []))}")
print(f"Train Loss: {history.get('train_loss', [])}")
print(f"Train Acc: {history.get('train_acc', [])}")
print(f"Val Loss: {history.get('val_loss', [])}")
print(f"Val Acc: {history.get('val_acc', [])}")