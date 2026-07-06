import torch
import matplotlib.pyplot as plt

# 从 checkpoint 加载历史
checkpoint = torch.load('checkpoints/baseline/best_model.pth', map_location='cpu')
history = checkpoint['history']

epochs = range(1, len(history['train_loss']) + 1)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Loss
axes[0].plot(epochs, history['train_loss'], 'b-', label='Train Loss', marker='o')
axes[0].plot(epochs, history['val_loss'], 'r-', label='Val Loss', marker='s')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].set_title('Baseline (Concat): Training & Validation Loss')
axes[0].legend()
axes[0].grid(True)

# Accuracy
axes[1].plot(epochs, history['train_acc'], 'b-', label='Train Acc', marker='o')
axes[1].plot(epochs, history['val_acc'], 'r-', label='Val Acc', marker='s')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy (%)')
axes[1].set_title('Baseline (Concat): Training & Validation Accuracy')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig('../results/loss_curve_baseline.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ 保存到 results/loss_curve_baseline.png")