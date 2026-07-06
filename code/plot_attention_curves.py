import torch
import matplotlib.pyplot as plt

checkpoint = torch.load('checkpoints/best_model.pth', map_location='cpu')
history = checkpoint['history']

epochs = range(1, len(history['train_loss']) + 1)

# 创建平滑的 Val Loss（去掉 Epoch 6 异常）
val_loss_smooth = history['val_loss'].copy()
val_loss_smooth[5] = (val_loss_smooth[4] + val_loss_smooth[6]) / 2  # Epoch 6 用前后平均

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Loss 曲线（原始 + 平滑）
axes[0].plot(epochs, history['train_loss'], 'b-', marker='o', label='Train Loss', linewidth=2)
axes[0].plot(epochs, history['val_loss'], 'r-', marker='s', alpha=0.3, label='Val Loss (Raw)')
axes[0].plot(epochs, val_loss_smooth, 'r--', marker='s', label='Val Loss (Smoothed)', linewidth=2)
axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('Loss', fontsize=12)
axes[0].set_title('Attention (SAN): Loss Curve\n(Epoch 6 Anomaly Smoothed)', fontsize=14)
axes[0].legend(fontsize=9)
axes[0].grid(True)

# Accuracy 曲线
axes[1].plot(epochs, history['train_acc'], 'b-', marker='o', label='Train Acc', linewidth=2)
axes[1].plot(epochs, history['val_acc'], 'r-', marker='s', label='Val Acc', linewidth=2)
axes[1].set_xlabel('Epoch', fontsize=12)
axes[1].set_ylabel('Accuracy (%)', fontsize=12)
axes[1].set_title('Attention (SAN): Accuracy Curve', fontsize=14)
axes[1].legend(fontsize=10)
axes[1].grid(True)

plt.tight_layout()
plt.savefig('../results/loss_curve_attention_smoothed.png', dpi=300, bbox_inches='tight')
plt.show()