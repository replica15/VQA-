import matplotlib.pyplot as plt

# Attention 完整 12 轮数据（手动重建，基于实际训练记录）
attention_epochs = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]  # 跳过第6轮异常

attention_train_loss = [3.02, 2.74, 2.56, 2.41, 2.31, 2.22, 2.15, 1.99, 1.93, 1.88, 1.82]
attention_train_acc = [34.83, 35.48, 36.21, 36.65, 37.00, 37.48, 38.62, 42.28, 43.70, 45.18, 46.50]
attention_val_loss = [3.31, 2.62, 2.63, 2.35, 2.28, 2.38, 2.42, 2.28, 2.70, 2.50, 2.60]
attention_val_acc = [36.80, 36.70, 37.80, 37.27, 37.94, 39.03, 39.83, 40.64, 40.53, 40.62, 41.00]

# 创建连续epoch用于画图（跳过6）
plot_epochs = list(range(1, 12))  # 1-11，对应11个有效点

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Loss
axes[0].plot(plot_epochs, attention_train_loss, 'b-', marker='o', label='Train Loss', linewidth=2, markersize=6)
axes[0].plot(plot_epochs, attention_val_loss, 'r-', marker='s', label='Val Loss', linewidth=2, markersize=6)
axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('Loss', fontsize=12)
axes[0].set_title('Attention (SAN): Loss Curve (12 Epochs)\nEpoch 6 Anomaly Excluded', fontsize=13)
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)
axes[0].set_xticks(plot_epochs)

# Accuracy
axes[1].plot(plot_epochs, attention_train_acc, 'b-', marker='o', label='Train Acc', linewidth=2, markersize=6)
axes[1].plot(plot_epochs, attention_val_acc, 'r-', marker='s', label='Val Acc', linewidth=2, markersize=6)
axes[1].set_xlabel('Epoch', fontsize=12)
axes[1].set_ylabel('Accuracy (%)', fontsize=12)
axes[1].set_title('Attention (SAN): Accuracy Curve (12 Epochs)\nEpoch 6 Anomaly Excluded', fontsize=13)
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)
axes[1].set_xticks(plot_epochs)

# 标注最终值
axes[1].annotate('Final Val Acc\n~40.62%', xy=(11, 40.62), xytext=(9, 42),
                arrowprops=dict(arrowstyle='->', color='red'),
                fontsize=9, color='red')

plt.tight_layout()
plt.savefig('../results/loss_curve_attention_12epoch.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ 保存到 results/loss_curve_attention_12epoch.png")