import matplotlib.pyplot as plt

# Baseline 12轮数据
baseline_epochs = list(range(1, 13))
baseline_train_acc = [34.21, 35.62, 36.52, 37.34, 37.85, 38.87, 39.69, 40.11, 40.99, 42.14, 43.18, 44.59]
baseline_val_acc = [36.21, 36.64, 37.97, 38.44, 39.88, 40.32, 40.96, 40.62, 41.44, 41.28, 41.62, 41.96]

# Attention 11个有效点（跳过第6轮）
attention_plot_epochs = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
attention_train_acc = [34.83, 35.48, 36.21, 36.65, 37.00, 37.48, 38.62, 42.28, 43.70, 45.18, 46.50]
attention_val_acc = [36.80, 36.70, 37.80, 37.27, 37.94, 39.03, 39.83, 40.64, 40.53, 40.62, 41.00]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 训练准确率对比
axes[0].plot(baseline_epochs, baseline_train_acc, 'b-', marker='o', label='Baseline Train', linewidth=2)
axes[0].plot(attention_plot_epochs, attention_train_acc, 'r-', marker='s', label='Attention Train', linewidth=2)
axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('Training Accuracy (%)', fontsize=12)
axes[0].set_title('Training Accuracy: Baseline vs Attention', fontsize=14)
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)

# 验证准确率对比
axes[1].plot(baseline_epochs, baseline_val_acc, 'b-', marker='o', label='Baseline Val', linewidth=2)
axes[1].plot(attention_plot_epochs, attention_val_acc, 'r-', marker='s', label='Attention Val', linewidth=2)

# 标注最终值
axes[1].annotate('Baseline: 41.96%', xy=(12, 41.96), xytext=(10, 43.5),
                arrowprops=dict(arrowstyle='->', color='blue'), fontsize=10, color='blue')
axes[1].annotate('Attention: ~40.62%', xy=(12, 40.62), xytext=(9, 39),
                arrowprops=dict(arrowstyle='->', color='red'), fontsize=10, color='red')

axes[1].set_xlabel('Epoch', fontsize=12)
axes[1].set_ylabel('Validation Accuracy (%)', fontsize=12)
axes[1].set_title('Validation Accuracy: Baseline vs Attention', fontsize=14)
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('../results/final_comparison.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ 保存到 results/final_comparison.png")