# eval.py
import torch
import json
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from tqdm import tqdm


class VQAEvaluator:
    def __init__(self, model, val_loader, device, idx_to_answer):
        self.model = model.to(device)
        self.val_loader = val_loader
        self.device = device
        self.idx_to_answer = idx_to_answer  # index -> answer string

    def evaluate(self):
        """Full evaluation with per-question-type accuracy"""
        self.model.eval()

        results = {
            'correct': 0,
            'total': 0,
            'per_type': defaultdict(lambda: {'correct': 0, 'total': 0}),
            'predictions': [],
            'errors': []  # For error analysis
        }

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Evaluating'):
                images = batch['image'].to(self.device)
                questions = batch['question'].to(self.device)
                answers = batch['answer'].to(self.device)
                qids = batch['question_id']
                qtypes = batch['question_type']

                # Top-5 predictions
                topk_indices, topk_probs = self.model.predict_topk(images, questions, k=5)

                for i in range(answers.size(0)):
                    qid = qids[i].item()
                    qtype = qtypes[i]
                    true_label = answers[i].item()
                    pred_top5 = topk_indices[i].cpu().numpy()
                    prob_top5 = topk_probs[i].cpu().numpy()

                    # Check if correct (top-1)
                    is_correct = pred_top5[0] == true_label
                    results['correct'] += is_correct
                    results['total'] += 1
                    results['per_type'][qtype]['correct'] += is_correct
                    results['per_type'][qtype]['total'] += 1

                    # Store prediction
                    results['predictions'].append({
                        'question_id': qid,
                        'answer': self.idx_to_answer.get(pred_top5[0], '<unk>'),
                        'confidence': float(prob_top5[0]),
                        'top5': [(self.idx_to_answer.get(idx, '<unk>'), float(prob))
                                 for idx, prob in zip(pred_top5, prob_top5)]
                    })

                    # Store errors for analysis
                    if not is_correct:
                        results['errors'].append({
                            'question_id': qid,
                            'question_type': qtype,
                            'predicted': self.idx_to_answer.get(pred_top5[0], '<unk>'),
                            'predicted_conf': float(prob_top5[0]),
                            'true': self.idx_to_answer.get(true_label, '<unk>'),
                            'top5': [(self.idx_to_answer.get(idx, '<unk>'), float(prob))
                                     for idx, prob in zip(pred_top5, prob_top5)]
                        })

        # Calculate accuracies
        results['accuracy'] = 100. * results['correct'] / results['total']
        for qtype in results['per_type']:
            stats = results['per_type'][qtype]
            stats['accuracy'] = 100. * stats['correct'] / stats['total']

        return results

    def analyze_errors(self, errors, num_samples=10):
        """Analyze top error cases"""
        # Sort by confidence (most confidently wrong)
        errors_sorted = sorted(errors, key=lambda x: x['predicted_conf'], reverse=True)

        print(f"\n{'=' * 60}")
        print(f"错误案例分析 (Top {num_samples} 个高置信度错误)")
        print(f"{'=' * 60}")

        for i, err in enumerate(errors_sorted[:num_samples]):
            print(f"\n案例 {i + 1}:")
            print(f"  问题类型: {err['question_type']}")
            print(f"  模型预测: {err['predicted']} (置信度: {err['predicted_conf']:.4f})")
            print(f"  真实答案: {err['true']}")
            print(f"  Top-5 候选: {err['top5']}")

            # Analyze error type
            pred = err['predicted'].lower()
            true = err['true'].lower()

            if any(w in pred for w in ['yes', 'no']) != any(w in true for w in ['yes', 'no']):
                print(f"  → 错误类型: 语义理解错误 (是非判断混淆)")
            elif pred.isdigit() != true.isdigit():
                print(f"  → 错误类型: 计数错误 (数字 vs 非数字)")
            elif any(c in pred for c in ['red', 'blue', 'green', 'yellow', 'white', 'black']):
                print(f"  → 错误类型: 视觉理解错误 (颜色识别)")
            else:
                print(f"  → 错误类型: 综合推理错误")

        return errors_sorted[:num_samples]

    def plot_confusion_matrix(self, all_preds, all_labels, save_path='results/confusion_matrix.png'):
        """Plot confusion matrix for top answers"""
        # Get top 20 most frequent classes
        unique, counts = np.unique(all_labels, return_counts=True)
        top_classes = unique[np.argsort(counts)[-20:]]

        # Filter
        mask = np.isin(all_labels, top_classes)
        filtered_labels = np.array(all_labels)[mask]
        filtered_preds = np.array(all_preds)[mask]

        cm = confusion_matrix(filtered_labels, filtered_preds, labels=top_classes)

        plt.figure(figsize=(14, 12))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=[self.idx_to_answer.get(i, '?') for i in top_classes],
                    yticklabels=[self.idx_to_answer.get(i, '?') for i in top_classes])
        plt.title('Confusion Matrix (Top 20 Answers)')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f'Saved confusion matrix to {save_path}')

    def save_comparison_table(self, results_baseline, results_attention, save_path='results/comparison_table.png'):
        """Save comparison table between baseline and attention"""
        fig, ax = plt.subplots(figsize=(10, 6))

        categories = ['Overall', 'Yes/No', 'Number', 'Other']
        baseline_acc = [results_baseline['accuracy'], 0, 0, 0]  # Simplified
        attention_acc = [results_attention['accuracy'], 0, 0, 0]

        # Per-type accuracy
        for qtype in results_baseline['per_type']:
            if 'yes' in qtype.lower() or 'no' in qtype.lower():
                baseline_acc[1] = results_baseline['per_type'][qtype]['accuracy']
                attention_acc[1] = results_attention['per_type'][qtype]['accuracy']
            elif 'number' in qtype.lower():
                baseline_acc[2] = results_baseline['per_type'][qtype]['accuracy']
                attention_acc[2] = results_attention['per_type'][qtype]['accuracy']
            else:
                baseline_acc[3] = results_baseline['per_type'][qtype]['accuracy']
                attention_acc[3] = results_attention['per_type'][qtype]['accuracy']

        x = np.arange(len(categories))
        width = 0.35

        bars1 = ax.bar(x - width / 2, baseline_acc, width, label='Baseline (Concat)', color='skyblue')
        bars2 = ax.bar(x + width / 2, attention_acc, width, label='Attention', color='coral')

        ax.set_ylabel('Accuracy (%)')
        ax.set_title('VQA Model Comparison: Baseline vs Attention')
        ax.set_xticks(x)
        ax.set_xticklabels(categories)
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Add value labels
        for bar in bars1 + bars2:
            height = bar.get_height()
            ax.annotate(f'{height:.1f}%',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f'Saved comparison table to {save_path}')