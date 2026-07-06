import json
import os
from data_utils import VQADataset
from model import VQAModel
from eval import VQAEvaluator
import torch
from torch.utils.data import DataLoader


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_dir = "D:/study/AI foundation/data"

    # 路径
    train_q = os.path.join(data_dir, 'questions/v2_OpenEnded_mscoco_train2014_questions.json')
    train_a = os.path.join(data_dir, 'annotations/v2_mscoco_train2014_annotations.json')
    train_img = os.path.join(data_dir, 'images/train2017')
    val_q = os.path.join(data_dir, 'questions/v2_OpenEnded_mscoco_val2014_questions.json')
    val_a = os.path.join(data_dir, 'annotations/v2_mscoco_val2014_annotations.json')
    val_img = os.path.join(data_dir, 'images/val2014')

    # 加载词表（从 Attention 训练时保存的）
    vocab_path = 'checkpoints/vocab.json'
    answer_vocab_path = 'checkpoints/answer_vocab.json'

    if os.path.exists(vocab_path) and os.path.exists(answer_vocab_path):
        print("加载保存的词表...")
        with open(vocab_path) as f:
            word_to_idx = json.load(f)
        with open(answer_vocab_path) as f:
            answer_to_idx = json.load(f)
    else:
        print("构建词表...")
        train_dataset = VQADataset(train_q, train_a, train_img, subset_ratio=0.2)
        word_to_idx = train_dataset.word_to_idx
        answer_to_idx = train_dataset.answer_to_idx

        os.makedirs('checkpoints', exist_ok=True)
        with open(vocab_path, 'w') as f:
            json.dump(word_to_idx, f)
        with open(answer_vocab_path, 'w') as f:
            json.dump(answer_to_idx, f)

    print(f"词表大小: {len(word_to_idx)}")
    print(f"答案词表大小: {len(answer_to_idx)}")

    # 构建验证集
    val_dataset = VQADataset(val_q, val_a, val_img,
                             vocab=word_to_idx,
                             answer_vocab=answer_to_idx)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)

    # 构建 Attention 模型
    model = VQAModel(
        vocab_size=len(word_to_idx),
        num_answers=len(answer_to_idx),
        fusion_type='concat',
        use_attention=True  # ← 关键：启用 Attention
    )

    # 加载 Attention 模型权重
    print("加载 Attention 模型权重...")
    checkpoint = torch.load('checkpoints/best_model.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)

    # 评估
    print("开始评估...")
    idx_to_answer = {v: k for k, v in answer_to_idx.items()}
    evaluator = VQAEvaluator(model, val_loader, device, idx_to_answer)
    results = evaluator.evaluate()

    print(f"\n{'=' * 50}")
    print(f"Attention 模型评估结果")
    print(f"{'=' * 50}")
    print(f"Overall Accuracy: {results['accuracy']:.2f}%")
    print(f"\nPer-type accuracy:")
    for qtype, stats in sorted(results['per_type'].items()):
        print(f"  {qtype}: {stats['accuracy']:.2f}%")

    # 错误分析
    print(f"\n{'=' * 50}")
    print(f"错误案例分析")
    print(f"{'=' * 50}")
    evaluator.analyze_errors(results['errors'], num_samples=10)

    # 保存结果
    import numpy as np

    def convert(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(i) for i in obj]
        return obj

    os.makedirs('../results', exist_ok=True)
    with open('../results/attention_results.json', 'w') as f:
        json.dump(convert({
            'accuracy': results['accuracy'],
            'per_type': {k: dict(v) for k, v in results['per_type'].items()}
        }), f, indent=2)
    print(f"\n✓ 结果保存到 results/attention_results.json")


if __name__ == '__main__':
    main()