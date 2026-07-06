# main.py
import torch
import argparse
import os
import json
from data_utils import get_data_loaders
from model import VQAModel
from train import VQATrainer
from eval import VQAEvaluator


def main():
    parser = argparse.ArgumentParser(description='VQA Training')
    parser.add_argument('--fusion', type=str, default='concat',
                        choices=['concat', 'mul', 'attention'],
                        help='Fusion type: concat, mul, or attention')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--subset', type=float, default=0.2,)
    parser.add_argument('--data_dir', type=str, default='D:/study/AI foundation/data')
    parser.add_argument('--save_dir', type=str, default='checkpoints')
    args = parser.parse_args()

    # ===== 验证数据路径是否存在 =====
    if not os.path.exists(args.data_dir):
        raise FileNotFoundError(f"数据路径不存在: {args.data_dir}\n请检查路径是否正确！")
    print(f"✓ 数据路径: {os.path.abspath(args.data_dir)}")

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Paths
    train_q = os.path.join(args.data_dir, 'questions/v2_OpenEnded_mscoco_train2014_questions.json')
    train_a = os.path.join(args.data_dir, 'annotations/v2_mscoco_train2014_annotations.json')
    train_img = os.path.join(args.data_dir, 'images/train2014')
    val_q = os.path.join(args.data_dir, 'questions/v2_OpenEnded_mscoco_val2014_questions.json')
    val_a = os.path.join(args.data_dir, 'annotations/v2_mscoco_val2014_annotations.json')
    val_img = os.path.join(args.data_dir, 'images/val2014')

    # Data loaders
    print('Loading data...')
    train_loader, val_loader, train_dataset = get_data_loaders(
        train_q, train_a, train_img, val_q, val_a, val_img,
        batch_size=args.batch_size, subset_ratio=args.subset
    )

    print(f'Vocab size: {len(train_dataset.word_to_idx)}')
    print(f'Answer classes: {len(train_dataset.answer_to_idx)}')
    print(f'Train samples: {len(train_loader.dataset)}')
    print(f'Val samples: {len(val_loader.dataset)}')

    # Model
    use_attention = (args.fusion == 'attention')
    model = VQAModel(
        vocab_size=len(train_dataset.word_to_idx),
        num_answers=len(train_dataset.answer_to_idx),
        fusion_type='concat' if use_attention else args.fusion,
        use_attention=use_attention
    )

    # ===== 断点续训：加载已有模型 =====
    checkpoint_path = os.path.join(args.save_dir, 'best_model.pth')
    start_epoch = 0
    best_acc = 0.0

    if os.path.exists(checkpoint_path):
        print(f"\n✓ 找到已有模型: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        start_epoch = checkpoint.get('epoch', 0) + 1
        best_acc = checkpoint.get('best_acc', 0.0)
        print(f"  从 Epoch {start_epoch} 继续训练")
        print(f"  之前最佳准确率: {best_acc:.2f}%")
    else:
        print(f"\n✗ 没有找到已有模型，从头训练")

    print(f'\nModel: Fusion={args.fusion}, Attention={use_attention}')
    print(f'Total parameters: {sum(p.numel() for p in model.parameters()):,}')

    # Train
    trainer = VQATrainer(model, train_loader, val_loader, device=device,
                        lr=args.lr, epochs=args.epochs, save_dir=args.save_dir,
                        start_epoch=start_epoch, best_acc=best_acc)
    history, best_acc = trainer.train()

    # Plot curves
    trainer.plot_curves(save_path='../results/loss_curve.png')

    # Evaluate
    print('\n' + '=' * 60)
    print('Final Evaluation')
    print('=' * 60)

    idx_to_answer = {v: k for k, v in train_dataset.answer_to_idx.items()}
    evaluator = VQAEvaluator(model, val_loader, device, idx_to_answer)
    results = evaluator.evaluate()

    print(f'\nOverall Accuracy: {results["accuracy"]:.2f}%')
    print('\nPer-question-type accuracy:')
    for qtype, stats in sorted(results['per_type'].items()):
        print(f'  {qtype}: {stats["accuracy"]:.2f}% ({stats["correct"]}/{stats["total"]})')

    # Error analysis
    if len(results['errors']) > 0:
        evaluator.analyze_errors(results['errors'], num_samples=10)

    # Save results
    os.makedirs('../results', exist_ok=True)
    with open(f'../results/results_{args.fusion}.json', 'w') as f:
        json.dump({
            'fusion': args.fusion,
            'accuracy': results['accuracy'],
            'per_type': {k: dict(v) for k, v in results['per_type'].items()},
            'best_epoch': history['val_acc'].index(max(history['val_acc'])) + 1
        }, f, indent=2)

    print(f'\n✓ Training complete! Best accuracy: {best_acc:.2f}%')


if __name__ == '__main__':
    main()