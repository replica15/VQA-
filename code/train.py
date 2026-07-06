# train.py
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os
import json
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, confusion_matrix
import numpy as np


class VQATrainer:
    def __init__(self, model, train_loader, val_loader, device='cuda',
                 lr=1e-4, epochs=50, save_dir='checkpoints',
                 start_epoch=0, best_acc=0.0):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.epochs = epochs
        self.save_dir = save_dir
        self.start_epoch = start_epoch  # 新增
        self.best_acc = best_acc


        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', patience=3, factor=0.5
        )

        self.history = {'train_loss': [], 'train_acc': [],
                        'val_loss': [], 'val_acc': []}

        os.makedirs(save_dir, exist_ok=True)

    def train_epoch(self):
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc='Training')
        for batch in pbar:
            images = batch['image'].to(self.device)
            questions = batch['question'].to(self.device)
            answers = batch['answer'].to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images, questions)
            loss = self.criterion(outputs, answers)

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(answers).sum().item()
            total += answers.size(0)

            pbar.set_postfix({'loss': f'{loss.item():.4f}',
                              'acc': f'{100. * correct / total:.2f}%'})

        return total_loss / len(self.train_loader), 100. * correct / total

    def validate(self):
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validating'):
                images = batch['image'].to(self.device)
                questions = batch['question'].to(self.device)
                answers = batch['answer'].to(self.device)

                outputs = self.model(images, questions)
                loss = self.criterion(outputs, answers)

                total_loss += loss.item()
                _, predicted = outputs.max(1)
                correct += predicted.eq(answers).sum().item()
                total += answers.size(0)

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(answers.cpu().numpy())

        acc = 100. * correct / total
        avg_loss = total_loss / len(self.val_loader)

        # Calculate precision and recall
        precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
        recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)

        return avg_loss, acc, precision, recall, all_preds, all_labels

    def train(self):
            # 使用传入的 best_acc，而不是从头开始
        best_acc = self.best_acc

        for epoch in range(self.start_epoch, self.epochs):
            print(f'\nEpoch {epoch + 1}/{self.epochs} (续训)')

            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc, precision, recall, preds, labels = self.validate()

            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
            print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
            print(f'Precision: {precision:.4f}, Recall: {recall:.4f}')

            # Learning rate scheduling
            self.scheduler.step(val_acc)

            # Save best model
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'best_acc': best_acc,
                    'history': self.history
                }, os.path.join(self.save_dir, 'best_model.pth'))
                print(f'✓ Saved best model with accuracy {best_acc:.2f}%')

        return self.history, best_acc

    def plot_curves(self, save_path='results/loss_curve.png'):
        """Plot training curves"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # Loss curve
        axes[0].plot(self.history['train_loss'], label='Train Loss')
        axes[0].plot(self.history['val_loss'], label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training & Validation Loss')
        axes[0].legend()
        axes[0].grid(True)

        # Accuracy curve
        axes[1].plot(self.history['train_acc'], label='Train Acc')
        axes[1].plot(self.history['val_acc'], label='Val Acc')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy (%)')
        axes[1].set_title('Training & Validation Accuracy')
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f'Saved curves to {save_path}')