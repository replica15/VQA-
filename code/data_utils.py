# data_utils.py
import json
import os
from collections import Counter
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np


class VQADataset(Dataset):
    """VQA Dataset with image preprocessing and question tokenization"""

    def __init__(self, questions_file, annotations_file, images_dir,
                 vocab=None, answer_vocab=None, max_question_length=20,
                 transform=None, subset_ratio=1.0):
        """
        Args:
            questions_file: path to questions JSON
            annotations_file: path to annotations JSON
            images_dir: directory containing COCO images
            vocab: question vocabulary (word -> index)
            answer_vocab: answer vocabulary (answer -> index)
            max_question_length: max words in question
            transform: image transforms
            subset_ratio: use subset of data for quick testing (0.2 = 20%)
        """
        # Load questions and annotations
        with open(questions_file, 'r') as f:
            questions_data = json.load(f)
        with open(annotations_file, 'r') as f:
            annotations_data = json.load(f)

        # Merge questions with annotations
        self.data = []
        qid_to_q = {q['question_id']: q for q in questions_data['questions']}

        for ann in annotations_data['annotations']:
            qid = ann['question_id']
            if qid in qid_to_q:
                question_info = qid_to_q[qid]  # ← 获取完整问题信息
                self.data.append({
                    'question_id': qid,
                    'question': question_info['question'],
                    'image_id': ann['image_id'],
                    'answers': ann['answers'],
                    'answer_type': ann['answer_type'],
                    'question_type': ann['answer_type']  # ← 加上这行
                })

        # Use subset for quick testing
        if subset_ratio < 1.0:
            n = int(len(self.data) * subset_ratio)
            self.data = self.data[:n]

        self.images_dir = images_dir
        self.max_question_length = max_question_length

        # Build vocabularies if not provided
        if vocab is None:
            self.vocab, self.word_to_idx = self._build_vocab()
        else:
            self.word_to_idx = vocab
            self.vocab = {v: k for k, v in vocab.items()}

        if answer_vocab is None:
            self.answer_vocab, self.answer_to_idx = self._build_answer_vocab()
        else:
            self.answer_to_idx = answer_vocab
            self.answer_vocab = {v: k for k, v in answer_vocab.items()}

        # Image transforms
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transform

    def _build_vocab(self):
        """Build question vocabulary from all questions"""
        words = Counter()
        for item in self.data:
            words.update(item['question'].lower().split())

        # Add special tokens
        word_to_idx = {'<<pad>': 0, '<unk>': 1, '<start>': 2, '<end>': 3}
        for word, count in words.most_common(10000):  # top 10k words
            if word not in word_to_idx:
                word_to_idx[word] = len(word_to_idx)

        return {v: k for k, v in word_to_idx.items()}, word_to_idx

    def _build_answer_vocab(self, min_freq=9):
        """Build answer vocabulary (top 1000 most common answers)"""
        answers = Counter()
        for item in self.data:
            for ans in item['answers']:
                answers[ans['answer']] += 1

        # Keep answers that appear at least min_freq times
        answer_to_idx = {'<<unk>': 0}
        for ans, count in answers.most_common(1000):
            if count >= min_freq:
                answer_to_idx[ans] = len(answer_to_idx)

        return {v: k for k, v in answer_to_idx.items()}, answer_to_idx

    def _tokenize_question(self, question):
        """Convert question to sequence of word indices"""
        tokens = question.lower().split()
        indices = [self.word_to_idx.get('<start>', 2)]

        for token in tokens[:self.max_question_length - 2]:
            indices.append(self.word_to_idx.get(token, 1))  # 1 = <unk>

        indices.append(self.word_to_idx.get('<end>', 3))

        # Pad to max length
        while len(indices) < self.max_question_length:
            indices.append(self.word_to_idx.get('<pad>', 0))

        return torch.tensor(indices, dtype=torch.long)

    def _get_answer_label(self, answers):
        """Get most common answer as label"""
        answer_counts = Counter(a['answer'] for a in answers)
        top_answer = answer_counts.most_common(1)[0][0]
        return self.answer_to_idx.get(top_answer, 0)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # Load image
        image_id = item['image_id']
        # COCO image naming: COCO_train2014_000000123456.jpg
        split = 'train2014' if 'train' in self.images_dir else 'val2014'
        image_name = f"COCO_{split}_{image_id:012d}.jpg"
        image_path = os.path.join(self.images_dir, image_name)

        image = Image.open(image_path).convert('RGB')
        image = self.transform(image)

        # Process question
        question = self._tokenize_question(item['question'])

        # Get answer label
        answer = self._get_answer_label(item['answers'])

        return {
            'image': image,
            'question': question,
            'answer': torch.tensor(answer, dtype=torch.long),
            'question_id': item['question_id'],
            'question_type': item.get('question_type', 'unknown')
        }


def get_data_loaders(train_questions, train_annotations, train_images,
                     val_questions, val_annotations, val_images,
                     batch_size=64, num_workers=4, subset_ratio=1.0):
    """Create train and validation data loaders"""

    # Build vocab from training data
    train_dataset = VQADataset(train_questions, train_annotations, train_images,
                               subset_ratio=subset_ratio)

    # Use same vocab for validation
    val_dataset = VQADataset(val_questions, val_annotations, val_images,
                             vocab=train_dataset.word_to_idx,
                             answer_vocab=train_dataset.answer_to_idx)

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                            shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, train_dataset