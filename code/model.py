# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ImageEncoder(nn.Module):
    """ResNet-50 image encoder"""

    def __init__(self, output_dim=1024, use_attention=False):
        super().__init__()
        self.use_attention = use_attention

        # Load pretrained ResNet-50
        resnet = models.resnet50(pretrained=True)

        # Remove final FC layer
        self.features = nn.Sequential(*list(resnet.children())[:-2])

        # Spatial features: 2048 x 7 x 7
        self.feature_dim = 2048
        self.spatial_size = 7 * 7

        if use_attention:
            # For attention: keep spatial features
            self.fc = nn.Linear(self.feature_dim, output_dim)
        else:
            # For baseline: global average pooling
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(self.feature_dim, output_dim)

    def forward(self, x):
        # x: [B, 3, 224, 224]
        features = self.features(x)  # [B, 2048, 7, 7]

        if self.use_attention:
            # Return spatial features for attention
            B, C, H, W = features.size()
            spatial_features = features.view(B, C, H * W)  # [B, 2048, 49]
            spatial_features = spatial_features.permute(0, 2, 1)  # [B, 49, 2048]
            projected = self.fc(spatial_features)  # [B, 49, output_dim]
            return projected  # Spatial features
        else:
            # Global feature
            pooled = self.avgpool(features)  # [B, 2048, 1, 1]
            pooled = pooled.view(pooled.size(0), -1)  # [B, 2048]
            return self.fc(pooled)  # [B, output_dim]


class QuestionEncoder(nn.Module):
    """LSTM question encoder"""

    def __init__(self, vocab_size, embed_dim=300, hidden_dim=1024,
                 num_layers=2, dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers,
                            batch_first=True, dropout=dropout, bidirectional=True)
        self.hidden_dim = hidden_dim

    def forward(self, x):
        # x: [B, seq_len]
        embedded = self.embedding(x)  # [B, seq_len, 300]

        # Pack padded sequences if needed
        lstm_out, (hidden, cell) = self.lstm(embedded)

        # Concatenate last forward and backward hidden states
        # hidden: [num_layers*2, B, hidden_dim]
        last_forward = hidden[-2]  # [B, hidden_dim]
        last_backward = hidden[-1]  # [B, hidden_dim]
        question_feature = torch.cat([last_forward, last_backward], dim=1)

        return question_feature  # [B, hidden_dim*2 = 2048]


class AttentionFusion(nn.Module):
    """Stacked Attention Network: Question-guided image attention"""

    def __init__(self, img_dim=1024, ques_dim=2048, num_attention=2):
        super().__init__()
        self.num_attention = num_attention

        # Attention layers
        self.attention_layers = nn.ModuleList()
        for _ in range(num_attention):
            self.attention_layers.append(
                nn.Sequential(
                    nn.Linear(img_dim + ques_dim, img_dim),
                    nn.Tanh(),
                    nn.Linear(img_dim, 1)
                )
            )

        # Final fusion
        self.fusion = nn.Sequential(
            nn.Linear(ques_dim + img_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.5)
        )

    def forward(self, img_features, ques_features):
        """
        img_features: [B, num_regions, img_dim] (49 regions from ResNet)
        ques_features: [B, ques_dim]
        """
        B = img_features.size(0)
        num_regions = img_features.size(1)

        # Apply stacked attention
        attended_img = img_features
        for i, attention in enumerate(self.attention_layers):
            # Expand question features to match image regions
            ques_expanded = ques_features.unsqueeze(1).expand(-1, num_regions, -1)
            # Concatenate and compute attention weights
            combined = torch.cat([attended_img, ques_expanded], dim=2)  # [B, 49, img_dim+ques_dim]
            attn_weights = attention(combined).squeeze(-1)  # [B, 49]
            attn_weights = F.softmax(attn_weights, dim=1)  # [B, 49]

            # Weighted sum of image features
            attended_img = torch.bmm(attn_weights.unsqueeze(1), attended_img).squeeze(1)  # [B, img_dim]
            attended_img = attended_img.unsqueeze(1).expand(-1, num_regions, -1)  # Expand back

        # Final attended image feature
        final_img = attended_img.mean(dim=1)  # [B, img_dim]

        # Concatenate with question features
        fused = torch.cat([final_img, ques_features], dim=1)  # [B, img_dim+ques_dim]
        return self.fusion(fused)  # [B, 1024]


class VQAModel(nn.Module):
    """Complete VQA Model with two fusion options"""

    def __init__(self, vocab_size, num_answers, fusion_type='concat',
                 use_attention=False, img_dim=1024, ques_dim=2048):
        super().__init__()
        self.fusion_type = fusion_type
        self.use_attention = use_attention

        # Encoders
        self.image_encoder = ImageEncoder(output_dim=img_dim, use_attention=use_attention)
        self.question_encoder = QuestionEncoder(vocab_size, hidden_dim=ques_dim // 2)

        # Fusion
        if use_attention:
            self.attention = AttentionFusion(img_dim=img_dim, ques_dim=ques_dim)
            fusion_dim = 1024
        elif fusion_type == 'concat':
            fusion_dim = img_dim + ques_dim
            self.fusion = nn.Sequential(
                nn.Linear(fusion_dim, 1024),
                nn.ReLU(),
                nn.Dropout(0.5)
            )
        else:  # element-wise multiplication
            fusion_dim = img_dim  # after projection
            self.img_proj = nn.Linear(img_dim, ques_dim)
            self.fusion = nn.Sequential(
                nn.Linear(ques_dim, 1024),
                nn.ReLU(),
                nn.Dropout(0.5)
            )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim if use_attention else 1024, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, num_answers)
        )

    def forward(self, image, question):
        # Encode
        if self.use_attention:
            img_features = self.image_encoder(image)  # [B, 49, img_dim]
        else:
            img_features = self.image_encoder(image)  # [B, img_dim]

        ques_features = self.question_encoder(question)  # [B, ques_dim]

        # Fusion
        if self.use_attention:
            fused = self.attention(img_features, ques_features)  # [B, 1024]
        elif self.fusion_type == 'concat':
            fused = torch.cat([img_features, ques_features], dim=1)  # [B, img_dim+ques_dim]
            fused = self.fusion(fused)
        else:  # element-wise
            img_proj = self.img_proj(img_features)  # [B, ques_dim]
            fused = img_proj * ques_features  # [B, ques_dim]
            fused = self.fusion(fused)

        # Classify
        logits = self.classifier(fused)  # [B, num_answers]
        return logits

    def predict_topk(self, image, question, k=5):
        """Predict top-k answers with confidence scores"""
        logits = self.forward(image, question)
        probs = F.softmax(logits, dim=1)
        topk_probs, topk_indices = torch.topk(probs, k, dim=1)
        return topk_indices, topk_probs