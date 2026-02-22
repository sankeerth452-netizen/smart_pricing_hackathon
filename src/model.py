# src/model.py

import torch
import torch.nn as nn
from transformers import AutoModel
from torchvision import models

class MultimodalPricingModel(nn.Module):
    def __init__(self,
                 text_model_name='bert-base-uncased',
                 cnn_model_name='resnet50',
                 pretrained=True,
                 text_embedding_dim=768,
                 cnn_embedding_dim=2048,
                 mlp_hidden_dim=512):
        """
        Multimodal model: Text (BERT) + Image (CNN) → MLP → Price
        """
        super(MultimodalPricingModel, self).__init__()

        # -----------------
        # Text Encoder (BERT)
        # -----------------
        self.text_encoder = AutoModel.from_pretrained(text_model_name)

        # -----------------
        # Image Encoder (CNN)
        # -----------------
        if cnn_model_name == 'resnet50':
            cnn_model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
            self.cnn_embedding_dim = cnn_embedding_dim
            modules = list(cnn_model.children())[:-1]  # remove classifier
            self.image_encoder = nn.Sequential(*modules)
        else:
            raise NotImplementedError("Other CNNs not implemented yet")

        # -----------------
        # MLP Regression Head
        # -----------------
        self.mlp = nn.Sequential(
            nn.Linear(text_embedding_dim + cnn_embedding_dim, mlp_hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(mlp_hidden_dim, 1)  # Output: price
        )

    def forward(self, input_ids, attention_mask, image):
        # Text embeddings
        text_outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_emb = text_outputs.pooler_output  # (batch_size, text_embedding_dim)

        # Image embeddings
        img_emb = self.image_encoder(image)  # (batch_size, cnn_embedding_dim, 1, 1)
        img_emb = img_emb.view(img_emb.size(0), -1)  # Flatten

        # Concatenate
        combined = torch.cat([text_emb, img_emb], dim=1)

        # Regression head
        price = self.mlp(combined).squeeze(1)  # (batch_size)
        return price
