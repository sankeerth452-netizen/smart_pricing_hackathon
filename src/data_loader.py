# src/data_loader.py

import os
import torch
from torch.utils.data import Dataset
from PIL import Image
from transformers import AutoTokenizer
from torchvision import transforms
from .utils import download_image, clean_text

class SmartPricingDataset(Dataset):
    def __init__(self, df, image_folder='dataset/images/',
                 tokenizer_name='bert-base-uncased', max_length=128, mode='train'):
        """
        PyTorch Dataset for Smart Product Pricing Challenge
        Args:
            df: pandas DataFrame containing sample_id, catalog_content, image_link, price (optional)
            image_folder: folder to save downloaded images
            tokenizer_name: name of pretrained tokenizer
            max_length: max token length for text
            mode: 'train' or 'test'
        """
        self.df = df.reset_index(drop=True)
        self.image_folder = image_folder
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
        self.mode = mode

        # Transform for image
        self.img_transform = transforms.Compose([
            transforms.Resize((224, 224)),  # Standard input size for CNN
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sample_id = row['sample_id']

        # -----------------
        # Text Processing
        # -----------------
        catalog_text = clean_text(row['catalog_content'])
        encoding = self.tokenizer(
            catalog_text,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        input_ids = encoding['input_ids'].squeeze(0)  # (max_length)
        attention_mask = encoding['attention_mask'].squeeze(0)  # (max_length)

        # -----------------
        # Image Processing
        # -----------------
        img_filename = os.path.join(self.image_folder, f"{sample_id}.jpg")
        image_path = download_image(row['image_link'], img_filename)

        if image_path is not None:
            img = Image.open(image_path).convert("RGB")
            img = self.img_transform(img)
        else:
            # If image download fails, use black image placeholder
            img = torch.zeros(3, 224, 224)

        # -----------------
        # Price (target)
        # -----------------
        if self.mode == 'train':
            price = torch.tensor(row['price'], dtype=torch.float32)
            return {
                'sample_id': sample_id,
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'image': img,
                'price': price
            }
        else:
            return {
                'sample_id': sample_id,
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'image': img
            }
