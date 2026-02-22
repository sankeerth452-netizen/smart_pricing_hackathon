# src/inference.py

import os
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data_loader import SmartPricingDataset
from .model import MultimodalPricingModel

def predict_test(
    test_csv='dataset/test.csv',
    model_path='outputs/models/best_model.pth',
    batch_size=16,
    device='cuda'
):
    """
    Run inference on test.csv and save submission file.
    Supports GPU automatically if available.
    """
    # -------------------------
    # Device setup
    # -------------------------
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using device: {device}")
    if device.type == 'cuda':
        print(f"[INFO] CUDA Device: {torch.cuda.get_device_name(0)}")
        print(f"[INFO] Memory Allocated: {torch.cuda.memory_allocated(0)/1024**2:.2f} MB")

    # -------------------------
    # Load test data
    # -------------------------
    df_test = pd.read_csv(test_csv)
    print(f"[INFO] Loaded {len(df_test)} samples from {test_csv}")

    test_dataset = SmartPricingDataset(df_test, mode='test')
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True
    )

    # -------------------------
    # Load trained model
    # -------------------------
    model = MultimodalPricingModel()
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    print(f"[INFO] Model loaded from {model_path}")

    # -------------------------
    # Run inference
    # -------------------------
    submission = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Predicting", unit="batch"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            images = batch['image'].to(device)
            sample_ids = batch['sample_id']

            preds_log = model(input_ids, attention_mask, images)
            preds = torch.expm1(preds_log)  # Reverse log-transform

            # Handle potential invalid values (NaN or negative)
            preds = torch.nan_to_num(preds, nan=0.0, posinf=1e5, neginf=0.0)
            preds = torch.clamp(preds, min=0.01)

            for sid, price in zip(sample_ids, preds):
                if isinstance(sid, torch.Tensor):
                    sid = sid.item()
                submission.append({
                    'sample_id': int(sid),
                    'price': round(float(price.item()), 4)
                })

    # -------------------------
    # Save CSV
    # -------------------------
    os.makedirs('outputs/submissions', exist_ok=True)
    submission_df = pd.DataFrame(submission)
    submission_path = 'outputs/submissions/test_out.csv'
    submission_df.to_csv(submission_path, index=False)

    print(f"\n✅ Submission saved to: {submission_path}")
    print(f"📄 Sample predictions:\n{submission_df.head()}")
    print(f"\nTotal predictions: {len(submission_df)}")


    return submission_df
