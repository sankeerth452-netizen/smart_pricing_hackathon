# src/train.py

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.optim import AdamW
from transformers import get_cosine_schedule_with_warmup
import numpy as np
from tqdm import tqdm

# Absolute imports for running as script
from src.data_loader import SmartPricingDataset
from src.model import MultimodalPricingModel
from src.utils import log_price_transform, exp_price_transform
import src.config as config

# -----------------------------
# Utility: SMAPE metric
# -----------------------------
def smape(preds, targets, epsilon=1e-6):
    """
    Symmetric Mean Absolute Percentage Error
    """
    preds = preds.detach().cpu().numpy()
    targets = targets.detach().cpu().numpy()
    return 100 * np.mean(2 * np.abs(preds - targets) / (np.abs(preds) + np.abs(targets) + epsilon))

# -----------------------------
# Training Function
# -----------------------------
def train_model(df_train, df_val=None, epochs=config.EPOCHS, batch_size=config.BATCH_SIZE,
                lr=config.LEARNING_RATE, device=config.DEVICE, use_amp=True,
                resume_from=None):
    """
    Train the multimodal pricing model.
    Can resume training from a checkpoint if `resume_from` is provided.
    """

    # -----------------------------
    # Device setup
    # -----------------------------
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"\n[INFO] Training on device: {device}")
    if device.type == 'cuda':
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}, "
              f"Total Memory: {torch.cuda.get_device_properties(0).total_memory/1024**2:.2f} MB")

    # -----------------------------
    # Dataset & DataLoader
    # -----------------------------
    if df_val is None:
        n_val = int(0.1 * len(df_train))
        n_train = len(df_train) - n_val
        df_train, df_val = random_split(df_train, [n_train, n_val])

    train_dataset = SmartPricingDataset(df_train.dataset if hasattr(df_train, 'dataset') else df_train)
    val_dataset = SmartPricingDataset(df_val.dataset if hasattr(df_val, 'dataset') else df_val, mode='train')

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    # -----------------------------
    # Model, Optimizer, Scheduler
    # -----------------------------
    model = MultimodalPricingModel()
    model.to(device)

    if resume_from is not None and os.path.exists(resume_from):
        print(f"[INFO] Resuming training from {resume_from}")
        model.load_state_dict(torch.load(resume_from, map_location=device))

    optimizer = AdamW(model.parameters(), lr=lr)
    total_steps = len(train_loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=100, num_training_steps=total_steps)
    criterion = nn.MSELoss()

    os.makedirs(config.MODEL_FOLDER, exist_ok=True)

    best_smape = float('inf')
    if resume_from is not None and os.path.exists(resume_from):
        # Evaluate loaded model on validation to continue tracking best SMAPE
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                images = batch['image'].to(device)
                prices = batch['price'].to(device)
                prices_log = log_price_transform(prices)
                preds_log = model(input_ids, attention_mask, images)
                val_preds.append(preds_log)
                val_targets.append(prices_log)
        val_preds = torch.cat(val_preds)
        val_targets = torch.cat(val_targets)
        best_smape = smape(torch.expm1(val_preds), torch.expm1(val_targets))
        print(f"[INFO] Starting with best SMAPE={best_smape:.2f}%")

    # -----------------------------
    # Optional: mixed-precision training
    # -----------------------------
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and device.type=='cuda')

    # -----------------------------
    # Training Loop
    # -----------------------------
    for epoch in range(1, epochs + 1):
        # Training
        model.train()
        train_losses = []
        for batch in tqdm(train_loader, desc=f"Epoch {epoch} [Train]"):
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            images = batch['image'].to(device)
            prices = batch['price'].to(device)
            prices_log = log_price_transform(prices)

            with torch.cuda.amp.autocast(enabled=use_amp and device.type=='cuda'):
                preds_log = model(input_ids, attention_mask, images)
                loss = criterion(preds_log, prices_log)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            train_losses.append(loss.item())

        # Validation
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch} [Val]"):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                images = batch['image'].to(device)
                prices = batch['price'].to(device)
                prices_log = log_price_transform(prices)
                preds_log = model(input_ids, attention_mask, images)
                val_preds.append(preds_log)
                val_targets.append(prices_log)

        val_preds = torch.cat(val_preds)
        val_targets = torch.cat(val_targets)
        val_smape = smape(torch.expm1(val_preds), torch.expm1(val_targets))
        print(f"Epoch {epoch}: Train Loss={np.mean(train_losses):.4f}, Val SMAPE={val_smape:.2f}%")

        # Save best model
        if val_smape < best_smape:
            best_smape = val_smape
            torch.save(model.state_dict(), os.path.join(config.MODEL_FOLDER, 'best_model.pth'))
            print(f"[INFO] Saved best model at Epoch {epoch} with SMAPE={best_smape:.2f}%")

    return model
