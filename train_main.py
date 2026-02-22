# train_main.py

import pandas as pd
from src.train import train_model
from src import config
import os

def main():
    # -------------------------
    # Load training data
    # -------------------------
    df_train = pd.read_csv(config.TRAIN_CSV)
    print(f"Loaded training data: {len(df_train)} samples")

    # -------------------------
    # Check if previous best model exists
    # -------------------------
    resume_path = config.BEST_MODEL_PATH if os.path.exists(config.BEST_MODEL_PATH) else None
    if resume_path:
        print(f"[INFO] Resuming training from existing checkpoint: {resume_path}")
    else:
        print("[INFO] No existing checkpoint found. Training from scratch.")

    # -------------------------
    # Train the model
    # -------------------------
    model = train_model(
        df_train,
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        lr=config.LEARNING_RATE,
        device=config.DEVICE,
        resume_from=resume_path  # <-- resume training from checkpoint if exists
    )

    print("Training completed!")
    print(f"Best model saved to: {config.BEST_MODEL_PATH}")

if __name__ == "__main__":
    main()
