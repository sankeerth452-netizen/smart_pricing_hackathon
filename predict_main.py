# predict_main.py

from src.inference import predict_test
from src import config

def main():
    # -------------------------
    # Run inference on test set
    # -------------------------
    predict_test(
        test_csv=config.TEST_CSV,
        model_path=config.BEST_MODEL_PATH,
        batch_size=config.BATCH_SIZE,
        device=config.DEVICE
    )

    print(f"Submission CSV saved to: {config.SUBMISSION_PATH}")

if __name__ == "__main__":
    main()
