import os

# -------------------------------
# Project Root
# -------------------------------
# Automatically detect project root (one level above src/)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# -------------------------------
# Dataset paths
# -------------------------------
DATASET_FOLDER = os.path.join(PROJECT_ROOT, 'dataset')
TRAIN_CSV = os.path.join(DATASET_FOLDER, 'train.csv')
TEST_CSV = os.path.join(DATASET_FOLDER, 'test.csv')
IMAGE_FOLDER = os.path.join(DATASET_FOLDER, 'images')

# -------------------------------
# Model / Training parameters
# -------------------------------
TEXT_MODEL_NAME = 'bert-base-uncased'
CNN_MODEL_NAME = 'resnet50'

MAX_TEXT_LENGTH = 128       # Max tokens for BERT
BATCH_SIZE = 16
EPOCHS = 8
LEARNING_RATE = 2e-5
DEVICE = 'cuda'             # 'cuda' or 'cpu'

MLP_HIDDEN_DIM = 512
DROPOUT = 0.2

# -------------------------------
# Output / checkpoints
# -------------------------------
OUTPUTS_FOLDER = os.path.join(PROJECT_ROOT, 'outputs')
MODEL_FOLDER = os.path.join(OUTPUTS_FOLDER, 'models')
SUBMISSION_FOLDER = os.path.join(OUTPUTS_FOLDER, 'submissions')
BEST_MODEL_PATH = os.path.join(MODEL_FOLDER, 'best_model.pth')
SUBMISSION_PATH = os.path.join(SUBMISSION_FOLDER, 'test_out.csv')

# -------------------------------
# Random seed for reproducibility
# -------------------------------
SEED = 42

# -------------------------------
# Helper function to create required folders
# -------------------------------
def create_folders():
    os.makedirs(MODEL_FOLDER, exist_ok=True)
    os.makedirs(SUBMISSION_FOLDER, exist_ok=True)
    os.makedirs(IMAGE_FOLDER, exist_ok=True)
    os.makedirs(OUTPUTS_FOLDER, exist_ok=True)

# Call folder creation automatically
create_folders()
