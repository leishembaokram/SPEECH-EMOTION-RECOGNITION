"""
Configuration file for Speech Emotion Recognition project.
Contains all paths, parameters, and hyperparameters.
"""

import os
from pathlib import Path

# ==================== PROJECT PATHS ====================
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
FEATURES_DIR = DATA_DIR / "features"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Create directories if they don't exist
for dir_path in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, 
                 FEATURES_DIR, MODELS_DIR, RESULTS_DIR, NOTEBOOKS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# ==================== DATASET CONFIGURATIONS ====================
DATASETS = {
    'RAVDESS': {
        'path': RAW_DATA_DIR / 'RAVDESS',
        'url': 'https://zenodo.org/record/1188976',
        'emotions': {
            '01': 'neutral',
            '02': 'calm',
            '03': 'happy',
            '04': 'sad',
            '05': 'angry',
            '06': 'fearful',
            '07': 'disgust',
            '08': 'surprised'
        }
    },
    'CREMA-D': {
        'path': RAW_DATA_DIR / 'CREMA-D',
        'url': 'https://github.com/CheyneyComputerScience/CREMA-D',
        'emotions': {
            'ANG': 'angry',
            'DIS': 'disgust',
            'FEA': 'fearful',
            'HAP': 'happy',
            'NEU': 'neutral',
            'SAD': 'sad'
        }
    },
    'TESS': {
        'path': RAW_DATA_DIR / 'TESS',
        'url': 'https://tspace.library.utoronto.ca/handle/1807/24487',
        'emotions': {
            'angry': 'angry',
            'disgust': 'disgust',
            'fear': 'fearful',
            'happy': 'happy',
            'neutral': 'neutral',
            'ps': 'surprised',
            'sad': 'sad'
        }
    }
}

# Target emotions for this project
TARGET_EMOTIONS = ['happy', 'sad', 'angry', 'neutral', 'fearful', 'disgust']

# Emotion to integer mapping
EMOTION_TO_INT = {emotion: idx for idx, emotion in enumerate(TARGET_EMOTIONS)}
INT_TO_EMOTION = {idx: emotion for emotion, idx in EMOTION_TO_INT.items()}

# ==================== AUDIO PARAMETERS ====================
AUDIO_CONFIG = {
    'sample_rate': 22050,        # Standard sample rate for audio processing
    'duration': 3.0,              # Target duration in seconds (pad or trim)
    'offset': 0.5,                # Offset from start (to skip silence)
    'trim_silence': True,         # Whether to trim silence
    'top_db': 20,                 # Threshold for silence trimming
    'noise_reduce': True,         # Apply noise reduction
    'normalize': True,            # Normalize audio volume
}

# ==================== FEATURE EXTRACTION PARAMETERS ====================
FEATURE_CONFIG = {
    # MFCC parameters
    'n_mfcc': 40,                 # Number of MFCC coefficients
    'n_fft': 2048,                # FFT window size
    'hop_length': 512,            # Hop length for STFT
    'n_mels': 128,                # Number of mel bands
    
    # Spectrogram parameters
    'fmin': 0,                    # Minimum frequency
    'fmax': 8000,                 # Maximum frequency
    
    # Statistical features to extract
    'statistics': ['mean', 'std', 'median', 'min', 'max', 'kurtosis', 'skew'],
    
    # Additional features
    'extract_pitch': True,
    'extract_energy': True,
    'extract_zcr': True,
    'extract_spectral_features': True,
    'extract_chroma': True,
}

# ==================== MODEL HYPERPARAMETERS ====================

# SVM Configuration
SVM_CONFIG = {
    'kernel': 'rbf',
    'C': [0.1, 1, 10, 100],       # Grid search values
    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
    'class_weight': 'balanced',
    'random_state': 42,
}

# Random Forest Configuration
RF_CONFIG = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, 30, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'class_weight': 'balanced',
    'bootstrap': True,
    'random_state': 42,
}

# CNN Configuration
CNN_CONFIG = {
    'input_shape': (128, 128, 1),  # Mel-spectrogram shape
    'filters': [32, 64, 128, 256],
    'kernel_size': (3, 3),
    'pool_size': (2, 2),
    'dropout_rate': 0.3,
    'dense_units': [256, 128],
    'learning_rate': 0.001,
    'batch_size': 32,
    'epochs': 100,
    'early_stopping_patience': 15,
    'reduce_lr_patience': 5,
}

# LSTM Configuration
LSTM_CONFIG = {
    'input_shape': (None, 40),     # (time_steps, n_mfcc)
    'lstm_units': [128, 64],
    'bidirectional': True,
    'dropout_rate': 0.3,
    'recurrent_dropout': 0.2,
    'dense_units': [64],
    'learning_rate': 0.001,
    'batch_size': 64,
    'epochs': 100,
    'early_stopping_patience': 15,
    'reduce_lr_patience': 5,
}

# ==================== TRAINING CONFIGURATION ====================
TRAINING_CONFIG = {
    'test_size': 0.2,             # Test set proportion
    'val_size': 0.2,              # Validation set proportion (from training set)
    'random_state': 42,
    'stratify': True,             # Stratified split
    'cross_validation_folds': 5,
    'verbose': True,
}

# Data Augmentation
AUGMENTATION_CONFIG = {
    'apply_augmentation': True,
    'augmentation_factor': 2,     # How many augmented samples per original
    'techniques': {
        'pitch_shift': {'n_steps': [-2, -1, 1, 2]},
        'time_stretch': {'rate': [0.8, 0.9, 1.1, 1.2]},
        'add_noise': {'noise_factor': 0.005},
    }
}

# ==================== VISUALIZATION SETTINGS ====================
PLOT_CONFIG = {
    'figsize': (12, 6),
    'dpi': 100,
    'style': 'seaborn-v0_8-darkgrid',
    'color_palette': 'husl',
    'save_plots': True,
    'plot_format': 'png',
}

# ==================== REAL-TIME DETECTION SETTINGS ====================
REALTIME_CONFIG = {
    'chunk_duration': 3.0,        # Duration of each recording chunk
    'overlap': 0.5,               # Overlap between chunks
    'threshold_confidence': 0.5,  # Minimum confidence to display prediction
    'device_index': None,         # None for default microphone
}

# ==================== LOGGING ====================
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'log_file': PROJECT_ROOT / 'training.log',
}

# ==================== REPRODUCIBILITY ====================
RANDOM_SEED = 42

# Set random seeds for reproducibility
import numpy as np
import random
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# TensorFlow random seed
try:
    import tensorflow as tf
    tf.random.set_seed(RANDOM_SEED)
except ImportError:
    pass

print(f"Configuration loaded. Project root: {PROJECT_ROOT}")
