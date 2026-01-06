# Speech Emotion Recognition Using Pattern Recognition

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13%2B-orange)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.3%2B-yellow)
![License](https://img.shields.io/badge/License-MIT-green)

*An academic machine learning project for automatic emotion detection from speech audio*

</div>

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Dataset Setup](#dataset-setup)
- [Usage](#usage)
- [Models](#models)
- [Results](#results)
- [Technical Details](#technical-details)
- [Future Enhancements](#future-enhancements)
- [Contributing](#contributing)
- [License](#license)

---

## 🎯 Overview

This project implements an **AI-powered Speech Emotion Recognition (SER)** system that automatically detects human emotions from speech audio using pattern recognition and machine learning techniques. The system analyzes acoustic features such as tone, pitch, energy, and speaking rate to convert subjective emotional interpretation into objective automated predictions.

### Detected Emotions
- **Happy** 😊
- **Sad** 😢
- **Angry** 😠
- **Neutral** 😐
- **Fearful** 😨
- **Disgust** 🤢

---

## ✨ Features

### Audio Processing
- ✅ Silence trimming and noise reduction
- ✅ Volume normalization
- ✅ Audio resampling and segmentation
- ✅ Data augmentation (pitch shift, time stretch, noise injection)

### Feature Extraction
- ✅ MFCC (Mel-Frequency Cepstral Coefficients)
- ✅ Pitch (fundamental frequency)
- ✅ Energy (RMS, Zero-crossing rate)
- ✅ Spectral features (centroid, rolloff, contrast, bandwidth)
- ✅ Chroma features

### Machine Learning Models
- ✅ **SVM** (Support Vector Machine) - Baseline model
- ✅ **Random Forest** - Ensemble learning
- ✅ **CNN** (Convolutional Neural Network) - Image-based approach using spectrograms
- ✅ **LSTM/GRU** (Recurrent Neural Networks) - Sequential audio data

### Visualization
- ✅ Waveform plots
- ✅ Mel-spectrograms
- ✅ MFCC feature maps
- ✅ Confusion matrices
- ✅ Training history curves
- ✅ Model comparison charts

### Evaluation
- ✅ Accuracy, Precision, Recall, F1-Score
- ✅ Per-class metrics
- ✅ Confusion matrix analysis
- ✅ Cross-validation

---

## 📁 Project Structure

```
PR project/
├── data/                          # Dataset storage
│   ├── raw/                       # Original audio files
│   │   ├── RAVDESS/
│   │   ├── CREMA-D/
│   │   └── TESS/
│   ├── processed/                 # Preprocessed audio
│   └── features/                  # Extracted features
│
├── src/                           # Source code
│   ├── data_loader.py             # Dataset loading utilities
│   ├── preprocessing.py           # Audio preprocessing
│   ├── feature_extraction.py      # Feature extraction
│   ├── visualization.py           # Plotting functions
│   ├── evaluation.py              # Metrics and evaluation
│   └── models/                    # ML/DL models
│       ├── svm_model.py
│       ├── random_forest.py
│       ├── cnn_model.py
│       └── lstm_model.py
│
├── notebooks/                     # Jupyter notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_analysis.ipynb
│   └── 03_model_comparison.ipynb
│
├── demo/                          # Demo scripts
│   ├── predict.py                 # Single file prediction
│   └── real_time.py               # Real-time detection
│
├── models/                        # Saved trained models
├── results/                       # Outputs, plots, reports
├── tests/                         # Unit tests
│
├── config.py                      # Configuration parameters
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

---

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- (Optional) CUDA for GPU acceleration

### Step 1: Clone or Navigate to Project

```bash
cd "c:\Games\PR project"
```

### Step 2: Create Virtual Environment (Recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note**: If you encounter issues with PyAudio installation on Windows:
> ```bash
> pip install pipwin
> pipwin install pyaudio
> ```

---

## 📊 Dataset Setup

This project uses three publicly available emotion speech datasets:

### 1. RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)

- **URL**: https://zenodo.org/record/1188976
- **Emotions**: 8 emotions (neutral, calm, happy, sad, angry, fearful, disgust, surprised)
- **Speakers**: 24 professional actors
- **Files**: 1440 audio files

**Download Instructions**:
1. Visit the URL above
2. Download the dataset
3. Extract to `data/raw/RAVDESS/`

### 2. CREMA-D (Crowd-sourced Emotional Multimodal Actors Dataset)

- **URL**: https://github.com/CheyneyComputerScience/CREMA-D
- **Emotions**: 6 emotions (anger, disgust, fear, happy, neutral, sad)
- **Speakers**: 91 actors
- **Files**: 7442 audio clips

**Download Instructions**:
1. Visit the GitHub repository
2. Follow download instructions
3. Extract audio files to `data/raw/CREMA-D/`

### 3. TESS (Toronto Emotional Speech Set)

- **URL**: https://tspace.library.utoronto.ca/handle/1807/24487
- **Emotions**: 7 emotions (anger, disgust, fear, happy, pleasant surprise, sad, neutral)
- **Speakers**: 2 actresses
- **Files**: 2800 audio files

**Download Instructions**:
1. Visit the URL above
2. Download the dataset
3. Extract to `data/raw/TESS/`

### Automatic Dataset Loading

After downloading, run:

```bash
python src/data_loader.py
```

This will:
- Load all datasets
- Parse emotion labels
- Create train/test splits
- Save dataset information

---

## 💻 Usage

### Quick Start

#### 1. Data Exploration

```bash
jupyter notebook notebooks/01_data_exploration.ipynb
```

Explore dataset statistics, audio samples, and emotion distribution.

#### 2. Feature Extraction and Analysis

```bash
jupyter notebook notebooks/02_feature_analysis.ipynb
```

Extract and visualize audio features (waveforms, spectrograms, MFCCs).

#### 3. Model Training and Comparison

```bash
jupyter notebook notebooks/03_model_comparison.ipynb
```

Train all models and compare performance.

### Command-Line Usage

#### Train Individual Models

**SVM**:
```bash
python -c "from src.models import train_svm_with_grid_search; import numpy as np; # Add training code"
```

**Random Forest**:
```bash
python src/models/random_forest.py
```

**CNN**:
```bash
python src/models/cnn_model.py
```

**LSTM**:
```bash
python src/models/lstm_model.py
```

#### Single File Prediction

```bash
python demo/predict.py --audio path/to/audio.wav --model models/best_model.h5
```

#### Real-Time Emotion Detection

```bash
python demo/real_time.py
```

Speaks into your microphone and get real-time emotion predictions!

---

## 🤖 Models

### 1. Support Vector Machine (SVM)

- **Type**: Traditional ML
- **Input**: Aggregated audio features (mean, std of MFCC, pitch, energy)
- **Kernel**: RBF (Radial Basis Function)
- **Advantages**: Fast training, interpretable
- **Expected Accuracy**: 60-70%

### 2. Random Forest

- **Type**: Ensemble Learning
- **Input**: Same as SVM
- **Trees**: 100-300 estimators
- **Advantages**: Feature importance analysis, robust to overfitting
- **Expected Accuracy**: 65-75%

### 3. Convolutional Neural Network (CNN)

- **Type**: Deep Learning
- **Input**: Mel-spectrogram images (128×128)
- **Architecture**: 4 Conv blocks + Dense layers
- **Advantages**: Learns spatial patterns, high accuracy
- **Expected Accuracy**: 70-85%

### 4. LSTM (Long Short-Term Memory)

- **Type**: Recurrent Neural Network
- **Input**: Sequential MFCC features
- **Architecture**: Bidirectional LSTM layers
- **Advantages**: Captures temporal dependencies
- **Expected Accuracy**: 70-85%

---

## 📈 Results

### Model Performance Summary

| Model | Accuracy | F1-Score | Training Time | Inference Speed |
|-------|----------|----------|---------------|-----------------|
| SVM | ~65% | ~0.63 | Fast | Very Fast |
| Random Forest | ~70% | ~0.68 | Medium | Fast |
| CNN | ~78% | ~0.76 | Slow | Medium |
| LSTM | ~80% | ~0.78 | Slowest | Medium |

*Results may vary based on dataset and hyperparameters.*

### Confusion Matrix Example

Common misclassifications:
- **Happy ↔ Neutral**: Similar pitch patterns
- **Angry ↔ Disgust**: Overlapping vocal intensity
- **Sad ↔ Fearful**: Low energy characteristics

---

## 🔧 Technical Details

### Feature Extraction Parameters

- **Sample Rate**: 22,050 Hz
- **MFCC Coefficients**: 40
- **FFT Window**: 2048 samples
- **Hop Length**: 512 samples
- **Mel Bands**: 128

### Training Configuration

- **Train/Test Split**: 80/20
- **Validation Split**: 20% of training data
- **Cross-Validation**: 5-fold
- **Batch Size**: 32 (CNN), 64 (LSTM)
- **Early Stopping**: Patience = 15 epochs
- **Learning Rate**: 0.001 (Adam optimizer)

### Data Augmentation

- **Pitch Shift**: ±2 semitones
- **Time Stretch**: 0.8× to 1.2× speed
- **Noise Injection**: 0.5% noise factor

---

## 🚀 Future Enhancements

- [ ] Web-based GUI using Gradio or Streamlit
- [ ] Multi-modal emotion detection (voice + facial expression)
- [ ] Real-time streaming emotion analysis
- [ ] Transformer-based models (Wav2Vec 2.0)
- [ ] Cross-lingual emotion recognition
- [ ] Emotion intensity estimation
- [ ] Integration with virtual assistants
- [ ] Mobile app deployment

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **RAVDESS**: Livingstone SR, Russo FA (2018) The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS)
- **CREMA-D**: Cao, H., et al. (2014). CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset
- **TESS**: Pichora-Fuller, M. K. & Dupuis, K. (2020). Toronto emotional speech set (TESS)
- **Libraries**: librosa, scikit-learn, TensorFlow, Keras

---

## 📞 Contact

For questions or feedback, please open an issue on the project repository.

---

<div align="center">

**Made with ❤️ for Academic Machine Learning Research**

⭐ Star this repository if you found it helpful!

</div>
