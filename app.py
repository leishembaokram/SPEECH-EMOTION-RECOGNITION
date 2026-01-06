"""
Speech Emotion Recognition - Live Web Interface
A Gradio-based web application for real-time emotion detection from audio.
"""

import sys
sys.path.append('.')

import gradio as gr
import numpy as np
import librosa
import matplotlib.pyplot as plt
from pathlib import Path
import io
from PIL import Image

import config
from src.preprocessing import preprocess_audio
from src.feature_extraction import extract_features_from_file, features_to_vector, extract_mel_spectrogram
from src.visualization import plot_waveform, plot_spectrogram

# Try to load a trained model if available
MODEL_PATH = None
model = None

# Check for available models
model_dir = Path('models')
if model_dir.exists():
    # Look for trained models
    for pattern in ['*.pkl', '*.h5']:
        models = list(model_dir.glob(pattern))
        if models:
            MODEL_PATH = models[0]
            break

# Load model if found
if MODEL_PATH:
    try:
        if MODEL_PATH.suffix == '.pkl':
            import joblib
            model = joblib.load(MODEL_PATH)
            print(f"[OK] Loaded model: {MODEL_PATH}")
        else:
            from tensorflow import keras
            model = keras.models.load_model(MODEL_PATH)
            print(f"[OK] Loaded deep learning model: {MODEL_PATH}")
    except Exception as e:
        print(f"[WARNING] Could not load model: {e}")
        model = None


def create_demo_prediction():
    """Create a demo prediction when no model is available."""
    emotions = config.TARGET_EMOTIONS
    # Simulate realistic probabilities
    probs = np.random.dirichlet(np.ones(len(emotions)) * 2)
    predicted_idx = np.argmax(probs)
    predicted_emotion = emotions[predicted_idx]
    confidence = probs[predicted_idx]
    
    return predicted_emotion, confidence, dict(zip(emotions, probs))


def predict_emotion(audio_file):
    """
    Predict emotion from uploaded audio file.
    
    Args:
        audio_file: Path to audio file or tuple (sample_rate, audio_data)
    
    Returns:
        Tuple of (prediction_text, visualization_image, probability_plot)
    """
    try:
        # Handle different input types
        if isinstance(audio_file, tuple):
            # From microphone: (sample_rate, audio_data)
            sr, audio = audio_file
            # Save temporarily
            temp_path = Path('temp_recording.wav')
            import soundfile as sf
            sf.write(temp_path, audio, sr)
            audio_path = str(temp_path)
        else:
            # From file upload
            audio_path = audio_file
        
        # Load and preprocess audio
        audio, sr = preprocess_audio(audio_path)
        
        # Create visualizations
        fig_wave = create_waveform_plot(audio, sr)
        fig_spec = create_spectrogram_plot(audio, sr)
        
        # Predict emotion
        if model is not None:
            # Use real model
            features = extract_features_from_file(audio_path, use_statistics=True, preprocess=True)
            feature_vector = features_to_vector(features).reshape(1, -1)
            
            prediction = model.predict(feature_vector)[0]
            probabilities = model.predict_proba(feature_vector)[0]
            
            predicted_emotion = config.INT_TO_EMOTION[prediction]
            confidence = probabilities[prediction]
            prob_dict = {config.INT_TO_EMOTION[i]: prob for i, prob in enumerate(probabilities)}
        else:
            # Demo mode
            predicted_emotion, confidence, prob_dict = create_demo_prediction()
        
        # Create result text
        emotion_emojis = {
            'happy': '😊',
            'sad': '😢',
            'angry': '😠',
            'neutral': '😐',
            'fearful': '😨',
            'disgust': '🤢'
        }
        
        emoji = emotion_emojis.get(predicted_emotion, '🎭')
        
        result_text = f"""
# {emoji} Detected Emotion: **{predicted_emotion.upper()}**

### Confidence: **{confidence*100:.1f}%**

{'⚠️ **DEMO MODE** - Install a trained model for real predictions' if model is None else '✓ Using trained model'}
"""
        
        # Create probability bar chart
        fig_prob = create_probability_plot(prob_dict)
        
        # Combine visualizations
        combined_viz = combine_plots(fig_wave, fig_spec)
        
        # Clean up temp file
        if isinstance(audio_file, tuple) and Path('temp_recording.wav').exists():
            Path('temp_recording.wav').unlink()
        
        return result_text, combined_viz, fig_prob
        
    except Exception as e:
        error_msg = f"❌ Error: {str(e)}\n\nPlease upload a valid audio file (.wav, .mp3, etc.)"
        return error_msg, None, None


def create_waveform_plot(audio, sr):
    """Create waveform visualization."""
    fig, ax = plt.subplots(figsize=(10, 3))
    time = np.arange(len(audio)) / sr
    ax.plot(time, audio, linewidth=0.5, color='#3498db')
    ax.set_title('Audio Waveform', fontsize=12, fontweight='bold')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Amplitude')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def create_spectrogram_plot(audio, sr):
    """Create spectrogram visualization."""
    fig, ax = plt.subplots(figsize=(10, 3))
    mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    img = librosa.display.specshow(mel_spec_db, sr=sr, x_axis='time', y_axis='mel', 
                                   ax=ax, cmap='viridis')
    ax.set_title('Mel Spectrogram', fontsize=12, fontweight='bold')
    fig.colorbar(img, ax=ax, format='%+2.0f dB')
    plt.tight_layout()
    return fig


def create_probability_plot(prob_dict):
    """Create probability bar chart."""
    emotions = list(prob_dict.keys())
    probs = list(prob_dict.values())
    
    # Sort by probability
    sorted_pairs = sorted(zip(emotions, probs), key=lambda x: x[1], reverse=True)
    emotions, probs = zip(*sorted_pairs)
    
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['#e74c3c' if p == max(probs) else '#3498db' for p in probs]
    bars = ax.barh(emotions, probs, color=colors, alpha=0.8)
    
    ax.set_xlabel('Probability', fontsize=11)
    ax.set_title('Emotion Probability Distribution', fontsize=12, fontweight='bold')
    ax.set_xlim([0, 1])
    
    # Add value labels
    for bar, prob in zip(bars, probs):
        width = bar.get_width()
        ax.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
                f'{prob*100:.1f}%', ha='left', va='center', fontsize=10)
    
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    return fig


def combine_plots(fig1, fig2):
    """Combine two matplotlib figures into one image."""
    # Convert figures to images
    buf1 = io.BytesIO()
    fig1.savefig(buf1, format='png', dpi=100, bbox_inches='tight')
    buf1.seek(0)
    img1 = Image.open(buf1)
    
    buf2 = io.BytesIO()
    fig2.savefig(buf2, format='png', dpi=100, bbox_inches='tight')
    buf2.seek(0)
    img2 = Image.open(buf2)
    
    # Combine vertically
    total_height = img1.height + img2.height
    max_width = max(img1.width, img2.width)
    
    combined = Image.new('RGB', (max_width, total_height), (255, 255, 255))
    combined.paste(img1, (0, 0))
    combined.paste(img2, (0, img1.height))
    
    plt.close(fig1)
    plt.close(fig2)
    
    return combined


# Create Gradio interface
def create_interface():
    """Create the Gradio web interface."""
    
    # Custom CSS for better styling
    custom_css = """
    .gradio-container {
        font-family: 'Arial', sans-serif;
    }
    .output-markdown h1 {
        color: #2c3e50;
        text-align: center;
    }
    .output-markdown h3 {
        color: #34495e;
        text-align: center;
    }
    footer {
        display: none !important;
    }
    """
    
    # Create interface
    with gr.Blocks(css=custom_css, title="Speech Emotion Recognition") as demo:
        gr.Markdown("""
        # 🎭 Speech Emotion Recognition System
        
        Upload an audio file or record your voice to detect emotions!
        
        **Detected Emotions:** Happy 😊 | Sad 😢 | Angry 😠 | Neutral 😐 | Fearful 😨 | Disgust 🤢
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 📤 Input Audio")
                
                # Audio input options
                with gr.Tabs():
                    with gr.TabItem("Upload File"):
                        audio_file = gr.Audio(
                            label="Upload Audio File (.wav, .mp3, etc.)",
                            type="filepath"
                        )
                    
                    with gr.TabItem("Record Audio"):
                        audio_mic = gr.Audio(
                            label="Record from Microphone",
                            type="numpy",
                            sources=["microphone"]
                        )
                
                predict_btn = gr.Button("🎯 Detect Emotion", variant="primary", size="lg")
                
                gr.Markdown("""
                ---
                ### ℹ️ How it works:
                1. Upload an audio file or record your voice
                2. Click "Detect Emotion"
                3. See the predicted emotion with confidence score
                4. View audio visualizations and probability distribution
                """)
            
            with gr.Column(scale=2):
                gr.Markdown("### 📊 Results")
                
                # Output components
                result_text = gr.Markdown(label="Prediction")
                
                with gr.Tabs():
                    with gr.TabItem("Audio Visualization"):
                        viz_plot = gr.Image(label="Waveform & Spectrogram")
                    
                    with gr.TabItem("Probability Distribution"):
                        prob_plot = gr.Plot(label="Emotion Probabilities")
        
        # Bottom info
        gr.Markdown("""
        ---
        **Model Status:** {}
        
        **Project:** Speech Emotion Recognition using Pattern Recognition & Machine Learning
        
        **Datasets:** RAVDESS, CREMA-D, TESS | **Models:** SVM, Random Forest, CNN, LSTM
        """.format("✓ Trained model loaded" if model else "⚠️ Demo mode (no trained model)"))
        
        # Event handlers
        predict_btn.click(
            fn=predict_emotion,
            inputs=[audio_file],
            outputs=[result_text, viz_plot, prob_plot]
        )
        
        predict_btn.click(
            fn=predict_emotion,
            inputs=[audio_mic],
            outputs=[result_text, viz_plot, prob_plot]
        )
        
        # Examples (if we have sample audio)
        examples_dir = Path('examples')
        if examples_dir.exists():
            example_files = list(examples_dir.glob('*.wav'))[:3]
            if example_files:
                gr.Examples(
                    examples=example_files,
                    inputs=audio_file,
                    outputs=[result_text, viz_plot, prob_plot],
                    fn=predict_emotion,
                    cache_examples=False
                )
    
    return demo


if __name__ == "__main__":
    print("="*70)
    print("SPEECH EMOTION RECOGNITION - WEB SERVER")
    print("="*70)
    print(f"\nModel Status: {'Loaded' if model else 'Demo Mode'}")
    if model:
        print(f"Model Path: {MODEL_PATH}")
    else:
        print("[WARNING] No trained model found. Running in demo mode.")
        print("  Train a model first for real predictions!")
    
    print("\n" + "="*70)
    print("Starting web server...")
    print("="*70)
    
    # Create and launch interface
    demo = create_interface()
    
    demo.launch(
        server_name="0.0.0.0",  # Allow external access
        server_port=7860,       # Default Gradio port
        share=True,             # Create sharable link
        show_error=True,
        quiet=False
    )
