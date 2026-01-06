"""
Flask Backend API for Speech Emotion Recognition Website
Serves the frontend and provides prediction API
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import sys
import os
from pathlib import Path
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import config
from src.preprocessing import preprocess_audio
from src.feature_extraction import extract_features_from_file, features_to_vector

# Initialize Flask app
app = Flask(__name__, static_folder='website', static_url_path='')
CORS(app)

# Load model if available
MODEL = None
MODEL_PATH = None

def load_model():
    """Load trained model if available."""
    global MODEL, MODEL_PATH
    
    models_dir = project_root / 'models'
    if models_dir.exists():
        # Look for trained models
        for pattern in ['*.pkl', '*.h5']:
            models = list(models_dir.glob(pattern))
            if models:
                MODEL_PATH = models[0]
                break
        
        if MODEL_PATH:
            try:
                if MODEL_PATH.suffix == '.pkl':
                    import joblib
                    MODEL = joblib.load(MODEL_PATH)
                    print(f"[OK] Loaded model: {MODEL_PATH}")
                else:
                    from tensorflow import keras
                    MODEL = keras.models.load_model(MODEL_PATH)
                    print(f"[OK] Loaded deep learning model: {MODEL_PATH}")
            except Exception as e:
                print(f"[WARNING] Could not load model: {e}")
                MODEL = None

# Load model on startup
load_model()


@app.route('/')
def index():
    """Serve the main website."""
    return send_from_directory('website', 'index.html')


@app.route('/<path:path>')
def serve_static(path):
    """Serve static files."""
    return send_from_directory('website', path)


@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Predict emotion from uploaded audio file.
    
    Returns:
        JSON with emotion, confidence, and probabilities
    """
    try:
        # Check if audio file is in request
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400
        
        audio_file = request.files['audio']
        
        if audio_file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Save temporarily
        temp_dir = project_root / 'temp'
        temp_dir.mkdir(exist_ok=True)
        temp_path = temp_dir / 'upload.wav'
        
        audio_file.save(str(temp_path))
        
        try:
            if MODEL is not None:
                # Use real model
                features = extract_features_from_file(str(temp_path), use_statistics=True, preprocess=True)
                feature_vector = features_to_vector(features).reshape(1, -1)
                
                prediction = MODEL.predict(feature_vector)[0]
                probabilities = MODEL.predict_proba(feature_vector)[0]
                
                predicted_emotion = config.INT_TO_EMOTION[prediction]
                confidence = float(probabilities[prediction])
                prob_dict = {config.INT_TO_EMOTION[i]: float(prob) for i, prob in enumerate(probabilities)}
            else:
                # Demo mode - random prediction
                predicted_emotion, confidence, prob_dict = generate_demo_prediction()
            
            # Clean up temp file
            if temp_path.exists():
                temp_path.unlink()
            
            return jsonify({
                'emotion': predicted_emotion,
                'confidence': confidence,
                'probabilities': prob_dict,
                'model_status': 'trained' if MODEL else 'demo'
            })
        
        except Exception as e:
            # Clean up on error
            if temp_path.exists():
                temp_path.unlink()
            raise e
    
    except Exception as e:
        print(f"Error in prediction: {e}")
        return jsonify({'error': str(e)}), 500


def generate_demo_prediction():
    """Generate demo prediction when no model is available."""
    emotions = config.TARGET_EMOTIONS
    probs = np.random.dirichlet(np.ones(len(emotions)) * 2)
    predicted_idx = np.argmax(probs)
    predicted_emotion = emotions[predicted_idx]
    confidence = probs[predicted_idx]
    prob_dict = {emotion: float(prob) for emotion, prob in zip(emotions, probs)}
    
    return predicted_emotion, confidence, prob_dict


@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': MODEL is not None,
        'model_path': str(MODEL_PATH) if MODEL_PATH else None
    })


if __name__ == '__main__':
    print("="*70)
    print("SPEECH EMOTION RECOGNITION - WEB SERVER")
    print("="*70)
    print(f"\nModel Status: {'Loaded' if MODEL else 'Demo Mode'}")
    if MODEL:
        print(f"Model Path: {MODEL_PATH}")
    else:
        print("[WARNING] No trained model found. Running in demo mode.")
        print("  Train a model first for real predictions!")
    
    print("\n" + "="*70)
    print("Starting Flask web server...")
    print("="*70)
    print("\nAccess the website at: http://localhost:5000")
    print("="*70)
    
    # Run Flask server
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True,
        use_reloader=False
    )
