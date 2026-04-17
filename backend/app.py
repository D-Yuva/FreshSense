from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import uuid
from model import get_model, preprocess_image, get_gradcam_heatmap, save_gradcam, CLASSES
import tensorflow as tf
import numpy as np

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def home():
    return "FreshSense AI Backend is running! Access the app via the Flutter frontend or use the /predict endpoint."

# Load the model (using generic weights for demonstration if no local weights exist)
MODEL_PATH = 'backend/freshness_model.h5'
try:
    if os.path.exists(MODEL_PATH):
        model = get_model()
        model.load_weights(MODEL_PATH)
    else:
        # Load pre-trained MobileNetV2 with ImageNet as a base if no weight file is found
        model = get_model()
        print("Using base model for demonstration. Train the model to get better results.")
except Exception as e:
    print(f"Error loading model: {e}")
    model = get_model()

def calculate_freshness_score(preds):
    """
    Infers a 0-100 score from 2 classes (Fresh, Rotten).
    """
    fresh_prob = float(preds[0][0])
    rotten_prob = float(preds[0][1])
    
    # Simple score: Fresh probability * 100
    return round(fresh_prob * 100, 1)

def infer_display_results(preds, score):
    """
    Maps 2-class prediction to 3-state UI (Fresh, Medium, Rotten).
    """
    fresh_prob = float(preds[0][0])
    rotten_prob = float(preds[0][1])
    
    if fresh_prob > 0.8:
        return "Fresh", score
    elif rotten_prob > 0.8:
        return "Rotten", score
    else:
        # If neither is highly certain, it's "Medium"
        return "Medium", score

def get_explanation(class_idx, score):
    """
    Provides a simple AI explanation for the prediction.
    """
    if class_idx == 0:  # Fresh
        return "The fruit appears fresh with minimal surface defects. The highlighted areas show typical healthy skin textures."
    elif class_idx == 1:  # Medium
        return f"The fruit shows signs of aging. The heatmap highlights areas with potential discoloration or early bruising (Score: {score})."
    else:  # Rotten
        return "Critical decay detected. The Grad-CAM heatmap highlights significant surface irregularities and spoilage markers."

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    
    file = request.files['image']
    filename = str(uuid.uuid4()) + ".jpg"
    img_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(img_path)
    
    # 1. Preprocess
    img_array = preprocess_image(img_path)
    
    # 2. Predict
    preds = model.predict(img_array)
    score = calculate_freshness_score(preds)
    class_name, display_score = infer_display_results(preds, score)
    
    # Explanation logic mapping
    if class_name == "Fresh": class_idx = 0
    elif class_name == "Medium": class_idx = 1
    else: class_idx = 2
    
    # 3. Grad-CAM
    try:
        heatmap = get_gradcam_heatmap(model, img_array)
        cam_filename = "cam_" + filename
        cam_path = os.path.join(UPLOAD_FOLDER, cam_filename)
        save_gradcam(img_path, heatmap, cam_path)
    except Exception as e:
        print(f"Grad-CAM error: {e}")
        cam_filename = filename # Fallback to original image if Grad-CAM fails
    
    # 4. Response
    response = {
        "class": class_name,
        "score": score,
        "explanation": get_explanation(class_idx, score),
        "heatmap_url": f"/uploads/{cam_filename}"
    }
    
    return jsonify(response)

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5001, debug=True)
