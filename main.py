from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.models import load_model
import numpy as np
import io
import traceback
import os
import cv2

# Initialize FastAPI
app = FastAPI(
    title="ECG CNN-LSTM Prediction API",
    description="AI-powered ECG image classification",
    version="1.0.0"
)

# Enable CORS for mobile/web apps
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins (for development)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model on startup
MODEL_PATH = "cnn_lstm_hybrid_model.h5"
model = None

@app.on_event("startup")
async def load_model_on_startup():
    global model
    try:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
        
        model = load_model(MODEL_PATH)
        print("✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        raise

# Class names (MUST match training order)
class_names = [
    "Abnormal Heartbeat Patients",
    "Myocardial Infarction Patients",
    "Normal Person",
    "Patient that have History of Myocardial Infraction"
]

IMG_SIZE = 128

@app.get("/")
def root():
    return {
        "message": "ECG CNN-LSTM Model API",
        "status": "running",
        "model_loaded": model is not None,
        "classes": class_names,
        "endpoints": {
            "predict": "/predict (POST)",
            "health": "/health (GET)"
        }
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }

@app.post("/predict")
async def predict_ecg_image(file: UploadFile = File(...)):
    try:
        if model is None:
            return {"error": "Model not loaded"}
        
        # Validate file type
        if not file.filename.lower().endswith((".jpg", ".jpeg", ".png", ".jfif")):
            return {"error": "Unsupported file type. Upload JPG/PNG/JFIF image."}

        # Read image bytes
        image_bytes = await file.read()
        
        # Convert bytes to numpy array (like cv2.imread)
        nparr = np.frombuffer(image_bytes, np.uint8)
        img_array = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img_array is None:
            return {"error": "Failed to decode image"}
        
        # Resize (matches training)
        img_array = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
        
        # Normalize
        img_array = img_array.astype(np.float32) / 255.0
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        predictions = model.predict(img_array, verbose=0)[0]

        # Get results
        predicted_index = int(np.argmax(predictions))
        predicted_class = class_names[predicted_index]
        confidence = float(predictions[predicted_index] * 100)

        # All probabilities
        probs = {class_names[i]: float(predictions[i] * 100) for i in range(len(class_names))}

        return {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "probabilities": probs,
            "predicted_index": predicted_index
        }

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)