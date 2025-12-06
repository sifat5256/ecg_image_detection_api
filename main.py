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
    allow_origins=["*"],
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
        
        print(f"Loading model from {MODEL_PATH}...")
        
        # Load model with compile=False to avoid compatibility issues
        model = load_model(MODEL_PATH, compile=False)
        
        # Manually compile the model
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("✅ Model loaded and compiled successfully")
        
        # Print model summary for debugging
        print("\n📊 Model Summary:")
        model.summary()
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        traceback.print_exc()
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
            "health": "/health (GET)",
            "docs": "/docs (Swagger UI)"
        }
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy" if model is not None else "unhealthy",
        "model_loaded": model is not None
    }

@app.post("/predict")
async def predict_ecg_image(file: UploadFile = File(...)):
    try:
        if model is None:
            return {
                "error": "Model not loaded. Please check server logs.",
                "status": "error"
            }
        
        # Validate file type
        allowed_extensions = (".jpg", ".jpeg", ".png", ".jfif", ".bmp")
        if not file.filename.lower().endswith(allowed_extensions):
            return {
                "error": f"Unsupported file type. Allowed: {', '.join(allowed_extensions)}",
                "status": "error"
            }

        print(f"📥 Processing file: {file.filename}")

        # Read image bytes
        image_bytes = await file.read()
        print(f"📏 File size: {len(image_bytes)} bytes")
        
        # Convert bytes to numpy array (like cv2.imread)
        nparr = np.frombuffer(image_bytes, np.uint8)
        img_array = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img_array is None:
            return {
                "error": "Failed to decode image. Please ensure it's a valid image file.",
                "status": "error"
            }
        
        print(f"🖼️ Image shape before resize: {img_array.shape}")
        
        # Resize (matches training)
        img_array = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
        print(f"🖼️ Image shape after resize: {img_array.shape}")
        
        # Normalize to [0, 1] range
        img_array = img_array.astype(np.float32) / 255.0
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        print(f"🖼️ Final input shape: {img_array.shape}")

        # Predict
        print("🔮 Running prediction...")
        predictions = model.predict(img_array, verbose=0)[0]
        print(f"📊 Raw predictions: {predictions}")

        # Get results
        predicted_index = int(np.argmax(predictions))
        predicted_class = class_names[predicted_index]
        confidence = float(predictions[predicted_index] * 100)

        # All probabilities
        probs = {
            class_names[i]: round(float(predictions[i] * 100), 2) 
            for i in range(len(class_names))
        }

        print(f"✅ Prediction: {predicted_class} ({confidence:.2f}%)")

        return {
            "status": "success",
            "predicted_class": predicted_class,
            "confidence": round(confidence, 2),
            "probabilities": probs,
            "predicted_index": predicted_index
        }

    except Exception as e:
        print(f"❌ Error during prediction: {str(e)}")
        traceback.print_exc()
        return {
            "error": str(e),
            "status": "error"
        }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)