# ============================================================
# FastAPI Backend for AI Dermatology Classification
# ============================================================

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import torch
import torch.nn as nn
import cv2
import numpy as np
import io
from PIL import Image
import base64

import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2

try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    HAS_GRAD_CAM = True
except:
    HAS_GRAD_CAM = False

# ============================================================
# Initialize FastAPI App
# ============================================================

app = FastAPI(
    title="AI Dermatology API",
    description="Skin Lesion Classification with Grad-CAM Visualization",
    version="1.0"
)

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# Configuration
# ============================================================

device = torch.device("cpu")
IMG_SIZE = 224
CKPT_PATH = "best_ham10000.pth"

# Class labels (same as training)
CLASSES = {
    0: "Actinic keratosis",
    1: "Basal cell carcinoma",
    2: "Benign keratosis",
    3: "Dermatofibroma",
    4: "Melanoma",
    5: "Nevus",
    6: "Vascular lesion"
}

IDX_TO_LABEL = CLASSES
LABEL_TO_IDX = {v: k for k, v in CLASSES.items()}

# ============================================================
# Load Model at Startup
# ============================================================

try:
    model = timm.create_model(
        "tf_efficientnet_b0",
        pretrained=False,
        num_classes=len(CLASSES)
    ).to(device)
    
    model.load_state_dict(torch.load(CKPT_PATH, map_location=device))
    model.eval()
    print("✅ Model loaded successfully")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

# ============================================================
# Preprocessing
# ============================================================

val_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(),
    ToTensorV2(),
])

# ============================================================
# Helper Functions
# ============================================================

def predict_on_image_array(img_array):
    """
    Predict skin lesion class from image array
    Returns: (prediction_label, probabilities_dict, grad_cam_image_base64)
    """
    if model is None:
        raise Exception("Model not loaded")
    
    # Preprocess
    img_rgb = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
    img_t = val_transform(image=img_rgb)["image"].unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        out = model(img_t)
        probs = torch.softmax(out, dim=1)[0].cpu().numpy()
    
    pred_idx = int(probs.argmax())
    pred_label = IDX_TO_LABEL[pred_idx]
    
    # Generate Grad-CAM visualization (optional)
    img_base64 = None
    if HAS_GRAD_CAM:
        try:
            cam = GradCAM(model=model, target_layers=[model.conv_head])
            grayscale_cam = cam(
                input_tensor=img_t,
                targets=[ClassifierOutputTarget(pred_idx)]
            )[0]
            
            img_disp = img_t.squeeze().cpu().numpy().transpose(1, 2, 0)
            vis = show_cam_on_image(
                np.clip(img_disp, 0, 1),
                grayscale_cam,
                use_rgb=True
            )
            
            # Convert to base64
            vis_pil = Image.fromarray((vis * 255).astype(np.uint8))
            img_buffer = io.BytesIO()
            vis_pil.save(img_buffer, format="PNG")
            img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
        except Exception as e:
            print(f"⚠️ Grad-CAM error: {e}")
    
    return pred_label, probs, img_base64

# ============================================================
# API Endpoints
# ============================================================

@app.get("/")
def read_root():
    """Health check endpoint"""
    return {
        "status": "🚀 API Running",
        "model": "EfficientNet-B0",
        "classes": CLASSES
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Predict skin lesion from uploaded image
    
    Returns:
    {
        "prediction": "Melanoma",
        "confidence": 0.95,
        "probabilities": {
            "Actinic keratosis": 0.01,
            "Melanoma": 0.95,
            ...
        },
        "visualization": "base64_encoded_image"
    }
    """
    try:
        # Read uploaded file
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        # Predict
        pred_label, probs, vis_base64 = predict_on_image_array(img)
        
        # Format probabilities
        probs_dict = {IDX_TO_LABEL[i]: float(probs[i]) for i in range(len(CLASSES))}
        
        return {
            "prediction": pred_label,
            "confidence": float(probs.max()),
            "probabilities": probs_dict,
            "visualization": vis_base64
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/classes")
def get_classes():
    """Get list of all classification classes"""
    return {"classes": CLASSES}

# ============================================================
# Run Server (for development)
# ============================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
