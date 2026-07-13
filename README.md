# 🩺 AI Dermatology - Full Stack Application

A modern AI skin lesion classifier with FastAPI backend and interactive Vue.js frontend.

## 📁 Project Structure

```
├── app.py                 # FastAPI backend
├── index.html            # Frontend (Vue.js)
├── requirements.txt      # Python dependencies
├── ai_derm_colab_notebook.py  # Original training code
├── best_ham10000.pth    # Trained model weights
└── ham10000/            # Dataset folder
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Backend (FastAPI)

```bash
python app.py
```

Or with auto-reload (for development):
```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

**Backend will be available at:** `http://localhost:8000`
**API Docs:** `http://localhost:8000/docs` (Swagger UI)

### 3. Open Frontend

Simply open `index.html` in your browser or use a simple HTTP server:

```bash
# Python 3
python -m http.server 8080

# Then open: http://localhost:8080
```

## 📊 API Endpoints

### POST `/predict`
Upload an image and get predictions with visualization

**Request:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "accept: application/json" \
  -F "file=@image.jpg"
```

**Response:**
```json
{
  "prediction": "Melanoma",
  "confidence": 0.95,
  "probabilities": {
    "Actinic keratosis": 0.01,
    "Basal cell carcinoma": 0.01,
    "Benign keratosis": 0.01,
    "Dermatofibroma": 0.01,
    "Melanoma": 0.95,
    "Nevus": 0.01,
    "Vascular lesion": 0.0
  },
  "visualization": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
}
```

### GET `/`
Health check

### GET `/classes`
Get list of all classification classes

---

## 🌐 Deployment Options (FREE)

### Option 1: **Render.com** (Recommended - Easiest)
1. Push code to GitHub
2. Connect Render.com to GitHub repo
3. Deploy in 2 minutes
4. **Cost:** Free tier available

**Steps:**
```bash
# Create .git and push to GitHub
git init
git add .
git commit -m "Initial commit"
git push origin main
```

Then on Render.com dashboard:
- Click "New +" → "Web Service"
- Select your GitHub repo
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
- Deploy!

### Option 2: **Railway.app**
1. Connect GitHub repo
2. Add `PORT` env variable
3. Deploy with one click

### Option 3: **Replit**
1. Upload files to Replit
2. Add environment variables
3. Click "Run"

---

## 🔧 Configuration

### Change API URL in Frontend
Edit `index.html` line 261:
```javascript
apiUrl: 'http://localhost:8000' // Change this for production
```

For production, update to your deployed backend URL:
```javascript
apiUrl: 'https://your-app.onrender.com'
```

### Environment Variables (for deployment)
```bash
PORT=8000
DEVICE=cpu  # or 'cuda' if GPU available
```

---

## 🎯 Features

✅ **Real-time Predictions** - Get results instantly  
✅ **Grad-CAM Visualization** - See what the AI focuses on  
✅ **Confidence Scores** - Probability for each class  
✅ **Beautiful UI** - Modern, responsive design  
✅ **CORS Enabled** - Works with any frontend  
✅ **Auto API Docs** - Swagger UI at `/docs`

---

## 📱 Supported Classes

1. Actinic keratosis
2. Basal cell carcinoma
3. Benign keratosis
4. Dermatofibroma
5. Melanoma
6. Nevus
7. Vascular lesion

---

## 🐛 Troubleshooting

### Error: "Model not found"
- Ensure `best_ham10000.pth` exists in the project root
- Check file path in `app.py`

### CORS Error in Frontend
- Make sure FastAPI is running with CORS enabled
- Update `apiUrl` in `index.html` to match your backend

### Port Already in Use
```bash
# Use different port
uvicorn app:app --port 8001
```

### GPU Support
If you have CUDA available, modify line 32 in `app.py`:
```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

---

## 📚 Stack

- **Backend:** FastAPI + PyTorch + EfficientNet-B0
- **Frontend:** Vue.js 3 (no build step needed)
- **Model:** timm (PyTorch Image Models)
- **Visualization:** Grad-CAM

---

## 📄 License

MIT License - Feel free to use and modify!

---

## 💡 Next Steps

1. ✅ Deploy backend to Render/Railway
2. ✅ Update frontend API URL
3. ✅ Share your app with others
4. ✅ Collect feedback and iterate

**Happy deploying! 🚀**
