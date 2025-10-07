from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from deepface import DeepFace
import tempfile
import uvicorn
import os
from sumcalc import add

app = FastAPI(title="Face Verification API", description="Upload two images to verify if faces match.")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Allowed formats
ALLOWED_FORMATS = {"image/jpeg", "image/png", "image/jpg", "image/webp"}

# Supported DeepFace models & detectors
SUPPORTED_MODELS = ["VGG-Face", "Facenet", "ArcFace", "OpenFace", "DeepFace"]
SUPPORTED_DETECTORS = ["mtcnn", "opencv", "retinaface", "mediapipe", "ssd", "dlib"]

@app.get("/options/")
async def get_options():
    """
    Returns all available face recognition models and detector backends.
    """
    return JSONResponse({
        "models": SUPPORTED_MODELS,
        "detectors": SUPPORTED_DETECTORS
    })

@app.post("/compare-faces/")
async def compare_faces(
    file1: UploadFile = File(...),
    file2: UploadFile = File(...),
    model: str = Form("Facenet"),
    detector: str = Form("opencv"),
):
    # ✅ Validate file formats
    if file1.content_type not in ALLOWED_FORMATS:
        raise HTTPException(status_code=400, detail=f"File1 format not supported. Allowed: {ALLOWED_FORMATS}")
    if file2.content_type not in ALLOWED_FORMATS:
        raise HTTPException(status_code=400, detail=f"File2 format not supported. Allowed: {ALLOWED_FORMATS}")

    # ✅ Validate model and detector
    if model not in SUPPORTED_MODELS:
        raise HTTPException(status_code=400, detail=f"Invalid model. Supported: {SUPPORTED_MODELS}")
    if detector not in SUPPORTED_DETECTORS:
        raise HTTPException(status_code=400, detail=f"Invalid detector. Supported: {SUPPORTED_DETECTORS}")

    try:
        # ✅ Save temporary images
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as f1, \
             tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as f2:
            f1.write(await file1.read())
            f2.write(await file2.read())
            f1.flush()
            f2.flush()

            # ✅ Run DeepFace
            result = DeepFace.verify(
                f1.name, f2.name,
                model_name=model,
                detector_backend=detector,
                enforce_detection=True
            )

        # ✅ Clean temp files
        os.remove(f1.name)
        os.remove(f2.name)

        return JSONResponse({
            "match": bool(result.get("verified", False)),
            "distance": float(result.get("distance", -1)),
            "threshold": float(result.get("threshold", -1)),
            "model": model,
            "detector": detector,
            "message": "✅ Faces match" if result.get("verified", False) else "❌ Faces do not match"
        })

    except ValueError as ve:
        raise HTTPException(status_code=422, detail=f"Face detection error: {str(ve)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)



# npm create vite@latest face-compare-frontend
# cd face-compare-frontend
# npm install
# npm install tailwindcss postcss autoprefixer
# npx tailwindcss init -p