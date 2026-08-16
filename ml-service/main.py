from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import os

# ============================================
# FastAPI App
# ============================================
app = FastAPI(
    title="Clarasta Career Guidance ML",
    description="ML based stream & career recommendation for students",
    version="1.0.0"
)

# CORS (Frontend se call karne ke liye)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================
# Load Model + Encoders
# ============================================
MODEL_DIR = "model"

try:
    model = joblib.load(os.path.join(MODEL_DIR, "career_model.joblib"))
    le_interest = joblib.load(os.path.join(MODEL_DIR, "le_interest.joblib"))
    le_subject = joblib.load(os.path.join(MODEL_DIR, "le_subject.joblib"))
    le_goal = joblib.load(os.path.join(MODEL_DIR, "le_goal.joblib"))
    le_work = joblib.load(os.path.join(MODEL_DIR, "le_work.joblib"))
    le_recommendation = joblib.load(os.path.join(MODEL_DIR, "le_recommendation.joblib"))
    print("Model and encoders loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# ============================================
# Input Schema (Pydantic)
# ============================================
class StudentInput(BaseModel):
    class_level: int = Field(..., ge=8, le=12, example=10, description="Student class (8 to 12)")
    interest: str = Field(..., example="coding", description="Main interest of student")
    strong_subject: str = Field(..., example="maths", description="Strongest subject")
    future_goal: str = Field(..., example="high_salary", description="Future goal")
    work_style: str = Field(..., example="solo", description="Preferred work style")

    class Config:
        json_schema_extra = {
            "example": {
                "class_level": 10,
                "interest": "coding",
                "strong_subject": "maths",
                "future_goal": "high_salary",
                "work_style": "solo"
            }
        }

# ============================================
# Routes
# ============================================
@app.get("/")
def home():
    return {
        "message": "Clarasta Career ML Service is running",
        "status": "ok",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    if model is None:
        return {"status": "error", "message": "Model not loaded"}
    return {"status": "ok", "message": "Model loaded successfully"}


@app.post("/predict")
def predict(data: StudentInput):
    # Check if model is loaded
    if model is None:
        raise HTTPException(
            status_code=500,
            detail="Model not loaded. Please train the model first."
        )

    try:
        # Encode inputs
        interest_enc = le_interest.transform([data.interest.lower().strip()])[0]
        subject_enc = le_subject.transform([data.strong_subject.lower().strip()])[0]
        goal_enc = le_goal.transform([data.future_goal.lower().strip()])[0]
        work_enc = le_work.transform([data.work_style.lower().strip()])[0]

        # Create feature array
        features = [[
            data.class_level,
            interest_enc,
            subject_enc,
            goal_enc,
            work_enc
        ]]

        # Predict
        prediction = model.predict(features)[0]
        recommendation = le_recommendation.inverse_transform([prediction])[0]

        # Extra helpful message
        if data.class_level <= 10:
            message = f"Class {data.class_level} ke liye recommended stream: {recommendation}"
        else:
            message = f"Class {data.class_level} ke liye recommended career path: {recommendation}"

        return {
            "success": True,
            "class_level": data.class_level,
            "recommendation": recommendation,
            "message": message,
            "inputs": {
                "interest": data.interest,
                "strong_subject": data.strong_subject,
                "future_goal": data.future_goal,
                "work_style": data.work_style
            }
        }

    except ValueError as e:
        # Jab input trained values me na ho
        raise HTTPException(
            status_code=400,
            detail={
                "success": False,
                "message": "Invalid input value. Please use supported values.",
                "supported": {
                    "interest": list(le_interest.classes_),
                    "strong_subject": list(le_subject.classes_),
                    "future_goal": list(le_goal.classes_),
                    "work_style": list(le_work.classes_)
                },
                "error": str(e)
            }
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail={
                "success": False,
                "message": "Something went wrong during prediction",
                "error": str(e)
            }
        )