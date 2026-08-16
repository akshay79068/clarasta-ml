from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import joblib
import os

data = {
    "class_level": [
        # Class 9-10 (Stream focus)
        9, 9, 9, 9, 10, 10, 10, 10,
        # Class 11-12 (Career focus)
        11, 11, 11, 11, 12, 12, 12, 12, 11, 12
    ],
    "interest": [
        "coding", "biology", "business", "drawing", "coding", "biology", "business", "drawing",
        "coding", "biology", "business", "design", "coding", "biology", "business", "design", "coding", "biology"
    ],
    "strong_subject": [
        "maths", "science", "sst", "arts", "maths", "science", "sst", "arts",
        "maths", "biology", "accounts", "arts", "physics", "chemistry", "economics", "arts", "maths", "biology"
    ],
    "future_goal": [
        "high_salary", "help_people", "own_business", "creative_work",
        "high_salary", "help_people", "own_business", "creative_work",
        "high_salary", "help_people", "own_business", "creative_work",
        "high_salary", "help_people", "own_business", "creative_work",
        "high_salary", "help_people"
    ],
    "work_style": [
        "solo", "team", "team", "solo", "solo", "team", "team", "solo",
        "solo", "team", "team", "solo", "solo", "team", "team", "solo", "solo", "team"
    ],
    # Final recommendation
    "recommendation": [
        # Class 9-10 → Stream
        "Science Stream", "Science Stream", "Commerce Stream", "Arts Stream",
        "Science Stream", "Science Stream", "Commerce Stream", "Arts Stream",
        # Class 11-12 → Career
        "Software Engineer", "Doctor", "Business / CA", "Designer",
        "Software Engineer", "Doctor", "Business / CA", "Designer",
        "Software Engineer", "Doctor"
    ]
}

df = pd.DataFrame(data)

le_interest = LabelEncoder()
le_subject = LabelEncoder()
le_goal = LabelEncoder()
le_work = LabelEncoder()
le_recommendation = LabelEncoder()

df["interest_enc"] = le_interest.fit_transform(df["interest"])
df["subject_enc"] = le_subject.fit_transform(df["strong_subject"])
df["goal_enc"] = le_goal.fit_transform(df["future_goal"])
df["work_enc"] = le_work.fit_transform(df["work_style"])
df["recommendation_enc"] = le_recommendation.fit_transform(df["recommendation"])

# Features
X = df[["class_level", "interest_enc", "subject_enc", "goal_enc", "work_enc"]]
y = df["recommendation_enc"]

model = DecisionTreeClassifier(max_depth=5, random_state=42)
model.fit(X, y)

os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/career_model.joblib")
joblib.dump(le_interest, "model/le_interest.joblib")
joblib.dump(le_subject, "model/le_subject.joblib")
joblib.dump(le_goal, "model/le_goal.joblib")
joblib.dump(le_work, "model/le_work.joblib")
joblib.dump(le_recommendation, "model/le_recommendation.joblib")

print("Model trained successfully!")
print("Recommendations:", list(le_recommendation.classes_))