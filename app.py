import base64
import uuid
from flask import Flask, render_template, request, session, redirect, url_for
from pymongo import MongoClient
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime
import joblib
import numpy as np
import cv2
import os
from dotenv import load_dotenv
from backend.preprocessing import preprocess_image_from_array
from backend.feature_extraction import extract_glcm_features, estimate_age_group

load_dotenv()
# ---------------- Flask Setup ----------------
app = Flask(
    __name__,
    template_folder="frontend/templates",
    static_folder="frontend/static"
)
app.secret_key = os.getenv("FLASK_SECRET_KEY")
# Custom filter to display images
@app.template_filter('b64encode')
def b64encode_filter(data):
    return base64.b64encode(data).decode('utf-8')

# ---------------- MongoDB Setup ----------------
client = MongoClient(os.getenv("MONGO_URI"))  # Your MongoDB URI
db = client["fingerprint_ml"]
users = db["users"]
predictions = db["predictions"]


# ---------------- Load ML Models ----------------
gender_model = joblib.load("backend/models/gender_model.pkl")
scaler = joblib.load("backend/models/scaler.pkl")


TEMP_DIR = os.path.join(os.path.dirname(__file__), 'temp_uploads')
os.makedirs(TEMP_DIR, exist_ok=True)

# ---------------- Routes ----------------
@app.route("/")
def index():
    if "user" in session:
        return render_template("home.html", user=session["user"])
    return redirect("/login")

# ---------------- REGISTER ----------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username")
        email    = request.form.get("email")
        password = generate_password_hash(request.form.get("password"))

        if users.find_one({"email": email}):
            return render_template("register.html", error="User already exists")

        users.insert_one({
            "username": username,
            "email": email,
            "password": password
        })

        return render_template("register.html", success=True)

    return render_template("register.html")


# ---------------- LOGIN ----------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email    = request.form.get("email")
        password = request.form.get("password")

        user = users.find_one({"email": email})

        if user and check_password_hash(user["password"], password):
            session["user"] = user["username"]
            session["user_id"] = str(user["_id"])
            return redirect("/home")

        return render_template("login.html", error="Invalid email or password")

    return render_template("login.html")


# ---------------- HOME ----------------
@app.route("/home")
def home():
    if "user" not in session:
        return redirect("/login")

    return render_template("home.html", user=session["user"])


# ---------------- PREDICT ----------------
@app.route("/predict", methods=["GET", "POST"])
def predict():

    if "user" not in session:
        return redirect("/login")

    if request.method == "POST":

        file = request.files.get("fingerprint")

        if file:

            img_bytes = file.read()
            filename  = file.filename

            img = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(img, cv2.IMREAD_COLOR)

            processed = preprocess_image_from_array(img)

            # -------- Gender Prediction --------
            features = extract_glcm_features(processed)
            features_scaled = scaler.transform([features])

            gender_pred  = gender_model.predict(features_scaled)[0]
            gender_proba = gender_model.predict_proba(features_scaled)[0]

            gender = "Male" if gender_pred == 0 else "Female"
            confidence = round(max(gender_proba) * 100, 2)

            # -------- Age Prediction --------
            age_group = estimate_age_group(processed)

            # -------- Extract Hand/Finger --------
            hand = None
            finger = None

            if "__" in filename:
                parts = filename.split("__")[-1].split("_")

                if len(parts) >= 3:
                    hand   = parts[1].capitalize()
                    finger = parts[2].replace(".png","").replace(".jpg","").replace(".jpeg","").capitalize()

            # -------- GET USER ID SAFELY --------
            user = users.find_one({"username": session["user"]})

            # -------- SAVE TO MONGODB --------
            predictions.insert_one({

                "user": session["user"],
                "user_id": str(user["_id"]) if user else None,

                "timestamp": datetime.now(),

                "gender": gender,
                "age": age_group,

                "hand": hand if hand else "N/A",
                "finger": finger if finger else "N/A",

                "confidence": confidence,
                "filename": filename
            })

            # -------- TEMP IMAGE STORAGE --------
            temp_key = str(uuid.uuid4()) + ".png"

            with open(os.path.join(TEMP_DIR, temp_key), "wb") as f:
                f.write(img_bytes)

            session["last_result"] = {

                "gender": gender,
                "age": age_group,
                "hand": hand,
                "finger": finger,
                "confidence": confidence,
                "filename": filename,
                "temp_key": temp_key
            }

            session.modified = True

        return redirect(url_for("predict"))

    # -------- GET REQUEST --------
    last = session.get("last_result")

    image_b64 = None

    if last and last.get("temp_key"):

        temp_path = os.path.join(TEMP_DIR, last["temp_key"])

        if os.path.exists(temp_path):

            with open(temp_path, "rb") as f:
                image_b64 = base64.b64encode(f.read()).decode("utf-8")

            os.remove(temp_path)

    history = list(
        predictions.find({"user": session["user"]}).sort("timestamp", -1)
    )

    return render_template(

        "predict.html",

        user=session["user"],

        gender=last["gender"] if last else None,
        age=last["age"] if last else None,
        hand=last["hand"] if last else None,
        finger=last["finger"] if last else None,
        confidence=last["confidence"] if last else None,
        filename=last["filename"] if last else "",

        image_b64=image_b64,
        history=history
    )


# ---------------- REPORT ----------------
@app.route("/report")
def report():

    if "user" not in session:
        return redirect("/login")

    filename = request.args.get("filename", "")

    all_history = list(predictions.find({"user": session["user"]}))

    filtered = [p for p in all_history if p.get("filename") == filename]

    return render_template(

        "report.html",

        gender=request.args.get("gender"),
        age=request.args.get("age"),
        hand=request.args.get("hand"),
        finger=request.args.get("finger"),

        confidence=round(float(request.args.get("confidence", 0) or 0)),

        filename=filename,
        history=filtered,

        report_id=str(uuid.uuid4())[:8].upper(),
        timestamp=datetime.now().strftime("%B %d, %Y – %I:%M %p"),
        prediction_count=len(filtered)
    )


# ---------------- DASHBOARD ----------------
@app.route("/dashboard")
def dashboard():

    if "user" not in session:
        return redirect("/login")

    history = list(predictions.find({"user": session["user"]}))

    total = len(history)

    avg_conf = round(
        sum(p["confidence"] for p in history) / total, 1
    ) if total else 0

    last = history[-1] if history else None

    genders = [p["gender"] for p in history]

    top_gender = max(set(genders), key=genders.count) if genders else "N/A"

    male_count = genders.count("Male")
    female_count = genders.count("Female")

    high_conf = len([p for p in history if p["confidence"] >= 80])
    low_conf  = len([p for p in history if p["confidence"] < 60])

    return render_template(

        "user_dashboard.html",

        user=session["user"],
        history=list(reversed(history)),

        total=total,
        avg_conf=avg_conf,

        last=last,
        top_gender=top_gender,

        male_count=male_count,
        female_count=female_count,

        high_conf=high_conf,
        low_conf=low_conf
    )


# ---------------- CLEAR HISTORY ----------------
@app.route("/clear-history", methods=["POST"])
def clear_history():

    if "user" in session:
        predictions.delete_many({"user": session["user"]})

    return redirect("/predict")


# ---------------- LOGOUT ----------------
@app.route("/logout")
def logout():

    session.clear()

    return redirect("/login")


# ---------------- RUN APP ----------------
if __name__ == "__main__":
    app.run(debug=True, threaded=False)