import numpy as np
import joblib
from flask import Flask, render_template, request
from tensorflow import keras

app = Flask(__name__)

# Load the trained ANN and the preprocessing objects saved by train_model.py
model = keras.models.load_model("model/ann_model.keras")
prep = joblib.load("model/preprocess.pkl")
scaler = prep["scaler"]

# (name, label, min, max, step, hint) - the order must match the training order
FIELDS = [
    ("Pregnancies", "Pregnancies", 0, 20, 1, "Number of times pregnant"),
    ("Glucose", "Glucose", 1, 300, 1, "Plasma glucose (mg/dL)"),
    ("BloodPressure", "Blood Pressure", 1, 200, 1, "Diastolic blood pressure (mm Hg)"),
    ("SkinThickness", "Skin Thickness", 1, 100, 1, "Triceps skin fold thickness (mm)"),
    ("Insulin", "Insulin", 1, 900, 1, "2-hour serum insulin (mu U/ml)"),
    ("BMI", "BMI", 1, 70, 0.1, "Body mass index (kg/m²)"),
    ("DiabetesPedigreeFunction", "Diabetes Pedigree Function", 0.01, 3, 0.001,
     "Family history score"),
    ("Age", "Age", 1, 120, 1, "Age in years"),
]


@app.route("/")
def home():
    return render_template("index.html", fields=FIELDS, values={}, error=None)


@app.route("/predict", methods=["POST"])
def predict():
    values = {f[0]: request.form.get(f[0], "").strip() for f in FIELDS}
    numbers = []

    # ---- Validation: empty, non-numeric and out-of-range inputs ----
    for name, label, lo, hi, step, hint in FIELDS:
        raw = values[name]
        if raw == "":
            return render_template("index.html", fields=FIELDS, values=values,
                                   error=f"'{label}' is empty. Please fill in all fields.")
        try:
            num = float(raw)
        except ValueError:
            return render_template("index.html", fields=FIELDS, values=values,
                                   error=f"'{label}' must be a number.")
        if not (lo <= num <= hi):
            return render_template("index.html", fields=FIELDS, values=values,
                                   error=f"'{label}' must be between {lo} and {hi}.")
        numbers.append(num)

    # ---- Preprocessing (same as training) + prediction ----
    x = np.array([numbers])                 # same feature order as training
    x_scaled = scaler.transform(x)          # same StandardScaler as training
    prob = float(model.predict(x_scaled, verbose=0)[0][0])
    label = 1 if prob >= 0.5 else 0

    result = {
        "label": label,
        "text": "Diabetic (positive)" if label == 1 else "Not diabetic (negative)",
        "prob_diabetes": round(prob * 100, 1),
        "prob_no_diabetes": round((1 - prob) * 100, 1),
    }
    return render_template("result.html", result=result, values=values, fields=FIELDS)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False)
