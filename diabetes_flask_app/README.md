---
title: Diabetes Prediction ANN
emoji: 🩺
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---

# Diabetes Prediction using an ANN (Flask Web App)

A Flask web application that predicts whether a patient has diabetes using an
Artificial Neural Network trained on the **Pima Indians Diabetes Dataset**
(768 records, 8 features, binary target `Outcome`).

- Dataset: https://github.com/Kabin24/Pima-Indians-Diabetes-Dataset
- Model: 8 inputs → Dense(16, ReLU) → Dense(8, ReLU) → Dense(1, sigmoid)
- Framework: TensorFlow/Keras + Flask

## Project structure

```
app.py               Flask application (routes, validation, prediction)
train_model.py       Trains the ANN and saves the model + scaler
templates/           HTML pages (index.html, result.html, base.html)
static/style.css     Styling
data/diabetes.csv    Dataset
model/               Saved model (ann_model.keras) and preprocess.pkl
requirements.txt     Python dependencies
Dockerfile           Deployment config (Hugging Face Docker Space)
```

## Run locally

```bash
pip install -r requirements.txt
python train_model.py      # creates model/ann_model.keras and model/preprocess.pkl
python app.py              # open http://localhost:7860
```

## How to use

1. Open the home page.
2. Enter the 8 medical values (all fields are required and range-checked).
3. Click **Predict** to see the predicted class and probabilities.

## How prediction works

The form values are validated, converted to a NumPy array in the training feature
order, scaled with the saved `StandardScaler`, and passed to the ANN. The sigmoid
output is the probability of diabetes (≥ 0.5 → diabetic).

## Deployment

Deployed as a Docker Space on Hugging Face (port 7860). The Docker image installs
the requirements, trains the model, and starts the app with Gunicorn.

*Educational project only – not a medical diagnosis tool.*
