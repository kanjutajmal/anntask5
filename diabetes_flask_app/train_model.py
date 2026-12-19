# Trains the ANN (same as Lab Task 4) and saves the model + preprocessing objects.
import numpy as np, pandas as pd, joblib, tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

df = pd.read_csv("data/diabetes.csv")
X = df[FEATURES].copy()
y = df["Outcome"]
X[ZERO_AS_MISSING] = X[ZERO_AS_MISSING].replace(0, np.nan)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

medians = X_train.median()                 # used to fill missing values
X_train = X_train.fillna(medians)
X_test = X_test.fillna(medians)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

tf.keras.utils.set_random_seed(42)
model = keras.Sequential([
    layers.Input(shape=(8,)),
    layers.Dense(16, activation="relu"),
    layers.Dense(8, activation="relu"),
    layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, validation_split=0.2, epochs=50, batch_size=32, verbose=2)

pred = (model.predict(X_test, verbose=0) > 0.5).astype(int).ravel()
print("Test accuracy:", round(accuracy_score(y_test, pred), 4))

model.save("model/ann_model.keras")
joblib.dump({"scaler": scaler, "medians": medians, "features": FEATURES},
            "model/preprocess.pkl")
print("Saved model/ann_model.keras and model/preprocess.pkl")
