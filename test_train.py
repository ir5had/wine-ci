import os

import joblib
from sklearn.datasets import load_wine
from train import train_model


def test_training_creates_model():
    accuracy = train_model()
    assert os.path.exists("model.joblib"), "model.joblib was not created!"
    assert accuracy >= 0.85, f"Accuracy too low: {accuracy}"


def test_model_prediction_output():
    model = joblib.load("model.joblib")
    wine = load_wine()
    sample = [wine.data[0]]  # One wine sample with 13 features

    prediction = model.predict(sample)
    assert len(prediction) == 1
    assert prediction[0] in [0, 1, 2], "Prediction is not a valid class!"
    