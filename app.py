## Import Libraries
from flask import Flask, request, jsonify, render_template
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

## Initialize App
app = Flask(__name__)

## Load Model & Tokenizer
model = load_model("lstm_model.h5")

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

max_len = 100

## Home Page (UI)
@app.route('/')
def home():
    return render_template("index.html")

## Predict Route (from form)
@app.route('/predict', methods=['POST'])
def predict():
    text = request.form['message']

    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=max_len)

    pred = model.predict(padded)[0][0]
    result = "Spam" if pred > 0.5 else "Not Spam"

    return render_template("index.html", prediction=result)

## Run App
if __name__ == "__main__":
    app.run(debug=True)
