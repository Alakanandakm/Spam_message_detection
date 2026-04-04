# Spam Message Detection using LSTM with Flask Deployment

##  Overview

This project is an end-to-end AI solution for detecting spam messages using a Deep Learning model (LSTM). It includes data preprocessing, model training, evaluation, and deployment using a Flask API with a user-friendly web interface.

---

##  Problem Statement

Spam messages are a common issue in communication systems. This project aims to classify messages as **Spam** or **Not Spam** using machine learning techniques.

---

##  Model Used

* **LSTM (Long Short-Term Memory)**
* Suitable for sequential data like text
* Captures context and word dependencies

---

##  Dataset

* SMS Spam Collection Dataset
* Contains labeled messages:

  * `ham` → Not Spam
  * `spam` → Spam



##  Data Preprocessing

* Removed duplicate records
* Converted labels (ham → 0, spam → 1)
* Cleaned text (lowercase, removed symbols)
* Tokenized text using Keras Tokenizer
* Applied padding for uniform input length



##  Model Training

* Embedding layer for word representation
* LSTM layer for sequence learning
* Dropout to prevent overfitting
* Dense output layer with sigmoid activation




##  Deployment

* Built using **Flask**
* Web interface for user input
* API endpoint to return predictions



##  API Endpoint

### POST `/predict`

####  Input:


{
  "message": "Congratulations! You won a free prize"
}


####  Output:

json
{
  "prediction": 1,
  "label": "Spam"
}


## How to Run

### 1. Clone Repository

```bash
git clone <your-repo-link>
cd Spam_message_detection
```

### 2. Install Dependencies


pip install -r requirements.txt


### 3. Run Application


py -3.10 app.py

### 4. Open in Browser


http://127.0.0.1:5000/




##  Project Structure


Spam_message_detection/
│
├── spam.csv
|── lstm_model.h5
├── tokenizer.pkl
├── app.py
├── train.py
├── requirements.txt
├── README.md
└── templates/
    └── index.html


##  Model Explanation

###  Why LSTM?

LSTM is used because it can capture sequential patterns in text data and understand context between words, making it ideal for text classification tasks.



###  How Features Impact Prediction

Text messages are converted into sequences of numbers using tokenization. Words like “free”, “win”, and “offer” strongly influence spam prediction.



###  Improvements

* Use Bidirectional LSTM
* Use pre-trained embeddings (GloVe, Word2Vec)
* Try Transformer models like BERT
* Hyperparameter tuning



##  Future Enhancements

* Deploy on cloud (Render / Railway)
* Add real-time prediction UI
* Add confidence score



##  Author

Shivani K



##  Conclusion

This project demonstrates a complete AI pipeline from preprocessing to deployment using Deep Learning and Flask.
