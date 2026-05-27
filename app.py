from flask import Flask, request, jsonify
import pickle
import re
import string

app = Flask(__name__)

# Load model
model = pickle.load(open("fake_news_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Clean text
def clean_text(text):
    text = text.lower()
    text = text.strip()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

# Home route
@app.route("/")
def home():
    return "Fake News Detection API Running"

# Prediction route
@app.route("/predict", methods=["POST"])
def predict():

    data = request.json["news"]

    cleaned = clean_text(data)

    vectorized = vectorizer.transform([cleaned])

    prediction = model.predict(vectorized)

    result = "Fake News" if prediction[0] == 0 else "Real News"

    return jsonify({
        "prediction": result
    })

if __name__ == "__main__":
    app.run(debug=True)