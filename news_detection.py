import pandas as pd
import re
import string

# Load datasets
fake_df = pd.read_csv("Fake.csv")
true_df = pd.read_csv("True.csv")

# Add labels
fake_df["label"] = 0
true_df["label"] = 1

# Merge datasets
df = pd.concat([fake_df, true_df])

# Shuffle dataset
df = df.sample(frac=1)

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

# Clean text column
df["text"] = df["text"].apply(clean_text)

# Show dataset info
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

# Input and output
df.loc[:, "content"] = df["title"] + " " + df["text"]

X = df["content"]
y = df["label"]

# Convert text into numerical vectors
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_df=0.75,
    min_df=2,
    ngram_range=(1,2)
)

X = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, classification_report

# Train model
model = PassiveAggressiveClassifier(max_iter=1000)

model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(accuracy)

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Detailed report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Manual prediction function
def predict_news(news):

    cleaned_news = clean_text(news)

    vectorized_news = vectorizer.transform([cleaned_news])

    prediction = model.predict(vectorized_news)

    if prediction[0] == 0:
        return "Fake News"
    else:
        return "Real News"
    

def clean_text(text):
    text = text.lower()
    text = text.strip()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

# Test prediction
sample_news = input("\nEnter News Text: ")

result = predict_news(sample_news)

print("\nPrediction:", result)
import pickle

# Save model
with open("fake_news_model.pkl", "wb") as file:
    pickle.dump(model, file)

# Save vectorizer
with open("vectorizer.pkl", "wb") as file:
    pickle.dump(vectorizer, file)

print("Model Saved Successfully")