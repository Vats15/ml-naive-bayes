import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score)

# Load dataset
df = pd.read_csv("spam.csv",encoding="latin-1")

df = df.iloc[:, :2]

df.columns = ["label", "message"]
print(df.head())
print(df["label"].value_counts())

# Convert labels
df["label"] = df["label"].map({"ham": 0,"spam": 1})

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(df["message"],df["label"],test_size=0.2,random_state=42,stratify=df["label"])
# TF-IDF
vectorizer = TfidfVectorizer(stop_words="english")
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)
# Naive Bayes
model = MultinomialNB()
model.fit(X_train_tfidf,y_train)
y_pred = model.predict(X_test_tfidf)

# Metrics
print("Naive Bayes Results")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))