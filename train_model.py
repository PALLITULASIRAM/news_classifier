import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import nltk
import os

# Ensure NLTK stopwords are available
try:
    from nltk.corpus import stopwords
except:
    nltk.download('stopwords')
    from nltk.corpus import stopwords

# Load dataset
df = pd.read_csv('news_dataset.csv')
# Basic cleaning
df['text'] = df['text'].astype(str).str.lower()

# Use 'label' column as target
X = df['text']
y = df['label']

# Train / Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# TF-IDF vectorizer
vectorizer = TfidfVectorizer(stop_words=stopwords.words('english'), max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Model: Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# Evaluate
preds = model.predict(X_test_tfidf)
print('Accuracy:', accuracy_score(y_test, preds))
print('\nClassification Report:\n', classification_report(y_test, preds))
print('\nConfusion Matrix:\n', confusion_matrix(y_test, preds))

# Save model & vectorizer
os.makedirs('models', exist_ok=True)
with open(os.path.join('models', 'model.pkl'), 'wb') as f:
    pickle.dump(model, f)
with open(os.path.join('models', 'vectorizer.pkl'), 'wb') as f:
    pickle.dump(vectorizer, f)

print('\nSaved trained model to models/model.pkl and vectorizer to models/vectorizer.pkl')
