# News Article Classification (Fake vs Real)

## Overview
This is a small, ready-to-run project to classify news articles as **Fake** or **Real** using TF-IDF + Logistic Regression.
It's set up to run in **VS Code** and includes a Streamlit UI (`app.py`) for quick testing.

## What's included
- `news_dataset.csv` : Small sample dataset (12 rows) for quick experimentation.
- `train_model.py` : Script to train the TF-IDF vectorizer and Logistic Regression model, and save them to `models/`.
- `app.py` : Streamlit app that loads the trained model and predicts input text.
- `requirements.txt` : Python packages required.
- `models/` : Directory where trained model and vectorizer will be saved (created after training).

## Quick Start (VS Code)
1. Open this folder in VS Code.
2. (Optional) create a virtual environment and activate it:
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # mac/linux
   .\.venv\\Scripts\\activate  # windows (PowerShell)
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Train the model (this will create `models/model.pkl` and `models/vectorizer.pkl`):
   ```bash
   python train_model.py
   ```
5. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
6. The app opens in your browser (usually at http://localhost:8501).

## Notes
- Replace `news_dataset.csv` with a larger Kaggle dataset for better performance.
- If NLTK stopwords are missing, `train_model.py` will attempt to download them automatically.
