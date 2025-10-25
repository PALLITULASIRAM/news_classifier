import streamlit as st
import pickle
import os

st.set_page_config(page_title='Fake News Detector', page_icon='📰')

st.title('📰 Fake News Detector')
st.write('Enter a news article (or paste text) and click **Check News** to predict whether it is Real or Fake.')

if not os.path.exists('models/model.pkl') or not os.path.exists('models/vectorizer.pkl'):
    st.warning('Model files not found. Please run `python train_model.py` first to train and save the model.')
else:
    with open('models/vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    with open('models/model.pkl', 'rb') as f:
        model = pickle.load(f)

    text = st.text_area('News text', height=200)
    if st.button('Check News'):
        if not text.strip():
            st.warning('Please enter some text to analyze.')
        else:
            vec = vectorizer.transform([text])
            pred = model.predict(vec)[0]
            proba = None
            try:
                proba = model.predict_proba(vec)[0].max()
            except:
                proba = None

            if str(pred).lower() == 'fake':
                st.error(f'🚨 Predicted: FAKE (confidence: {proba:.2f})' if proba else '🚨 Predicted: FAKE')
            else:
                st.success(f'✅ Predicted: REAL (confidence: {proba:.2f})' if proba else '✅ Predicted: REAL')

    st.info('Tip: Use the sample data in news_dataset.csv to train the model quickly. After training, run this app.')
