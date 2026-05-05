import streamlit as st
import PyPDF2
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
from nltk.corpus import stopwords
import re

# Load model (প্রথমবার ট্রেন করে সেভ করতে হবে)
@st.cache_resource
def load_model():
    with open('models/lr_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('models/vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

model, vectorizer = load_model()

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    stop_words = set(stopwords.words('english'))
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

st.title("🎯 Resume Screening System")
st.write("Upload a resume and check if it's suitable for the job")

uploaded_file = st.file_uploader("Upload Resume (PDF)", type="pdf")

if uploaded_file:
    # Extract text
    pdf_reader = PyPDF2.PdfReader(uploaded_file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()
    
    cleaned_text = preprocess_text(text)
    
    # Predict
    vector = vectorizer.transform([cleaned_text])
    prediction = model.predict(vector)[0]
    probability = model.predict_proba(vector)[0].max()
    
    if prediction == 1:
        st.success(f"✅ **Suitable** (Confidence: {probability:.2%})")
    else:
        st.error(f"❌ **Not Suitable** (Confidence: {probability:.2%})")
    
    st.text_area("Extracted Text", text[:1000] + "...", height=300)
    