import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import pickle

# ====================== ডেটাসেট লোড ======================
df = pd.read_csv('data/resume_data.csv')

print("Original Columns:")
print(df.columns.tolist())

# ====================== Resume Text তৈরি করা ======================
def create_resume_text(row):
    text = ""
    if pd.notna(row.get('career_objective')):
        text += str(row['career_objective']) + " "
    if pd.notna(row.get('skills')):
        text += str(row['skills']) + " "
    if pd.notna(row.get('positions')):
        text += str(row['positions']) + " "
    if pd.notna(row.get('responsibilities')):
        text += str(row['responsibilities']) + " "
    if pd.notna(row.get('major_field_of_studies')):
        text += str(row['major_field_of_studies']) + " "
    
    return text.strip()

df['resume_text'] = df.apply(create_resume_text, axis=1)

# ====================== Label তৈরি করা (matched_score থেকে) ======================
df['label'] = df['matched_score'].apply(lambda x: 1 if float(x) > 0.6 else 0)

print("\nLabel Distribution:")
print(df['label'].value_counts())

# ====================== টেক্সট ক্লিনিং ======================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    stop_words = set(stopwords.words('english'))
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

df['cleaned'] = df['resume_text'].apply(clean_text)

# ====================== মডেল ট্রেনিং ======================
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['cleaned'])
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=300)
model.fit(X_train, y_train)

# ====================== সেভ করা ======================
pickle.dump(model, open('models/lr_model.pkl', 'wb'))
pickle.dump(vectorizer, open('models/vectorizer.pkl', 'wb'))

print("\n✅ Model Trained and Saved Successfully!")
print(f"Training Accuracy: {model.score(X_train, y_train):.2f}")