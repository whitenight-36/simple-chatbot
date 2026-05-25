import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
file_path = r"C:\Users\USER\Desktop\NLP\chatboat.csv"
df = pd.read_csv(file_path)

# Preprocessing function
def preprocess_text(text):  
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9 ]', '', text)
    return text

# Apply preprocessing
df['User Query'] = df['User Query'].apply(preprocess_text)

# Vectorization
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(df['User Query'])

# Function to get chatbot response
def get_response(user_input, threshold=0.2):
    user_input = preprocess_text(user_input)
    user_tfidf = vectorizer.transform([user_input])
    similarities = cosine_similarity(user_tfidf, tfidf_matrix)

    best_match_idx = np.argmax(similarities)
    best_score = similarities[0, best_match_idx]

    if best_score < threshold:
        return "I'm sorry, I didn't understand. Can you rephrase your question?"

    return df.iloc[best_match_idx]['Bot Response']

# Interactive chat loop
print("Medical Chatbot: Hi! Ask me a medical question. (type 'exit' to quit)")
while True:
    user_query = input("You: ")
    if user_query.lower() in ['exit', 'quit']:
        print("Medical Chatbot: Goodbye!")
        break
    response = get_response(user_query)
    print("Medical Chatbot:", response)