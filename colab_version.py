# Book Review Sentiment Analyzer - Google Colab Version
# Copy paste this code in Google Colab and run

# Step 1: Install libraries
!pip install pandas scikit-learn streamlit joblib

# Step 2: Create dataset
import pandas as pd
data = {
    'review': [
        'The book was amazing and thrilling',
        'I loved every chapter of this book',
        'What a waste of time truly terrible',
        'The story was boring and slow',
        'Best book I have ever read in my life',
        'The characters were weak and plot was bad',
        'Absolutely fantastic writing style',
        'I hated the ending it was pathetic',
        'Great book highly recommended',
        'Do not buy this book it is garbage',
        'The plot twist was mind blowing',
        'Too long and very repetitive',
        'A masterpiece of literature',
        'I fell asleep reading this',
        'Can\'t wait for the sequel',
        'The author has no talent'
    ],
    'sentiment': [
        'positive', 'positive', 'negative', 'negative',
        'positive', 'negative', 'positive', 'negative',
        'positive', 'negative', 'positive', 'negative',
        'positive', 'negative', 'positive', 'negative'
    ]
}
df = pd.DataFrame(data)

# Step 3: Train model
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['review'])
y = df['sentiment']

model = LogisticRegression()
model.fit(X, y)

print("Model trained successfully! 🎉")

# Step 4: Test function
def predict_sentiment(review):
    vec_input = vectorizer.transform([review])
    prediction = model.predict(vec_input)[0]
    return "POSITIVE 😊" if prediction == 'positive' else "NEGATIVE 😡"

# Step 5: Test karo
test_reviews = [
    "This book is amazing",
    "Worst book ever",
    "Great storyline and characters"
]

for review in test_reviews:
    result = predict_sentiment(review)
    print(f"Review: '{review}' -> {result}")

# Step 6: Interactive testing
print("\n" + "="*50)
print("Ab aap khud test kar sakte hain:")
print("predict_sentiment('your review here')")