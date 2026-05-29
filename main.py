import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Load Dataset
data = pd.read_csv("songs.xlsx.csv")

print("Dataset Loaded Successfully")
print(data.head())

# Features and Labels
x = data['lyrics']
y = data['mood']

# Convert text into numbers
cv = TfidfVectorizer()
X = cv.fit_transform(x)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = MultinomialNB()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy :", accuracy_score(y_test, y_pred))

# User Input Prediction
song = input("Enter song lyrics: ")

song_data = cv.transform([song])

prediction = model.predict(song_data)

print("Predicted Mood :", prediction[0])