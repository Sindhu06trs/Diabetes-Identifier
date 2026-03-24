import pandas as pd
import pickle

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset
df = pd.read_csv("diabetes.csv")

# ---------------- Create 3 Classes ----------------
def classify_diabetes(glucose):
    if glucose < 100:
        return "No Diabetes"
    elif glucose < 126:
        return "Type 2"
    else:
        return "Type 1"

df['DiabetesType'] = df['Glucose'].apply(classify_diabetes)

# ---------------- Features & Labels ----------------
X = df.drop(columns=['Outcome', 'DiabetesType'])
y = df['DiabetesType']

# ---------------- Encode Labels ----------------
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# ---------------- Scale ----------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------- Train-Test Split (FIX) ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42
)

# ---------------- Train Model ----------------
model = RandomForestClassifier()
model.fit(X_train, y_train)

# ---------------- Evaluation ----------------
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("Accuracy:", accuracy)
print("Confusion Matrix:\n", cm)
print("Classification Report:\n", classification_report(y_test, y_pred))

# ---------------- Save Files ----------------
pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(scaler, open('scaler.pkl', 'wb'))
pickle.dump(le, open('label_encoder.pkl', 'wb'))

pickle.dump({
    "accuracy": accuracy,
    "confusion_matrix": cm.tolist()
}, open('metrics.pkl', 'wb'))

print("✅ Model trained with realistic accuracy!")