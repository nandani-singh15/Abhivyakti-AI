import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("Loading dataset...")
data = pd.read_csv("dataset.csv")

X = data.iloc[:, :-1].values
y = data.iloc[:, -1].astype(str).values

print(f"Total samples: {len(X)}")
print(f"Labels: {set(y)}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training model...")

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy: {accuracy*100:.2f}%")

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved as model.pkl")

# After training model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# NOW add confusion matrix here 👇
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

class_names = ['M', 'E', '0', '9', 'Y', '7', '8', 'S', 'B', 'P', 'G', 'W', 'FAMILY', 'Z', 'A', 'X', 'L', 'O', 'I', '5', 'C', '1', 'V', '6', 'LOVE', '4', 'T', 'N', '3', 'H', '2', 'U', 'D', 'R', 'MY', 'J', 'F', 'Q', 'K','A', 'B', 'C', 'Hello', 'Thanks', 'Yes', 'No']
class_names = sorted(list(set(y)))

cm = confusion_matrix(y_test, y_pred, normalize='true')

disp = ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=class_names)
plt.figure(figsize=(12, 12))
disp.plot(xticks_rotation=90, cmap='viridis')

plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.show()

from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))