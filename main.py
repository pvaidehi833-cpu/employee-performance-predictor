import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# -----------------------------
# STEP 1: CREATE EMPLOYEE DATA
# -----------------------------
np.random.seed(42)

n = 200

data = pd.DataFrame({
    "experience": np.random.randint(1, 10, n),
    "salary": np.random.randint(20000, 100000, n),
    "training_hours": np.random.randint(10, 100, n),
    "projects": np.random.randint(1, 10, n)
})

# Create performance label (High, Medium, Low)
conditions = [
    (data["experience"] > 6) & (data["training_hours"] > 60),
    (data["experience"] > 3)
]

choices = ["High", "Medium"]
data["performance"] = np.select(conditions, choices, default="Low")

# -----------------------------
# STEP 2: PREPROCESSING
# -----------------------------
X = data[["experience", "salary", "training_hours", "projects"]]
y = data["performance"]

# Convert labels to numbers
y = y.map({"Low": 0, "Medium": 1, "High": 2})

# -----------------------------
# STEP 3: TRAIN MODEL
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# -----------------------------
# STEP 4: PREDICTION
# -----------------------------
y_pred = model.predict(X_test)

print("\n📊 Model Accuracy:", accuracy_score(y_test, y_pred))

print("\n📊 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# -----------------------------
# STEP 5: SAMPLE PREDICTION
# -----------------------------
sample = [[5, 50000, 70, 6]]
pred = model.predict(sample)

labels = {0: "Low", 1: "Medium", 2: "High"}
print("\n👨‍💼 Sample Employee Prediction:", labels[pred[0]])

# -----------------------------
# STEP 6: GRAPH
# -----------------------------
plt.scatter(data["experience"], data["salary"], c=data["performance"].map({"Low":0,"Medium":1,"High":2}))
plt.xlabel("Experience")
plt.ylabel("Salary")
plt.title("Employee Performance Visualization")
plt.show()