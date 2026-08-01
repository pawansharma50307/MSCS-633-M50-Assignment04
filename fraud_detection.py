# Fraud Detection using AutoEncoder (PyOD)

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_auc_score

from pyod.models.auto_encoder import AutoEncoder

import matplotlib.pyplot as plt

# Load Dataset
df = pd.read_csv("creditcard.csv")

print("Dataset Shape:")
print(df.shape)

print("\nFirst Five Records")
print(df.head())

# Prepare Features
X = df.drop("Class", axis=1)
y = df["Class"]

# Standardize data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Build AutoEncoder Model
model = AutoEncoder(
    hidden_neuron_list=[64, 32, 32, 64],
    contamination=0.0017,
    preprocessing=False,
    device='cpu'
)

# Train model
model.fit(X_train)

# Predictions
prediction = model.predict(X_test)

# Evaluation
print("\nClassification Report")
print(classification_report(y_test, prediction))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, prediction))

auc = roc_auc_score(y_test, prediction)

print("\nROC-AUC Score:", auc)

# Plot Reconstruction Error
scores = model.decision_function(X_test)

plt.figure(figsize=(10,5))
plt.hist(scores, bins=50)
plt.title("Distribution of Reconstruction Errors")
plt.xlabel("Reconstruction Error")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig("output.png")

print("\nExperiment completed successfully.")