import os
import pickle
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# Base directory of the project
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset path
dataset_path = os.path.join(
    BASE_DIR,
    "dataset",
    "disease_dataset.csv"
)

# Load dataset
df = pd.read_csv(dataset_path)

X = df.drop("disease", axis=1)
y = df["disease"]

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X, y_encoded)

# Save files inside model folder
model_path = os.path.join(
    BASE_DIR,
    "model",
    "disease_model.pkl"
)

encoder_path = os.path.join(
    BASE_DIR,
    "model",
    "symptom_encoder.pkl"
)

with open(model_path, "wb") as f:
    pickle.dump(model, f)

with open(encoder_path, "wb") as f:
    pickle.dump(encoder, f)

print("Model trained successfully!")
print("Model saved at:", model_path)