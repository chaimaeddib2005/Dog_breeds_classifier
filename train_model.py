"""
train_model.py
Run this once to train and save the model: python train_model.py
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.ensemble import RandomForestClassifier

# ── Load & reshape ──────────────────────────────────────────────────────────
df_raw = pd.read_csv('Dog_Breeds.csv', encoding='utf-8-sig')

df = df_raw.pivot_table(
    index=['title', 'category'],
    columns='details_type',
    values='details',
    aggfunc='first'
).reset_index()
df.columns.name = None

FEATURE_COLS = [
    'Size', 'Exercise', 'Coat length', 'Grooming', 'Lifespan',
    'Sheds', 'Town or country', 'Size of home', 'Size of garden',
    'Vulnerable native breed'
]

ORDINAL_MAPS = {
    'Size': ['Small', 'Medium', 'Large'],
    'Exercise': ['Up to 30 minutes per day', 'Up to 1 hour per day', 'More than 2 hours per day'],
    'Coat length': ['Short', 'Short & long', 'Medium', 'Medium & long', 'Long'],
    'Grooming': ['Once a week', 'More than once a week', 'Every day'],
    'Lifespan': ['Under 10 years', 'Over 10 years', 'Over 12 years'],
    'Size of home': ['Flat/ Apartment', 'Small house', 'Large house'],
    'Size of garden': ['No garden', 'Small/ medium garden', 'Large garden'],
}

NOMINAL_COLS = ['Sheds', 'Town or country', 'Vulnerable native breed']

# ── Encode features ─────────────────────────────────────────────────────────
X_raw = df[FEATURE_COLS].copy()
X_encoded = X_raw.copy()

ordinal_encoders = {}
for col, order in ORDINAL_MAPS.items():
    enc = OrdinalEncoder(categories=[order])
    X_encoded[col] = enc.fit_transform(X_raw[[col]]).astype(int)
    ordinal_encoders[col] = enc

nominal_encoders = {}
for col in NOMINAL_COLS:
    le = LabelEncoder()
    X_encoded[col] = le.fit_transform(X_raw[col])
    nominal_encoders[col] = le

# ── Encode targets ──────────────────────────────────────────────────────────
le_group = LabelEncoder()
y_group = le_group.fit_transform(df['category'])

le_breed = LabelEncoder()
y_breed = le_breed.fit_transform(df['title'])

# ── Train models ─────────────────────────────────────────────────────────────
print("Training breed group classifier...")
model_group = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
model_group.fit(X_encoded.values, y_group)
print(f"  Done. Classes: {list(le_group.classes_)}")

print("Training exact breed classifier...")
model_breed = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
model_breed.fit(X_encoded.values, y_breed)
print(f"  Done. {len(le_breed.classes_)} breeds")

# ── Save everything ──────────────────────────────────────────────────────────
bundle = {
    'model_group': model_group,
    'model_breed': model_breed,
    'le_group': le_group,
    'le_breed': le_breed,
    'ordinal_encoders': ordinal_encoders,
    'nominal_encoders': nominal_encoders,
    'feature_cols': FEATURE_COLS,
    'ordinal_maps': ORDINAL_MAPS,
    'nominal_cols': NOMINAL_COLS,
    # Store all unique values for each feature (for the form dropdowns)
    'feature_options': {col: list(df[col].unique()) for col in FEATURE_COLS},
}

with open('model.pkl', 'wb') as f:
    pickle.dump(bundle, f)

print("\nSaved model.pkl")
print("Run 'python app.py' to start the Flask server.")
