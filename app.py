"""
app.py  —  Dog Breed Classifier Flask App
Run: python app.py
Then open http://localhost:5000
"""

import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# ── Load model bundle ────────────────────────────────────────────────────────
with open('model.pkl', 'rb') as f:
    bundle = pickle.load(f)

model_group      = bundle['model_group']
model_breed      = bundle['model_breed']
le_group         = bundle['le_group']
le_breed         = bundle['le_breed']
ordinal_encoders = bundle['ordinal_encoders']
nominal_encoders = bundle['nominal_encoders']
feature_cols     = bundle['feature_cols']
ordinal_maps     = bundle['ordinal_maps']
nominal_cols     = bundle['nominal_cols']

# Clean ordered options for the form
FEATURE_OPTIONS = {
    'Size':                   ['Small', 'Medium', 'Large'],
    'Exercise':               ['Up to 30 minutes per day', 'Up to 1 hour per day', 'More than 2 hours per day'],
    'Coat length':            ['Short', 'Short & long', 'Medium', 'Medium & long', 'Long'],
    'Grooming':               ['Once a week', 'More than once a week', 'Every day'],
    'Lifespan':               ['Under 10 years', 'Over 10 years', 'Over 12 years'],
    'Sheds':                  ['No', 'Yes'],
    'Town or country':        ['Either', 'Country'],
    'Size of home':           ['Flat/ Apartment', 'Small house', 'Large house'],
    'Size of garden':         ['No garden', 'Small/ medium garden', 'Large garden'],
    'Vulnerable native breed':['No', 'Yes'],
}

GROUP_DESCRIPTIONS = {
    'Gundog':   'Bred to work alongside hunters — retrievers, spaniels, pointers. Usually gentle, trainable, and energetic.',
    'Hound':    'Hunting by scent or sight. Independent, fast, and often stubborn. Think Beagles, Greyhounds, Basset Hounds.',
    'Pastoral': 'Herding and guarding livestock. Intelligent, loyal, high-energy. Border Collies, German Shepherds, Corgis.',
    'Terrier':  'Originally bred to hunt vermin. Bold, feisty, and tenacious. Jack Russells, Westies, Airedales.',
    'Toy':      'Companion dogs bred for life in the home. Small, affectionate, often surprisingly bold. Chihuahuas, Pugs, Maltese.',
    'Utility':  'A catch-all group for breeds that don\'t fit elsewhere. Diverse in purpose. Dalmatians, Bulldogs, Poodles.',
    'Working':  'Guarding, pulling, rescuing. Powerful, loyal, intelligent. Rottweilers, Boxers, Great Danes.',
}


def encode_input(form_data):
    """Encode a dict of {feature: value} into a numpy array."""
    row = pd.DataFrame([form_data])
    encoded = row.copy()

    for col, enc in ordinal_encoders.items():
        encoded[col] = enc.transform(row[[col]]).astype(int)

    for col, enc in nominal_encoders.items():
        encoded[col] = enc.transform(row[col])

    return encoded[feature_cols].values


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html', feature_options=FEATURE_OPTIONS)


@app.route('/predict', methods=['POST'])
def predict():
    form_data = {col: request.form.get(col) for col in feature_cols}

    # Validate all fields present
    missing = [k for k, v in form_data.items() if not v]
    if missing:
        return jsonify({'error': f'Missing fields: {missing}'}), 400

    try:
        X = encode_input(form_data)
    except Exception as e:
        return jsonify({'error': f'Encoding error: {str(e)}'}), 400

    # Group prediction
    group_probs = model_group.predict_proba(X)[0]
    group_classes = le_group.classes_
    top_group_idx = int(np.argmax(group_probs))
    predicted_group = group_classes[top_group_idx]

    group_results = [
        {
            'name': cls,
            'probability': round(float(prob) * 100, 1),
            'description': GROUP_DESCRIPTIONS.get(cls, '')
        }
        for cls, prob in sorted(
            zip(group_classes, group_probs),
            key=lambda x: x[1], reverse=True
        )
    ]

    # Breed prediction
    breed_probs = model_breed.predict_proba(X)[0]
    breed_classes = le_breed.classes_
    top_breed_indices = np.argsort(breed_probs)[::-1][:5]

    breed_results = [
        {
            'name': breed_classes[i],
            'probability': round(float(breed_probs[i]) * 100, 1)
        }
        for i in top_breed_indices
    ]

    return jsonify({
        'predicted_group': predicted_group,
        'group_confidence': round(float(group_probs[top_group_idx]) * 100, 1),
        'group_description': GROUP_DESCRIPTIONS.get(predicted_group, ''),
        'group_results': group_results,
        'breed_results': breed_results,
    })


if __name__ == '__main__':
    app.run(debug=True, port=5000)
