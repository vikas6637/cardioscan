from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import pandas as pd
from scipy.stats import boxcox
import os

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(BASE_DIR, 'model', 'best_svm_model.pkl')
LAMBDA_PATH = os.path.join(BASE_DIR, 'model', 'boxcox_lambdas.pkl')

app = Flask(__name__, template_folder='templates')

with open(MODEL_PATH,  'rb') as f: model          = pickle.load(f)
with open(LAMBDA_PATH, 'rb') as f: boxcox_lambdas = pickle.load(f)

print("✓ Model loaded (Gradient Boosting, labels: 1=disease, 0=healthy)")
print(f"  Lambdas: { {k: round(v,4) for k,v in boxcox_lambdas.items()} }")

EXPECTED_COLUMNS = [
    'age', 'sex', 'trestbps', 'chol', 'fbs', 'thalach', 'exang',
    'oldpeak', 'slope', 'ca',
    'cp_1', 'cp_2', 'cp_3',
    'restecg_1', 'restecg_2',
    'thal_1', 'thal_2', 'thal_3'
]

# Threshold: flag as disease if probability >= 0.3
# Lower threshold = more sensitive (catches more true disease cases)
DISEASE_THRESHOLD = 0.3


def preprocess_input(input_data):
    df = pd.DataFrame([input_data])

    for col in ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']:
        df[col] = df[col].astype(float)
    for col in ['sex', 'fbs', 'exang', 'ca', 'slope']:
        df[col] = df[col].astype(int)
    for col in ['cp', 'restecg', 'thal']:
        df[col] = df[col].astype(int)

    # oldpeak offset — same as training
    df['oldpeak'] = df['oldpeak'] + 0.001

    # One-hot encode — must match training (drop_first=True)
    df = pd.get_dummies(df, columns=['cp', 'restecg', 'thal'], drop_first=True)

    # Box-Cox with saved lambdas
    for col, lmbda in boxcox_lambdas.items():
        if col in df.columns:
            val = float(df[col].values[0])
            if val <= 0:
                val = abs(val) + 0.001
            df[col] = float(boxcox(np.array([val]), lmbda=float(lmbda))[0])

    # Fill any missing one-hot columns with 0
    for col in EXPECTED_COLUMNS:
        if col not in df.columns:
            df[col] = 0

    return df[EXPECTED_COLUMNS]


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json

        required = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
                    'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
        for f in required:
            if f not in data:
                return jsonify({"error": f"Missing field: {f}"}), 400

        df           = preprocess_input(data)
        proba        = model.predict_proba(df)[0]
        prob_disease = float(proba[1])   # class 1 = disease
        has_disease  = prob_disease >= DISEASE_THRESHOLD

        print(f"  P(disease)={prob_disease:.4f}  →  {'RISK' if has_disease else 'NO RISK'}")

        return jsonify({
            "Disease":             has_disease,
            "probability_disease": prob_disease
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True)