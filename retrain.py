import warnings; warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import pickle, os
from scipy.stats import boxcox
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report

BASE    = os.path.dirname(os.path.abspath(__file__))
DATA    = os.path.join(BASE, 'dataset', 'heart.csv')
MODEL   = os.path.join(BASE, 'model', 'best_svm_model.pkl')
LAMBDAS = os.path.join(BASE, 'model', 'boxcox_lambdas.pkl')
os.makedirs(os.path.join(BASE, 'model'), exist_ok=True)

df = pd.read_csv(DATA)
print(f"Loaded {len(df)} rows.")

# CRITICAL: In this Cleveland dataset, original target=0 = DISEASE, target=1 = HEALTHY
# Flip so that 1=disease, 0=healthy (standard convention)
df['target'] = 1 - df['target']
print(f"Target after flip (1=disease, 0=healthy): {df['target'].value_counts().to_dict()}")
print(f"Verify — mean oldpeak: disease={df[df['target']==1]['oldpeak'].mean():.2f}, "
      f"healthy={df[df['target']==0]['oldpeak'].mean():.2f}  (disease should be higher)")

CONTINUOUS    = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
EXPECTED_COLS = [
    'age', 'sex', 'trestbps', 'chol', 'fbs', 'thalach', 'exang',
    'oldpeak', 'slope', 'ca',
    'cp_1', 'cp_2', 'cp_3',
    'restecg_1', 'restecg_2',
    'thal_1', 'thal_2', 'thal_3'
]

df_enc = pd.get_dummies(df, columns=['cp', 'restecg', 'thal'], drop_first=True)
for col in ['sex', 'fbs', 'exang', 'ca', 'slope', 'target']:
    df_enc[col] = df_enc[col].astype(int)
for col in CONTINUOUS:
    df_enc[col] = df_enc[col].astype(float)
for c in EXPECTED_COLS:
    if c not in df_enc.columns:
        df_enc[c] = 0

X = df_enc[EXPECTED_COLS]
y = df_enc['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train, X_test = X_train.copy(), X_test.copy()
X_train['oldpeak'] = X_train['oldpeak'] + 0.001
X_test['oldpeak']  = X_test['oldpeak']  + 0.001

lambdas = {}
for col in CONTINUOUS:
    if X_train[col].min() > 0:
        X_train[col], lmbda = boxcox(X_train[col])
        X_test[col]         = boxcox(X_test[col], lmbda=lmbda)
        lambdas[col]        = float(lmbda)

print(f"\nBox-Cox lambdas: { {k: round(v,4) for k,v in lambdas.items()} }")

print("\nTraining Gradient Boosting...")
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', GradientBoostingClassifier(random_state=42))
])
param_grid = {
    'clf__n_estimators':  [100, 200],
    'clf__learning_rate': [0.05, 0.1],
    'clf__max_depth':     [2, 3],
    'clf__subsample':     [0.8, 1.0],
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
gs = GridSearchCV(pipe, param_grid, scoring='recall', cv=cv, n_jobs=-1)
gs.fit(X_train, y_train)
best_model = gs.best_estimator_
print(f"Best params: {gs.best_params_}")

proba   = best_model.predict_proba(X_test)[:, 1]
pred_03 = (proba >= 0.3).astype(int)
print(f"\nTest set results (threshold=0.3):")
print(classification_report(y_test, pred_03, target_names=['No Disease', 'Disease']))
assert proba.std() > 0.05, "ERROR: model output not varying!"
print("✓ Sanity check passed")

with open(MODEL,   'wb') as f: pickle.dump(best_model, f)
with open(LAMBDAS, 'wb') as f: pickle.dump(lambdas, f)
print(f"\n✓ Model saved   → {MODEL}")
print(f"✓ Lambdas saved → {LAMBDAS}")

with open(MODEL,   'rb') as f: loaded         = pickle.load(f)
with open(LAMBDAS, 'rb') as f: loaded_lambdas = pickle.load(f)
v = loaded.predict_proba(X_test[:5])[:, 1]
print(f"\nVerify (5 sample probs, should vary): {np.round(v, 4)}")
print(f"Verify lambdas: { {k: round(v2,4) for k,v2 in loaded_lambdas.items()} }")
print("\n✅ Done! Restart Flask: ./venv/bin/python app.py")
