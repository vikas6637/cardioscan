"""
Main application routes:
  GET  /                   → prediction form
  GET  /dashboard          → doctor dashboard
  GET  /dashboard/stats    → JSON dashboard stats
  GET  /simulator          → what-if simulator page
  POST /simulator/predict  → live prediction (no DB save)
  GET  /models             → model comparison page
  GET  /models/compare     → JSON model comparison stats
  GET  /models/importance  → JSON feature importance
  GET  /patient/<username> → doctor-only patient profile
  GET  /patient/<username>/data → JSON patient scan history
  POST /predict            → prediction + save to DB
  GET  /history            → JSON history
  DELETE /history/<id>     → delete prediction
  POST /report             → PDF download
"""
import builtins, datetime, io
from collections import defaultdict
from flask import (Blueprint, render_template, request,
                   jsonify, send_file, abort)
from flask_login import login_required, current_user
from extensions import db
from modelssemifeatures1 import Prediction, User

main_bp = Blueprint('main', __name__)
DISEASE_THRESHOLD = 0.3

def _get_model():
    return builtins._cs_model, builtins._cs_lambdas


# ═══════════════════════════════════════════════════════════════
#  HOME
# ═══════════════════════════════════════════════════════════════
@main_bp.route('/')
@login_required
def index():
    return render_template('index.html',
                           username=current_user.username,
                           role=current_user.role)


# ═══════════════════════════════════════════════════════════════
#  DOCTOR DASHBOARD
# ═══════════════════════════════════════════════════════════════
@main_bp.route('/dashboard')
@login_required
def dashboard():
    if not current_user.is_doctor:
        abort(403)
    return render_template('dashboard.html',
                           username=current_user.username,
                           role=current_user.role)


@main_bp.route('/dashboard/stats')
@login_required
def dashboard_stats():
    if not current_user.is_doctor:
        abort(403)

    all_preds = Prediction.query.order_by(Prediction.created_at.desc()).all()
    total_scans   = len(all_preds)
    at_risk_count = sum(1 for p in all_preds if p.has_disease)
    safe_count    = total_scans - at_risk_count
    total_patients = User.query.filter_by(role='patient').count()

    age_groups = ['18–30','31–40','41–50','51–60','61–70','71+']
    age_ranges = [(18,30),(31,40),(41,50),(51,60),(61,70),(71,120)]
    age_risk = [0]*6; age_total = [0]*6
    for p in all_preds:
        for i,(lo,hi) in enumerate(age_ranges):
            if lo <= p.age <= hi:
                age_total[i] += 1
                if p.has_disease: age_risk[i] += 1
                break

    today   = datetime.date.today()
    day_risk = defaultdict(int); day_safe = defaultdict(int)
    for p in all_preds:
        d = p.created_at.date()
        if (today - d).days <= 29:
            (day_risk if p.has_disease else day_safe)[d] += 1
    trend_days   = [(today - datetime.timedelta(days=i)) for i in range(29,-1,-1)]
    trend_labels = [d.strftime('%d %b') for d in trend_days]
    trend_risk   = [day_risk.get(d,0) for d in trend_days]
    trend_safe   = [day_safe.get(d,0) for d in trend_days]

    def avg(lst): return round(sum(lst)/len(lst),1) if lst else 0
    risk_preds = [p for p in all_preds if p.has_disease]
    safe_preds = [p for p in all_preds if not p.has_disease]
    feature_comparison = {
        'labels': ['Age','Max HR','Cholesterol','ST Depression','Resting BP'],
        'at_risk': [avg([p.age for p in risk_preds]),avg([p.thalach for p in risk_preds]),
                    avg([p.chol for p in risk_preds]),avg([p.oldpeak for p in risk_preds]),
                    avg([p.trestbps for p in risk_preds])],
        'safe':    [avg([p.age for p in safe_preds]),avg([p.thalach for p in safe_preds]),
                    avg([p.chol for p in safe_preds]),avg([p.oldpeak for p in safe_preds]),
                    avg([p.trestbps for p in safe_preds])],
    }

    recent = [{'id':p.id,'patient':p.user.username,'age':p.age,'sex':'M' if p.sex==1 else 'F',
               'probability':round(p.probability*100,1),'has_disease':p.has_disease,
               'created_at':p.created_at.strftime('%d %b %Y, %I:%M %p')} for p in all_preds[:10]]

    patient_map = defaultdict(lambda:{'scans':0,'at_risk':0,'username':''})
    for p in all_preds:
        pm = patient_map[p.user_id]; pm['username']=p.user.username
        pm['scans'] += 1
        if p.has_disease: pm['at_risk'] += 1
    patients_list = sorted(
        [dict(v) for v in patient_map.values()],
        key=lambda x: x['scans'], reverse=True
    )

    return jsonify({
        'summary': {'total_patients':total_patients,'total_scans':total_scans,
                    'at_risk':at_risk_count,'safe':safe_count,
                    'risk_pct':round(at_risk_count/total_scans*100,1) if total_scans else 0},
        'age_groups': {'labels':age_groups,'total':age_total,'risk':age_risk},
        'trend': {'labels':trend_labels,'risk':trend_risk,'safe':trend_safe},
        'feature_comparison': feature_comparison,
        'recent': recent, 'patients': patients_list,
    })


# ═══════════════════════════════════════════════════════════════
#  WHAT-IF SIMULATOR
# ═══════════════════════════════════════════════════════════════
@main_bp.route('/simulator')
@login_required
def simulator():
    return render_template('simulator.html',
                           username=current_user.username,
                           role=current_user.role)


@main_bp.route('/simulator/predict', methods=['POST'])
@login_required
def simulator_predict():
    """Live prediction — does NOT save to database."""
    try:
        from app import preprocess_input
        model, lambdas = _get_model()
        data = request.json
        required = ['age','sex','cp','trestbps','chol','fbs',
                    'restecg','thalach','exang','oldpeak','slope','ca','thal']
        for f in required:
            if f not in data:
                return jsonify({'error': f'Missing field: {f}'}), 400
        df           = preprocess_input(data, lambdas)
        prob_disease = float(model.predict_proba(df)[0][1])
        return jsonify({
            'probability': prob_disease,
            'has_disease': prob_disease >= DISEASE_THRESHOLD,
        })
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'error': str(e)}), 500


# ═══════════════════════════════════════════════════════════════
#  MODEL COMPARISON + FEATURE IMPORTANCE
# ═══════════════════════════════════════════════════════════════
@main_bp.route('/models')
@login_required
def models_page():
    if not current_user.is_doctor:
        abort(403)
    return render_template('models.html',
                           username=current_user.username,
                           role=current_user.role)


@main_bp.route('/models/compare')
@login_required
def models_compare():
    """Train GB, RF, SVM on the dataset and return comparison metrics."""
    if not current_user.is_doctor:
        abort(403)

    # Use cached result if available
    if hasattr(builtins, '_cs_model_comparison'):
        return jsonify(builtins._cs_model_comparison)

    try:
        import os, pandas as pd, numpy as np
        from scipy.stats import boxcox
        from sklearn.model_selection import StratifiedKFold, cross_validate
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
        from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
        from sklearn.svm import SVC
        from sklearn.metrics import make_scorer, accuracy_score, recall_score, precision_score, f1_score

        DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'dataset', 'heart.csv')
        EXPECTED_COLUMNS = ['age','sex','trestbps','chol','fbs','thalach','exang',
                            'oldpeak','slope','ca','cp_1','cp_2','cp_3',
                            'restecg_1','restecg_2','thal_1','thal_2','thal_3']

        df = pd.read_csv(DATA_PATH)
        df['target'] = 1 - df['target']
        CONTINUOUS = ['age','trestbps','chol','thalach','oldpeak']
        df_enc = pd.get_dummies(df, columns=['cp','restecg','thal'], drop_first=True)
        for col in ['sex','fbs','exang','ca','slope','target']:
            df_enc[col] = df_enc[col].astype(int)
        for col in CONTINUOUS:
            df_enc[col] = df_enc[col].astype(float)
        for c in EXPECTED_COLUMNS:
            if c not in df_enc.columns: df_enc[c] = 0

        df_enc['oldpeak'] = df_enc['oldpeak'] + 0.001
        _, lambdas = _get_model()
        for col, lmbda in lambdas.items():
            if col in df_enc.columns:
                vals = df_enc[col].values.astype(float)
                if vals.min() <= 0:
                    vals = vals - vals.min() + 0.001
                df_enc[col] = boxcox(vals, lmbda=float(lmbda))

        X = df_enc[EXPECTED_COLUMNS].values
        y = df_enc['target'].values

        classifiers = {
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42),
            'Random Forest':     RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1),
            'SVM':               SVC(kernel='rbf', C=1.0, random_state=42),
        }

        scorers = {
            'accuracy':  make_scorer(accuracy_score),
            'recall':    make_scorer(recall_score, zero_division=0),
            'precision': make_scorer(precision_score, zero_division=0),
            'f1':        make_scorer(f1_score, zero_division=0),
        }

        cv       = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scaler   = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        results = {}
        for name, clf in classifiers.items():
            scores = cross_validate(clf, X_scaled, y, cv=cv, scoring=scorers)
            results[name] = {
                'accuracy':  round(scores['test_accuracy'].mean() * 100, 1),
                'recall':    round(scores['test_recall'].mean() * 100, 1),
                'precision': round(scores['test_precision'].mean() * 100, 1),
                'f1':        round(scores['test_f1'].mean() * 100, 1),
                'accuracy_std':  round(scores['test_accuracy'].std() * 100, 2),
                'recall_std':    round(scores['test_recall'].std() * 100, 2),
            }

        builtins._cs_model_comparison = results
        return jsonify(results)

    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@main_bp.route('/models/importance')
@login_required
def feature_importance():
    if not current_user.is_doctor:
        abort(403)

    model, _ = _get_model()
    # Safely extract classifier from pipeline or use directly
    if hasattr(model, 'named_steps'):
        clf = model.named_steps.get('clf', None)
        if clf is None:
            # try last step
            clf = list(model.named_steps.values())[-1]
    else:
        clf = model
    if not hasattr(clf, 'feature_importances_'):
        return jsonify({'error': 'Model does not support feature_importances_'}), 500

    importances = clf.feature_importances_

    FEATURE_NAMES = {
        'age':'Age', 'sex':'Sex', 'trestbps':'Resting BP', 'chol':'Cholesterol',
        'fbs':'Fasting Sugar', 'thalach':'Max Heart Rate', 'exang':'Exercise Angina',
        'oldpeak':'ST Depression', 'slope':'ST Slope', 'ca':'Major Vessels',
        'cp_1':'Chest Pain (Atypical)', 'cp_2':'Chest Pain (Non-anginal)',
        'cp_3':'Chest Pain (Asymptom.)', 'restecg_1':'ECG (ST-T Abnorm.)',
        'restecg_2':'ECG (LV Hypertrophy)', 'thal_1':'Thal (Fixed)',
        'thal_2':'Thal (Reversible)', 'thal_3':'Thal (Not Described)',
    }
    EXPECTED_COLUMNS = ['age','sex','trestbps','chol','fbs','thalach','exang',
                        'oldpeak','slope','ca','cp_1','cp_2','cp_3',
                        'restecg_1','restecg_2','thal_1','thal_2','thal_3']

    pairs = sorted(
        [(FEATURE_NAMES.get(col, col), float(imp))
         for col, imp in zip(EXPECTED_COLUMNS, importances)],
        key=lambda x: x[1], reverse=True
    )
    return jsonify({
        'features':     [p[0] for p in pairs],
        'importances':  [round(p[1]*100, 2) for p in pairs],
    })


# ═══════════════════════════════════════════════════════════════
#  PATIENT PROFILE  (doctor only)
# ═══════════════════════════════════════════════════════════════
@main_bp.route('/patient/<username>')
@login_required
def patient_profile(username):
    if not current_user.is_doctor:
        abort(403)
    patient = User.query.filter_by(username=username, role='patient').first_or_404()
    return render_template('patient_profile.html',
                           username=current_user.username,
                           role=current_user.role,
                           patient=patient)


@main_bp.route('/patient/<username>/data')
@login_required
def patient_data(username):
    if not current_user.is_doctor:
        abort(403)
    patient = User.query.filter_by(username=username, role='patient').first_or_404()
    preds   = (Prediction.query
               .filter_by(user_id=patient.id)
               .order_by(Prediction.created_at.asc())
               .all())

    scans = [p.to_dict() for p in preds]

    # Summary stats
    total     = len(preds)
    at_risk   = sum(1 for p in preds if p.has_disease)
    avg_prob  = round(sum(p.probability for p in preds)/total*100, 1) if total else 0
    latest    = preds[-1].to_dict() if preds else None

    # Trend over time
    trend = [{'date': p.created_at.strftime('%d %b'), 'prob': round(p.probability*100,1),
               'has_disease': p.has_disease} for p in preds]

    return jsonify({
        'summary': {'total':total,'at_risk':at_risk,'safe':total-at_risk,'avg_prob':avg_prob},
        'scans':   scans,
        'trend':   trend,
        'latest':  latest,
    })


# ═══════════════════════════════════════════════════════════════
#  PREDICT (saves to DB)
# ═══════════════════════════════════════════════════════════════
@main_bp.route('/predict', methods=['POST'])
@login_required
def predict():
    try:
        from app import preprocess_input
        model, lambdas = _get_model()
        data = request.json
        required = ['age','sex','cp','trestbps','chol','fbs',
                    'restecg','thalach','exang','oldpeak','slope','ca','thal']
        for f in required:
            if f not in data:
                return jsonify({'error': f'Missing field: {f}'}), 400
        df           = preprocess_input(data, lambdas)
        prob_disease = float(model.predict_proba(df)[0][1])
        has_disease  = prob_disease >= DISEASE_THRESHOLD
        pred = Prediction(
            user_id=current_user.id,
            age=int(data['age']), sex=int(data['sex']), cp=int(data['cp']),
            trestbps=int(data['trestbps']), chol=int(data['chol']), fbs=int(data['fbs']),
            restecg=int(data['restecg']), thalach=int(data['thalach']), exang=int(data['exang']),
            oldpeak=float(data['oldpeak']), slope=int(data['slope']),
            ca=int(data['ca']), thal=int(data['thal']),
            probability=prob_disease, has_disease=has_disease,
        )
        db.session.add(pred); db.session.commit()
        return jsonify({'Disease':has_disease,'probability_disease':prob_disease,'prediction_id':pred.id})
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'error': str(e)}), 500


# ═══════════════════════════════════════════════════════════════
#  HISTORY
# ═══════════════════════════════════════════════════════════════
@main_bp.route('/history')
@login_required
def history():
    if current_user.is_doctor:
        records = Prediction.query.order_by(Prediction.created_at.desc()).limit(200).all()
    else:
        records = (Prediction.query.filter_by(user_id=current_user.id)
                   .order_by(Prediction.created_at.desc()).limit(100).all())
    return jsonify([r.to_dict() for r in records])


@main_bp.route('/history/<int:pred_id>', methods=['DELETE'])
@login_required
def delete_prediction(pred_id):
    pred = Prediction.query.get_or_404(pred_id)
    if not current_user.is_doctor and pred.user_id != current_user.id:
        return jsonify({'error':'Forbidden'}), 403
    db.session.delete(pred); db.session.commit()
    return jsonify({'deleted': pred_id})


# ═══════════════════════════════════════════════════════════════
#  PDF REPORT
# ═══════════════════════════════════════════════════════════════
@main_bp.route('/report', methods=['POST'])
@login_required
def report():
    try:
        from app import preprocess_input, generate_pdf_report
        model, lambdas = _get_model()
        data = request.json
        required = ['age','sex','cp','trestbps','chol','fbs',
                    'restecg','thalach','exang','oldpeak','slope','ca','thal']
        for f in required:
            if f not in data:
                return jsonify({'error': f'Missing field: {f}'}), 400
        df           = preprocess_input(data, lambdas)
        prob_disease = float(model.predict_proba(df)[0][1])
        has_disease  = prob_disease >= DISEASE_THRESHOLD
        pdf_buf  = generate_pdf_report(data, prob_disease, has_disease,
                                       patient_name=current_user.username)
        filename = (f"CardioScan_{current_user.username}_"
                    f"{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf")
        return send_file(pdf_buf, mimetype='application/pdf',
                         as_attachment=True, download_name=filename)
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'error': str(e)}), 500