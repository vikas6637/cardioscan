"""
Main application routes:
  GET  /              → prediction form (index.html)
  GET  /dashboard     → doctor-only dashboard
  GET  /dashboard/stats → JSON stats for dashboard charts
  POST /predict       → ML prediction, saves to DB
  GET  /history       → JSON history (own or all for doctor)
  POST /report        → PDF download
  DELETE /history/<id>→ delete a record
"""
import builtins, datetime, io
from collections import defaultdict
from flask import Blueprint, render_template, request, jsonify, send_file, abort
from flask_login import login_required, current_user
from extensions import db
from modelssemifeatures1 import Prediction, User

main_bp = Blueprint('main', __name__)

DISEASE_THRESHOLD = 0.3


def _get_model():
    return builtins._cs_model, builtins._cs_lambdas


# ── Home ───────────────────────────────────────────────────────
@main_bp.route('/')
@login_required
def index():
    return render_template('index.html',
                           username=current_user.username,
                           role=current_user.role)


# ── Doctor Dashboard ───────────────────────────────────────────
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
    """Returns all stats the dashboard needs as one JSON payload."""
    if not current_user.is_doctor:
        abort(403)

    all_preds = Prediction.query.order_by(Prediction.created_at.desc()).all()
    total_scans    = len(all_preds)
    at_risk_count  = sum(1 for p in all_preds if p.has_disease)
    safe_count     = total_scans - at_risk_count
    total_patients = User.query.filter_by(role='patient').count()

    # ── Age group breakdown ──────────────────────────────────
    age_groups = ['18–30', '31–40', '41–50', '51–60', '61–70', '71+']
    age_ranges = [(18,30),(31,40),(41,50),(51,60),(61,70),(71,120)]
    age_risk   = [0]*6
    age_total  = [0]*6
    for p in all_preds:
        for i,(lo,hi) in enumerate(age_ranges):
            if lo <= p.age <= hi:
                age_total[i] += 1
                if p.has_disease:
                    age_risk[i] += 1
                break

    # ── Risk trend — daily counts last 30 days ───────────────
    today    = datetime.date.today()
    day_risk = defaultdict(int)
    day_safe = defaultdict(int)
    for p in all_preds:
        d = p.created_at.date()
        if (today - d).days <= 29:
            if p.has_disease:
                day_risk[d] += 1
            else:
                day_safe[d] += 1
    trend_days   = [(today - datetime.timedelta(days=i)) for i in range(29,-1,-1)]
    trend_labels = [d.strftime('%d %b') for d in trend_days]
    trend_risk   = [day_risk.get(d, 0) for d in trend_days]
    trend_safe   = [day_safe.get(d, 0) for d in trend_days]

    # ── Feature averages: at-risk vs safe ────────────────────
    def avg(lst):
        return round(sum(lst)/len(lst), 1) if lst else 0

    risk_preds = [p for p in all_preds if p.has_disease]
    safe_preds = [p for p in all_preds if not p.has_disease]
    feature_comparison = {
        'labels': ['Age', 'Max HR', 'Cholesterol', 'ST Depression', 'Resting BP'],
        'at_risk': [
            avg([p.age      for p in risk_preds]),
            avg([p.thalach  for p in risk_preds]),
            avg([p.chol     for p in risk_preds]),
            avg([p.oldpeak  for p in risk_preds]),
            avg([p.trestbps for p in risk_preds]),
        ],
        'safe': [
            avg([p.age      for p in safe_preds]),
            avg([p.thalach  for p in safe_preds]),
            avg([p.chol     for p in safe_preds]),
            avg([p.oldpeak  for p in safe_preds]),
            avg([p.trestbps for p in safe_preds]),
        ],
    }

    # ── Recent 10 predictions ─────────────────────────────────
    recent = []
    for p in all_preds[:10]:
        recent.append({
            'id':          p.id,
            'patient':     p.user.username,
            'age':         p.age,
            'sex':         'M' if p.sex == 1 else 'F',
            'probability': round(p.probability * 100, 1),
            'has_disease': p.has_disease,
            'created_at':  p.created_at.strftime('%d %b %Y, %I:%M %p'),
        })

    # ── Per-patient summary ───────────────────────────────────
    patient_map = defaultdict(lambda: {'scans': 0, 'at_risk': 0, 'username': ''})
    for p in all_preds:
        pm = patient_map[p.user_id]
        pm['username'] = p.user.username
        pm['scans']   += 1
        if p.has_disease:
            pm['at_risk'] += 1
    patients_list = sorted(patient_map.values(), key=lambda x: x['scans'], reverse=True)

    return jsonify({
        'summary': {
            'total_patients': total_patients,
            'total_scans':    total_scans,
            'at_risk':        at_risk_count,
            'safe':           safe_count,
            'risk_pct':       round(at_risk_count / total_scans * 100, 1) if total_scans else 0,
        },
        'age_groups':          {'labels': age_groups, 'total': age_total, 'risk': age_risk},
        'trend':               {'labels': trend_labels, 'risk': trend_risk, 'safe': trend_safe},
        'feature_comparison':  feature_comparison,
        'recent':              recent,
        'patients':            patients_list,
    })


# ── Predict ────────────────────────────────────────────────────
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
        proba        = model.predict_proba(df)[0]
        prob_disease = float(proba[1])
        has_disease  = prob_disease >= DISEASE_THRESHOLD

        pred = Prediction(
            user_id     = current_user.id,
            age         = int(data['age']),
            sex         = int(data['sex']),
            cp          = int(data['cp']),
            trestbps    = int(data['trestbps']),
            chol        = int(data['chol']),
            fbs         = int(data['fbs']),
            restecg     = int(data['restecg']),
            thalach     = int(data['thalach']),
            exang       = int(data['exang']),
            oldpeak     = float(data['oldpeak']),
            slope       = int(data['slope']),
            ca          = int(data['ca']),
            thal        = int(data['thal']),
            probability = prob_disease,
            has_disease = has_disease,
        )
        db.session.add(pred)
        db.session.commit()

        print(f"  [{current_user.username}] P={prob_disease:.4f} → {'RISK' if has_disease else 'OK'}")
        return jsonify({
            'Disease':             has_disease,
            'probability_disease': prob_disease,
            'prediction_id':       pred.id,
        })

    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'error': str(e)}), 500


# ── History ────────────────────────────────────────────────────
@main_bp.route('/history')
@login_required
def history():
    if current_user.is_doctor:
        records = (Prediction.query
                   .order_by(Prediction.created_at.desc())
                   .limit(200).all())
    else:
        records = (Prediction.query
                   .filter_by(user_id=current_user.id)
                   .order_by(Prediction.created_at.desc())
                   .limit(100).all())
    return jsonify([r.to_dict() for r in records])


# ── Delete ─────────────────────────────────────────────────────
@main_bp.route('/history/<int:pred_id>', methods=['DELETE'])
@login_required
def delete_prediction(pred_id):
    pred = Prediction.query.get_or_404(pred_id)
    if not current_user.is_doctor and pred.user_id != current_user.id:
        return jsonify({'error': 'Forbidden'}), 403
    db.session.delete(pred)
    db.session.commit()
    return jsonify({'deleted': pred_id})


# ── PDF Report ─────────────────────────────────────────────────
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
        proba        = model.predict_proba(df)[0]
        prob_disease = float(proba[1])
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