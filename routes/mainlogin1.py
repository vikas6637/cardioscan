"""
Main application routes:
  GET  /           → dashboard (index.html)
  POST /predict    → ML prediction, saves to DB
  GET  /history    → JSON history (own records or all for doctor)
  POST /report     → PDF download
  DELETE /history/<id> → delete a record (own or doctor)
"""
import builtins, datetime, io
from flask import Blueprint, render_template, request, jsonify, send_file
from flask_login import login_required, current_user
from extensions import db
from modelssemifeatures1 import Prediction

main_bp = Blueprint('main', __name__)

DISEASE_THRESHOLD = 0.3


def _get_model():
    return builtins._cs_model, builtins._cs_lambdas


# ── Dashboard ──────────────────────────────────────────────────
@main_bp.route('/')
@login_required
def index():
    return render_template('index.html',
                           username=current_user.username,
                           role=current_user.role)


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

        # Save to database under the logged-in user
        pred = Prediction(
            user_id    = current_user.id,
            age        = int(data['age']),
            sex        = int(data['sex']),
            cp         = int(data['cp']),
            trestbps   = int(data['trestbps']),
            chol       = int(data['chol']),
            fbs        = int(data['fbs']),
            restecg    = int(data['restecg']),
            thalach    = int(data['thalach']),
            exang      = int(data['exang']),
            oldpeak    = float(data['oldpeak']),
            slope      = int(data['slope']),
            ca         = int(data['ca']),
            thal       = int(data['thal']),
            probability = prob_disease,
            has_disease = has_disease,
        )
        db.session.add(pred)
        db.session.commit()

        print(f"  [{current_user.username}] P(disease)={prob_disease:.4f} → {'RISK' if has_disease else 'NO RISK'}")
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
    """
    Doctor  → all predictions (all patients), newest first.
    Patient → only their own predictions.
    """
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


# ── Delete a prediction ────────────────────────────────────────
@main_bp.route('/history/<int:pred_id>', methods=['DELETE'])
@login_required
def delete_prediction(pred_id):
    pred = Prediction.query.get_or_404(pred_id)

    # Patients can only delete their own; doctors can delete any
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
        filename = f"CardioScan_{current_user.username}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        return send_file(pdf_buf, mimetype='application/pdf',
                         as_attachment=True, download_name=filename)

    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'error': str(e)}), 500