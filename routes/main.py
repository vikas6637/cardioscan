"""
Routes — CardioScan
  GET  /                        home (prediction form)
  GET  /dashboard               doctor dashboard
  GET  /dashboard/stats         JSON stats
  GET  /simulator               what-if simulator
  POST /simulator/predict       live predict (no save)
  GET  /models                  model comparison page
  GET  /models/compare          JSON CV results
  GET  /models/importance       JSON feature importances
  GET  /patient/<u>             doctor: patient profile
  GET  /patient/<u>/data        JSON patient scans
  POST /predict                 predict + save
  GET  /history                 JSON history
  DELETE /history/<id>          delete record
  POST /report                  PDF download
  GET  /report/ecg/<id>         ECG-style printable report page
  GET  /explain/<id>            JSON plain-English explanation
  GET  /appointments            patient: my appointments page
  POST /appointments/request    patient: request appointment
  GET  /appointments/manage     doctor: manage all appointments
  POST /appointments/<id>/action doctor: approve / reject
  GET  /export/excel            doctor: download all data as .xlsx
"""
import builtins, datetime, io
from collections import defaultdict
from flask import (Blueprint, render_template, request,
                   jsonify, send_file, abort, redirect, url_for, flash)
from flask_login import login_required, current_user
from extensions import db
from models import Prediction, User, Appointment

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
#  DASHBOARD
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

    age_groups = ['18-30','31-40','41-50','51-60','61-70','71+']
    age_ranges = [(18,30),(31,40),(41,50),(51,60),(61,70),(71,120)]
    age_risk = [0]*6; age_total = [0]*6
    for p in all_preds:
        for i,(lo,hi) in enumerate(age_ranges):
            if lo <= p.age <= hi:
                age_total[i] += 1
                if p.has_disease: age_risk[i] += 1
                break

    today    = datetime.date.today()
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
    patients_list = sorted([dict(v) for v in patient_map.values()],
                           key=lambda x:x['scans'], reverse=True)

    # Pending appointments count for badge
    pending_count = Appointment.query.filter_by(status='pending').count()

    return jsonify({
        'summary': {'total_patients':total_patients,'total_scans':total_scans,
                    'at_risk':at_risk_count,'safe':safe_count,
                    'risk_pct':round(at_risk_count/total_scans*100,1) if total_scans else 0},
        'age_groups': {'labels':age_groups,'total':age_total,'risk':age_risk},
        'trend': {'labels':trend_labels,'risk':trend_risk,'safe':trend_safe},
        'feature_comparison': feature_comparison,
        'recent': recent, 'patients': patients_list,
        'pending_appointments': pending_count,
    })


# ═══════════════════════════════════════════════════════════════
#  SIMULATOR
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
        return jsonify({'probability': prob_disease,
                        'has_disease': prob_disease >= DISEASE_THRESHOLD})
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
    if not current_user.is_doctor:
        abort(403)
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
        CONTINUOUS = ['age','trestbps','chol','thalach','oldpeak']

        df = pd.read_csv(DATA_PATH)
        df['target'] = 1 - df['target']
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
                'accuracy':      round(scores['test_accuracy'].mean()*100, 1),
                'recall':        round(scores['test_recall'].mean()*100, 1),
                'precision':     round(scores['test_precision'].mean()*100, 1),
                'f1':            round(scores['test_f1'].mean()*100, 1),
                'accuracy_std':  round(scores['test_accuracy'].std()*100, 2),
                'recall_std':    round(scores['test_recall'].std()*100, 2),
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
    if hasattr(model, 'named_steps'):
        clf = model.named_steps.get('clf', None) or list(model.named_steps.values())[-1]
    else:
        clf = model
    if not hasattr(clf, 'feature_importances_'):
        return jsonify({'error': 'Model does not support feature_importances_'}), 500

    EXPECTED_COLUMNS = ['age','sex','trestbps','chol','fbs','thalach','exang',
                        'oldpeak','slope','ca','cp_1','cp_2','cp_3',
                        'restecg_1','restecg_2','thal_1','thal_2','thal_3']
    FEATURE_NAMES = {
        'age':'Age','sex':'Sex','trestbps':'Resting BP','chol':'Cholesterol',
        'fbs':'Fasting Sugar','thalach':'Max Heart Rate','exang':'Exercise Angina',
        'oldpeak':'ST Depression','slope':'ST Slope','ca':'Major Vessels',
        'cp_1':'Chest Pain (Atypical)','cp_2':'Chest Pain (Non-anginal)',
        'cp_3':'Chest Pain (Asymptom.)','restecg_1':'ECG (ST-T Abnorm.)',
        'restecg_2':'ECG (LV Hypertrophy)','thal_1':'Thal (Fixed)',
        'thal_2':'Thal (Reversible)','thal_3':'Thal (Not Described)',
    }
    pairs = sorted(
        [(FEATURE_NAMES.get(c,c), float(i))
         for c,i in zip(EXPECTED_COLUMNS, clf.feature_importances_)],
        key=lambda x: x[1], reverse=True
    )
    return jsonify({'features':[p[0] for p in pairs],
                    'importances':[round(p[1]*100,2) for p in pairs]})


# ═══════════════════════════════════════════════════════════════
#  PATIENT PROFILE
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
    preds   = (Prediction.query.filter_by(user_id=patient.id)
               .order_by(Prediction.created_at.asc()).all())
    total    = len(preds)
    at_risk  = sum(1 for p in preds if p.has_disease)
    avg_prob = round(sum(p.probability for p in preds)/total*100,1) if total else 0
    trend    = [{'date':p.created_at.strftime('%d %b'),
                 'prob':round(p.probability*100,1),
                 'has_disease':p.has_disease} for p in preds]
    return jsonify({
        'summary': {'total':total,'at_risk':at_risk,'safe':total-at_risk,'avg_prob':avg_prob},
        'scans':   [p.to_dict() for p in preds],
        'trend':   trend,
        'latest':  preds[-1].to_dict() if preds else None,
    })


# ═══════════════════════════════════════════════════════════════
#  RISK SCORE EXPLANATION
# ═══════════════════════════════════════════════════════════════
@main_bp.route('/explain/<int:pred_id>')
@login_required
def explain(pred_id):
    pred = Prediction.query.get_or_404(pred_id)
    # Patients can only explain their own; doctors can explain any
    if not current_user.is_doctor and pred.user_id != current_user.id:
        abort(403)

    pct = round(pred.probability * 100, 1)
    factors = []

    # Each factor: check against clinical thresholds, generate sentence
    if pred.thalach < 120:
        factors.append({'icon':'❤️','level':'high','text':
            f'Max heart rate of {pred.thalach} bpm is significantly low. '
            f'A reduced peak heart rate often indicates impaired cardiac function.'})
    elif pred.thalach < 150:
        factors.append({'icon':'❤️','level':'moderate','text':
            f'Max heart rate of {pred.thalach} bpm is below the ideal range (>150 bpm), '
            f'which can be a mild cardiac indicator.'})

    if pred.oldpeak >= 2.0:
        factors.append({'icon':'📉','level':'high','text':
            f'ST depression of {pred.oldpeak} is elevated (≥2.0). '
            f'This suggests significant exercise-induced ischaemia.'})
    elif pred.oldpeak >= 1.0:
        factors.append({'icon':'📉','level':'moderate','text':
            f'ST depression of {pred.oldpeak} is moderately elevated (1.0–2.0), '
            f'indicating possible myocardial stress under exercise.'})

    if pred.chol >= 240:
        factors.append({'icon':'🩸','level':'high','text':
            f'Cholesterol of {pred.chol} mg/dl is high (≥240). '
            f'Elevated cholesterol significantly increases atherosclerosis risk.'})
    elif pred.chol >= 200:
        factors.append({'icon':'🩸','level':'moderate','text':
            f'Cholesterol of {pred.chol} mg/dl is borderline high (200–240), '
            f'warranting dietary attention.'})

    if pred.trestbps >= 140:
        factors.append({'icon':'💢','level':'high','text':
            f'Resting blood pressure of {pred.trestbps} mmHg indicates hypertension (≥140), '
            f'a major independent risk factor for heart disease.'})
    elif pred.trestbps >= 130:
        factors.append({'icon':'💢','level':'moderate','text':
            f'Resting BP of {pred.trestbps} mmHg is elevated (130–140), '
            f'classified as Stage 1 hypertension.'})

    if pred.ca >= 2:
        factors.append({'icon':'🔬','level':'high','text':
            f'{pred.ca} major vessels coloured by fluoroscopy — '
            f'multiple blocked vessels strongly correlate with coronary artery disease.'})
    elif pred.ca == 1:
        factors.append({'icon':'🔬','level':'moderate','text':
            f'1 major vessel coloured by fluoroscopy — '
            f'single-vessel disease present, warrants monitoring.'})

    if pred.exang == 1:
        factors.append({'icon':'🏃','level':'high','text':
            'Exercise-induced angina is present — chest pain triggered by exertion '
            'is a strong indicator of reduced coronary blood flow.'})

    cp_map = {0:'typical angina',1:'atypical angina',2:'non-anginal pain',3:'asymptomatic'}
    if pred.cp == 0:
        factors.append({'icon':'🫀','level':'high','text':
            f'Chest pain type is typical angina — the classic presentation most '
            f'strongly associated with obstructive coronary disease.'})
    elif pred.cp in [1,2]:
        factors.append({'icon':'🫀','level':'moderate','text':
            f'Chest pain type is {cp_map[pred.cp]}, which has moderate association '
            f'with cardiac causes.'})

    if pred.age >= 60:
        factors.append({'icon':'📅','level':'moderate','text':
            f'Age of {pred.age} years — cardiovascular risk increases substantially after 60.'})

    if pred.sex == 1 and pred.age >= 45:
        factors.append({'icon':'👤','level':'moderate','text':
            f'Male patients aged 45+ have a statistically higher baseline risk '
            f'of coronary heart disease.'})

    # If nothing flagged, everything looks fine
    if not factors:
        factors.append({'icon':'✅','level':'low','text':
            'All clinical parameters are within normal ranges. '
            'The model did not identify strong individual risk indicators.'})

    summary = (
        f'This patient has a {pct}% predicted probability of heart disease. '
        + ('The following factors are driving the elevated risk:' if pred.has_disease
           else 'Most parameters are within healthy ranges.')
    )

    return jsonify({'summary': summary, 'factors': factors, 'probability': pct,
                    'has_disease': pred.has_disease})


# ═══════════════════════════════════════════════════════════════
#  ECG-STYLE PRINTABLE REPORT
# ═══════════════════════════════════════════════════════════════
@main_bp.route('/report/ecg/<int:pred_id>')
@login_required
def ecg_report(pred_id):
    pred = Prediction.query.get_or_404(pred_id)
    if not current_user.is_doctor and pred.user_id != current_user.id:
        abort(403)
    return render_template('ecg_report.html',
                           pred=pred,
                           username=current_user.username,
                           role=current_user.role)


# ═══════════════════════════════════════════════════════════════
#  APPOINTMENTS
# ═══════════════════════════════════════════════════════════════
@main_bp.route('/appointments')
@login_required
def appointments():
    if current_user.is_doctor:
        return redirect(url_for('main.appointments_manage'))
    appts = (Appointment.query
             .filter_by(patient_id=current_user.id)
             .order_by(Appointment.requested_at.desc()).all())
    doctors = User.query.filter_by(role='doctor').all()
    return render_template('appointments.html',
                           username=current_user.username,
                           role=current_user.role,
                           appointments=appts,
                           doctors=doctors)


@main_bp.route('/appointments/request', methods=['POST'])
@login_required
def appointment_request():
    if current_user.is_doctor:
        abort(403)
    doctor_id    = request.form.get('doctor_id', type=int)
    preferred_dt = request.form.get('preferred_dt', '').strip()
    reason       = request.form.get('reason', '').strip()[:300]
    if not doctor_id or not preferred_dt:
        flash('Please fill in all required fields.', 'error')
        return redirect(url_for('main.appointments'))
    doctor = User.query.filter_by(id=doctor_id, role='doctor').first_or_404()
    appt = Appointment(patient_id=current_user.id, doctor_id=doctor.id,
                       preferred_dt=preferred_dt, reason=reason)
    db.session.add(appt); db.session.commit()
    flash('Appointment request sent successfully!', 'success')
    return redirect(url_for('main.appointments'))


@main_bp.route('/appointments/manage')
@login_required
def appointments_manage():
    if not current_user.is_doctor:
        abort(403)
    appts = (Appointment.query
             .filter_by(doctor_id=current_user.id)
             .order_by(Appointment.requested_at.desc()).all())
    return render_template('appointments_manage.html',
                           username=current_user.username,
                           role=current_user.role,
                           appointments=appts)


@main_bp.route('/appointments/<int:appt_id>/action', methods=['POST'])
@login_required
def appointment_action(appt_id):
    if not current_user.is_doctor:
        abort(403)
    appt = Appointment.query.get_or_404(appt_id)
    if appt.doctor_id != current_user.id:
        abort(403)
    action      = request.form.get('action')   # 'approve' | 'reject'
    doctor_note = request.form.get('doctor_note','').strip()[:300]
    if action == 'approve':
        appt.status = 'approved'
        flash(f'Appointment with {appt.patient.username} approved.', 'success')
    elif action == 'reject':
        appt.status = 'rejected'
        flash(f'Appointment with {appt.patient.username} rejected.', 'error')
    appt.doctor_note = doctor_note
    appt.updated_at  = datetime.datetime.utcnow()
    db.session.commit()
    return redirect(url_for('main.appointments_manage'))


# ═══════════════════════════════════════════════════════════════
#  EXPORT TO EXCEL
# ═══════════════════════════════════════════════════════════════
@main_bp.route('/export/excel')
@login_required
def export_excel():
    if not current_user.is_doctor:
        abort(403)
    try:
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        from openpyxl.utils import get_column_letter

        wb = openpyxl.Workbook()

        # ── Sheet 1: All Predictions ──────────────────────────
        ws1 = wb.active
        ws1.title = 'All Predictions'

        HDR_FILL   = PatternFill('solid', fgColor='0E1419')
        HDR_FONT   = Font(bold=True, color='E8EDF2', size=10)
        RISK_FILL  = PatternFill('solid', fgColor='FFF0F3')
        SAFE_FILL  = PatternFill('solid', fgColor='F0FDF8')
        ALT_FILL   = PatternFill('solid', fgColor='F8FAFC')
        THIN       = Side(style='thin', color='DEE2E6')
        BORDER     = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

        headers = ['#','Patient','Date','Age','Sex','Chest Pain','Resting BP','Cholesterol',
                   'Fasting Sugar','ECG','Max HR','Exercise Angina','ST Depression',
                   'ST Slope','Major Vessels','Thalassemia','Result','Risk %']
        for col, h in enumerate(headers, 1):
            cell = ws1.cell(row=1, column=col, value=h)
            cell.font   = HDR_FONT
            cell.fill   = HDR_FILL
            cell.alignment = Alignment(horizontal='center', vertical='center')
            cell.border = BORDER

        CP_MAP    = {0:'Typical Angina',1:'Atypical Angina',2:'Non-anginal',3:'Asymptomatic'}
        ECG_MAP   = {0:'Normal',1:'ST-T Abnorm.',2:'LV Hypertrophy'}
        SLOPE_MAP = {0:'Upsloping',1:'Flat',2:'Downsloping'}
        THAL_MAP  = {0:'Normal',1:'Fixed Defect',2:'Reversible',3:'Not Described'}

        all_preds = Prediction.query.order_by(Prediction.created_at.desc()).all()
        for i, p in enumerate(all_preds, 1):
            row = i + 1
            fill = RISK_FILL if p.has_disease else (ALT_FILL if i % 2 == 0 else PatternFill())
            values = [
                i, p.user.username,
                p.created_at.strftime('%d %b %Y %H:%M'),
                p.age, 'Male' if p.sex==1 else 'Female',
                CP_MAP.get(p.cp,p.cp), p.trestbps, p.chol,
                'Yes' if p.fbs==1 else 'No',
                ECG_MAP.get(p.restecg,p.restecg), p.thalach,
                'Yes' if p.exang==1 else 'No', p.oldpeak,
                SLOPE_MAP.get(p.slope,p.slope), p.ca,
                THAL_MAP.get(p.thal,p.thal),
                'AT RISK' if p.has_disease else 'LOW RISK',
                round(p.probability*100, 1),
            ]
            for col, val in enumerate(values, 1):
                cell = ws1.cell(row=row, column=col, value=val)
                cell.border = BORDER
                cell.alignment = Alignment(horizontal='center')
                if p.has_disease:
                    cell.fill = RISK_FILL
                elif i % 2 == 0:
                    cell.fill = ALT_FILL
            # Colour result cell
            result_cell = ws1.cell(row=row, column=17)
            if p.has_disease:
                result_cell.font = Font(bold=True, color='E84560')
            else:
                result_cell.font = Font(bold=True, color='2DCC8F')

        # Auto-width
        col_widths = [4,14,18,6,8,16,11,12,13,14,8,17,13,11,14,16,10,8]
        for i, w in enumerate(col_widths, 1):
            ws1.column_dimensions[get_column_letter(i)].width = w
        ws1.row_dimensions[1].height = 22
        ws1.freeze_panes = 'A2'

        # ── Sheet 2: Patient Summary ──────────────────────────
        ws2 = wb.create_sheet('Patient Summary')
        s2_headers = ['Patient','Total Scans','At Risk','Low Risk','Risk Rate %','Avg Probability %']
        for col, h in enumerate(s2_headers, 1):
            cell = ws2.cell(row=1, column=col, value=h)
            cell.font = HDR_FONT; cell.fill = HDR_FILL
            cell.alignment = Alignment(horizontal='center'); cell.border = BORDER

        patient_map = defaultdict(lambda:{'username':'','scans':0,'at_risk':0,'probs':[]})
        for p in all_preds:
            pm = patient_map[p.user_id]
            pm['username'] = p.user.username
            pm['scans']   += 1
            pm['probs'].append(p.probability)
            if p.has_disease: pm['at_risk'] += 1

        for i, pm in enumerate(sorted(patient_map.values(), key=lambda x:x['scans'], reverse=True), 1):
            safe     = pm['scans'] - pm['at_risk']
            risk_pct = round(pm['at_risk']/pm['scans']*100,1) if pm['scans'] else 0
            avg_prob = round(sum(pm['probs'])/len(pm['probs'])*100,1) if pm['probs'] else 0
            row_fill = ALT_FILL if i % 2 == 0 else PatternFill()
            for col, val in enumerate([pm['username'],pm['scans'],pm['at_risk'],safe,risk_pct,avg_prob], 1):
                cell = ws2.cell(row=i+1, column=col, value=val)
                cell.border = BORDER; cell.alignment = Alignment(horizontal='center')
                if row_fill: cell.fill = row_fill

        for col, w in enumerate([16,12,10,10,12,16], 1):
            ws2.column_dimensions[get_column_letter(col)].width = w
        ws2.freeze_panes = 'A2'

        # ── Sheet 3: Appointments ─────────────────────────────
        ws3 = wb.create_sheet('Appointments')
        a3_headers = ['#','Patient','Doctor','Preferred Date/Time','Reason','Status','Doctor Note','Requested At']
        for col, h in enumerate(a3_headers, 1):
            cell = ws3.cell(row=1, column=col, value=h)
            cell.font = HDR_FONT; cell.fill = HDR_FILL
            cell.alignment = Alignment(horizontal='center'); cell.border = BORDER

        all_appts = Appointment.query.order_by(Appointment.requested_at.desc()).all()
        STATUS_COLORS = {'approved':'E8F5E9','rejected':'FFEBEE','pending':'FFF8E1'}
        for i, a in enumerate(all_appts, 1):
            sc = STATUS_COLORS.get(a.status,'FFFFFF')
            sf = PatternFill('solid', fgColor=sc)
            for col, val in enumerate([i, a.patient.username, a.doctor.username,
                                        a.preferred_dt, a.reason, a.status.upper(),
                                        a.doctor_note,
                                        a.requested_at.strftime('%d %b %Y %H:%M')], 1):
                cell = ws3.cell(row=i+1, column=col, value=val)
                cell.border = BORDER; cell.fill = sf
                cell.alignment = Alignment(horizontal='center', wrap_text=True)

        for col, w in enumerate([4,14,14,22,28,12,28,18], 1):
            ws3.column_dimensions[get_column_letter(col)].width = w
        ws3.freeze_panes = 'A2'

        buf = io.BytesIO()
        wb.save(buf); buf.seek(0)
        filename = f"CardioScan_Export_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        return send_file(buf,
                         mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                         as_attachment=True, download_name=filename)

    except ImportError:
        return jsonify({'error': 'openpyxl not installed. Run: pip install openpyxl'}), 500
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'error': str(e)}), 500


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
        return jsonify({'Disease':has_disease,'probability_disease':prob_disease,
                        'prediction_id':pred.id})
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