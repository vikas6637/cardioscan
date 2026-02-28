import os, sys, warnings, pickle, argparse, io, datetime
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy.stats import boxcox
from flask import Flask, request, jsonify, render_template, send_file

# ── Paths ──────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.join(BASE_DIR, 'dataset', 'heart.csv')
MODEL_PATH  = os.path.join(BASE_DIR, 'model',   'best_svm_model.pkl')
LAMBDA_PATH = os.path.join(BASE_DIR, 'model',   'boxcox_lambdas.pkl')

EXPECTED_COLUMNS = [
    'age', 'sex', 'trestbps', 'chol', 'fbs', 'thalach', 'exang',
    'oldpeak', 'slope', 'ca',
    'cp_1', 'cp_2', 'cp_3',
    'restecg_1', 'restecg_2',
    'thal_1', 'thal_2', 'thal_3'
]

DISEASE_THRESHOLD = 0.3


# ══════════════════════════════════════════════════════════════
#  TRAINING
# ══════════════════════════════════════════════════════════════

def train_and_save():
    from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import classification_report

    print("\n" + "="*55)
    print("  TRAINING MODEL FROM SCRATCH")
    print("="*55)

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    print(f"  Loaded {len(df)} rows.")

    # CRITICAL: flip labels (original: 0=disease, 1=healthy → 1=disease, 0=healthy)
    df['target'] = 1 - df['target']

    op_d = df[df['target']==1]['oldpeak'].mean()
    op_h = df[df['target']==0]['oldpeak'].mean()
    assert op_d > op_h, "Label flip sanity check failed"
    print(f"  Label check ✓  oldpeak: disease={op_d:.2f}, healthy={op_h:.2f}")

    CONTINUOUS = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    df_enc = pd.get_dummies(df, columns=['cp', 'restecg', 'thal'], drop_first=True)
    for col in ['sex', 'fbs', 'exang', 'ca', 'slope', 'target']:
        df_enc[col] = df_enc[col].astype(int)
    for col in CONTINUOUS:
        df_enc[col] = df_enc[col].astype(float)
    for c in EXPECTED_COLUMNS:
        if c not in df_enc.columns:
            df_enc[c] = 0

    X = df_enc[EXPECTED_COLUMNS]
    y = df_enc['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train, X_test = X_train.copy(), X_test.copy()
    X_train['oldpeak'] = X_train['oldpeak'] + 0.001
    X_test['oldpeak']  = X_test['oldpeak']  + 0.001

    lambdas = {}
    for col in CONTINUOUS:
        if X_train[col].min() > 0:
            X_train[col], lmbda = boxcox(X_train[col])
            X_test[col]         = boxcox(X_test[col], lmbda=lmbda)
            lambdas[col]        = float(lmbda)

    print(f"  Lambdas: { {k: round(v,4) for k,v in lambdas.items()} }")
    print("  Running grid search (~1 min)...")

    pipe = Pipeline([('scaler', __import__('sklearn.preprocessing', fromlist=['StandardScaler']).StandardScaler()),
                     ('clf', GradientBoostingClassifier(random_state=42))])
    gs = GridSearchCV(pipe,
        {'clf__n_estimators':[100,200], 'clf__learning_rate':[0.05,0.1],
         'clf__max_depth':[2,3],        'clf__subsample':[0.8,1.0]},
        scoring='recall', cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        n_jobs=-1, verbose=0)
    gs.fit(X_train, y_train)
    best_model = gs.best_estimator_
    print(f"  Best params: {gs.best_params_}")

    proba = best_model.predict_proba(X_test)[:,1]
    pred  = (proba >= DISEASE_THRESHOLD).astype(int)
    print(f"\n  Test results (threshold={DISEASE_THRESHOLD}):")
    for line in classification_report(y_test, pred, target_names=['No Disease','Disease']).strip().split('\n'):
        print("  " + line)
    assert proba.std() > 0.05, "Model output not varying — training failed!"

    os.makedirs(os.path.join(BASE_DIR, 'model'), exist_ok=True)
    with open(MODEL_PATH,  'wb') as f: pickle.dump(best_model, f)
    with open(LAMBDA_PATH, 'wb') as f: pickle.dump(lambdas, f)
    print(f"\n  ✓ Saved to {MODEL_PATH}")
    print("="*55 + "\n")
    return best_model, lambdas


def load_or_train(force_retrain=False):
    if not force_retrain and os.path.exists(MODEL_PATH) and os.path.exists(LAMBDA_PATH):
        try:
            with open(MODEL_PATH,  'rb') as f: m = pickle.load(f)
            with open(LAMBDA_PATH, 'rb') as f: l = pickle.load(f)
            if not isinstance(l, dict) or len(l) == 0:
                raise ValueError("Empty lambdas")
            for k, v in l.items():
                if abs(float(v)) > 20:
                    raise ValueError(f"Lambda '{k}'={v} looks wrong")
            print(f"✓ Model loaded from disk.")
            print(f"  Lambdas: { {k: round(float(v),4) for k,v in l.items()} }")
            return m, l
        except Exception as e:
            print(f"⚠  Model validation failed: {e} — retraining...")
    return train_and_save()


# ══════════════════════════════════════════════════════════════
#  PREPROCESSING
# ══════════════════════════════════════════════════════════════

def preprocess_input(input_data, lambdas):
    df = pd.DataFrame([input_data])
    for col in ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']:
        df[col] = df[col].astype(float)
    for col in ['sex', 'fbs', 'exang', 'ca', 'slope']:
        df[col] = df[col].astype(int)
    for col in ['cp', 'restecg', 'thal']:
        df[col] = df[col].astype(int)
    df['oldpeak'] = df['oldpeak'] + 0.001
    df = pd.get_dummies(df, columns=['cp', 'restecg', 'thal'], drop_first=True)
    for col, lmbda in lambdas.items():
        if col in df.columns:
            val = float(df[col].values[0])
            if val <= 0: val = abs(val) + 0.001
            df[col] = float(boxcox(np.array([val]), lmbda=float(lmbda))[0])
    for col in EXPECTED_COLUMNS:
        if col not in df.columns:
            df[col] = 0
    return df[EXPECTED_COLUMNS]


# ══════════════════════════════════════════════════════════════
#  PDF REPORT GENERATOR
# ══════════════════════════════════════════════════════════════

def generate_pdf_report(data, prob_disease, has_disease):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
    from reportlab.lib.enums import TA_CENTER

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            leftMargin=20*mm, rightMargin=20*mm,
                            topMargin=18*mm, bottomMargin=18*mm)

    RED   = colors.HexColor('#e84560')
    GREEN = colors.HexColor('#2dcc8f')
    AMBER = colors.HexColor('#f59e0b')
    DARK  = colors.HexColor('#0e1419')
    GREY  = colors.HexColor('#5a6a7a')
    LGREY = colors.HexColor('#f0f2f5')
    RISK_COLOR = RED if has_disease else GREEN

    styles = getSampleStyleSheet()
    def sty(name, **kw):
        return ParagraphStyle(name, parent=styles['Normal'], **kw)

    story = []

    # ── Header ─────────────────────────────────────────────
    story.append(Paragraph("CardioScan", sty('T', fontSize=22, textColor=DARK, fontName='Helvetica-Bold', spaceAfter=2, alignment=TA_CENTER)))
    story.append(Paragraph("Heart Disease Risk Assessment Report", sty('S', fontSize=10, textColor=GREY, fontName='Helvetica', spaceAfter=0, alignment=TA_CENTER)))
    story.append(Spacer(1, 3*mm))
    story.append(HRFlowable(width="100%", thickness=1.5, color=RED, spaceAfter=5*mm))

    # ── Meta info ───────────────────────────────────────────
    now = datetime.datetime.now().strftime("%d %B %Y, %I:%M %p")
    meta = Table([
        ['Report Generated', now],
        ['Model', 'Gradient Boosting Classifier (scikit-learn)'],
        ['Dataset', 'Cleveland Heart Disease Dataset (1,025 samples)'],
    ], colWidths=[50*mm, 110*mm])
    meta.setStyle(TableStyle([
        ('FONTNAME',(0,0),(-1,-1),'Helvetica'), ('FONTNAME',(0,0),(0,-1),'Helvetica-Bold'),
        ('FONTSIZE',(0,0),(-1,-1),8.5),
        ('TEXTCOLOR',(0,0),(0,-1),DARK), ('TEXTCOLOR',(1,0),(1,-1),GREY),
        ('ROWBACKGROUNDS',(0,0),(-1,-1),[LGREY,colors.white]),
        ('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4),
        ('LEFTPADDING',(0,0),(-1,-1),6),
    ]))
    story.append(meta)
    story.append(Spacer(1, 6*mm))

    # ── Result banner ────────────────────────────────────────
    pct   = round(prob_disease * 100, 1)
    label = "ELEVATED RISK DETECTED" if has_disease else "LOW RISK PROFILE"
    story.append(Paragraph(label, sty('R', fontSize=18, textColor=RISK_COLOR, fontName='Helvetica-Bold', alignment=TA_CENTER, spaceAfter=2)))
    story.append(Paragraph(f"Probability of Heart Disease: <b>{pct}%</b>",
                            sty('P', fontSize=11, textColor=GREY, fontName='Helvetica', alignment=TA_CENTER, spaceAfter=6)))
    story.append(Table([['']], colWidths=[170*mm], rowHeights=[2.5*mm]))
    story[-1].setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),RISK_COLOR)]))
    story.append(Spacer(1, 6*mm))

    # ── Patient parameters ───────────────────────────────────
    story.append(Paragraph("Patient Parameters", sty('H', fontSize=11, textColor=DARK, fontName='Helvetica-Bold', spaceBefore=4, spaceAfter=3)))
    story.append(HRFlowable(width="100%", thickness=0.5, color=LGREY, spaceAfter=3*mm))

    cp_map    = {0:'Typical Angina',1:'Atypical Angina',2:'Non-anginal Pain',3:'Asymptomatic'}
    ecg_map   = {0:'Normal',1:'ST-T Abnormality',2:'LV Hypertrophy'}
    slope_map = {0:'Upsloping',1:'Flat',2:'Downsloping'}
    thal_map  = {0:'Normal',1:'Fixed Defect',2:'Reversible Defect',3:'Not Described'}

    pt = Table([
        ['Parameter','Value','Parameter','Value'],
        ['Age', str(data.get('age','-')),                        'Max Heart Rate', f"{data.get('thalach','-')} bpm"],
        ['Sex', 'Male' if data.get('sex')==1 else 'Female',      'Exercise Angina','Yes' if data.get('exang')==1 else 'No'],
        ['Chest Pain', cp_map.get(data.get('cp',0),'-'),         'ST Depression',  str(data.get('oldpeak','-'))],
        ['Resting BP', f"{data.get('trestbps','-')} mmHg",       'ST Slope',       slope_map.get(data.get('slope',0),'-')],
        ['Cholesterol', f"{data.get('chol','-')} mg/dl",         'Major Vessels',  str(data.get('ca','-'))],
        ['Fasting Sugar','True' if data.get('fbs')==1 else 'False', 'Thalassemia', thal_map.get(data.get('thal',0),'-')],
        ['Resting ECG', ecg_map.get(data.get('restecg',0),'-'), '', ''],
    ], colWidths=[42*mm,43*mm,42*mm,43*mm])
    pt.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0),DARK),('TEXTCOLOR',(0,0),(-1,0),colors.white),
        ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('ALIGN',(0,0),(-1,0),'CENTER'),
        ('FONTSIZE',(0,0),(-1,-1),8.5),('FONTNAME',(0,1),(-1,-1),'Helvetica'),
        ('FONTNAME',(0,1),(0,-1),'Helvetica-Bold'),('FONTNAME',(2,1),(2,-1),'Helvetica-Bold'),
        ('TEXTCOLOR',(0,1),(0,-1),DARK),('TEXTCOLOR',(2,1),(2,-1),DARK),
        ('TEXTCOLOR',(1,1),(1,-1),GREY),('TEXTCOLOR',(3,1),(3,-1),GREY),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,LGREY]),
        ('GRID',(0,0),(-1,-1),0.3,colors.HexColor('#dde3ea')),
        ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),('LEFTPADDING',(0,0),(-1,-1),6),
    ]))
    story.append(pt)
    story.append(Spacer(1, 6*mm))

    # ── Risk factor analysis ─────────────────────────────────
    story.append(Paragraph("Risk Factor Analysis", sty('H2', fontSize=11, textColor=DARK, fontName='Helvetica-Bold', spaceBefore=4, spaceAfter=3)))
    story.append(HRFlowable(width="100%", thickness=0.5, color=LGREY, spaceAfter=3*mm))

    def rlevel(key, val):
        if key=='thalach':  return ('Normal',GREEN) if val>=150 else ('Moderate',AMBER) if val>=120 else ('Concern',RED)
        if key=='oldpeak':  return ('Low',GREEN) if val<1.0 else ('Moderate',AMBER) if val<2.0 else ('High',RED)
        if key=='chol':     return ('Normal',GREEN) if val<200 else ('Borderline',AMBER) if val<240 else ('High',RED)
        if key=='trestbps': return ('Normal',GREEN) if val<130 else ('Elevated',AMBER) if val<140 else ('High',RED)
        if key=='ca':       return ('Normal',GREEN) if val==0 else ('Moderate',AMBER) if val==1 else ('High',RED)
        if key=='exang':    return ('Normal',GREEN) if val==0 else ('Risk',RED)
        return ('—',GREY)

    rf_rows = [['Feature','Patient Value','Clinical Range','Risk Level']]
    rf_clrs = []
    for label, key, val_str, ref in [
        ('Max Heart Rate','thalach', f"{data.get('thalach','-')} bpm",  'Normal: >150 bpm'),
        ('ST Depression', 'oldpeak', str(data.get('oldpeak','-')),       'Low risk: <1.0'),
        ('Cholesterol',   'chol',    f"{data.get('chol','-')} mg/dl",   'Normal: <200 mg/dl'),
        ('Resting BP',    'trestbps',f"{data.get('trestbps','-')} mmHg",'Normal: <130 mmHg'),
        ('Major Vessels', 'ca',      str(data.get('ca','-')),            'Normal: 0'),
        ('Exercise Angina','exang',  'Yes' if data.get('exang')==1 else 'No','Normal: No'),
    ]:
        lv, col = rlevel(key, data.get(key, 0))
        rf_rows.append([label, val_str, ref, lv])
        rf_clrs.append(col)

    rft = Table(rf_rows, colWidths=[50*mm,40*mm,50*mm,30*mm])
    rfts = [
        ('BACKGROUND',(0,0),(-1,0),DARK),('TEXTCOLOR',(0,0),(-1,0),colors.white),
        ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('ALIGN',(0,0),(-1,0),'CENTER'),
        ('FONTSIZE',(0,0),(-1,-1),8.5),('FONTNAME',(0,1),(-1,-1),'Helvetica'),
        ('FONTNAME',(0,1),(0,-1),'Helvetica-Bold'),
        ('TEXTCOLOR',(0,1),(0,-1),DARK),('TEXTCOLOR',(1,1),(2,-1),GREY),
        ('ALIGN',(3,0),(3,-1),'CENTER'),('FONTNAME',(3,1),(3,-1),'Helvetica-Bold'),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,LGREY]),
        ('GRID',(0,0),(-1,-1),0.3,colors.HexColor('#dde3ea')),
        ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),
        ('LEFTPADDING',(0,0),(-1,-1),6),
    ]
    for i, col in enumerate(rf_clrs):
        rfts.append(('TEXTCOLOR',(3,i+1),(3,i+1),col))
    rft.setStyle(TableStyle(rfts))
    story.append(rft)
    story.append(Spacer(1, 6*mm))

    # ── Recommendation ───────────────────────────────────────
    story.append(Paragraph("Recommendation", sty('H3', fontSize=11, textColor=DARK, fontName='Helvetica-Bold', spaceBefore=4, spaceAfter=3)))
    story.append(HRFlowable(width="100%", thickness=0.5, color=LGREY, spaceAfter=3*mm))
    rec_text = (
        "Based on the assessment, this patient presents with <b>elevated cardiovascular risk</b>. "
        "It is strongly recommended to <b>consult a qualified cardiologist</b> for further evaluation, "
        "which may include stress testing, echocardiography, or coronary angiography."
        if has_disease else
        "Based on the assessment, this patient presents with a <b>low cardiovascular risk profile</b>. "
        "Maintain a <b>heart-healthy lifestyle</b> — regular exercise, balanced diet, and routine annual check-ups."
    )
    rec_p = Paragraph(rec_text, sty('RC', fontSize=9, textColor=DARK, fontName='Helvetica', leading=14))
    rec_t = Table([[rec_p]], colWidths=[170*mm])
    rec_t.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,-1), colors.HexColor('#fff5f6') if has_disease else colors.HexColor('#f0fdf8')),
        ('LEFTPADDING',(0,0),(-1,-1),10),('RIGHTPADDING',(0,0),(-1,-1),10),
        ('TOPPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),8),
        ('LINEBEFORE',(0,0),(0,-1),3, RISK_COLOR),
    ]))
    story.append(rec_t)
    story.append(Spacer(1, 8*mm))

    # ── Disclaimer ───────────────────────────────────────────
    story.append(HRFlowable(width="100%", thickness=0.5, color=LGREY, spaceAfter=3*mm))
    story.append(Paragraph(
        "DISCLAIMER: This report is generated by an AI-based screening tool for educational and "
        "demonstration purposes only. It does NOT constitute medical advice and should NOT replace "
        "professional medical diagnosis or treatment. Always consult a qualified healthcare provider.",
        sty('D', fontSize=7.5, textColor=GREY, fontName='Helvetica-Oblique')))

    doc.build(story)
    buf.seek(0)
    return buf


# ══════════════════════════════════════════════════════════════
#  FLASK ROUTES
# ══════════════════════════════════════════════════════════════

app = Flask(__name__, template_folder='templates')


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        required = ['age','sex','cp','trestbps','chol','fbs',
                    'restecg','thalach','exang','oldpeak','slope','ca','thal']
        for f in required:
            if f not in data:
                return jsonify({"error": f"Missing field: {f}"}), 400

        df           = preprocess_input(data, boxcox_lambdas)
        proba        = model.predict_proba(df)[0]
        prob_disease = float(proba[1])
        has_disease  = prob_disease >= DISEASE_THRESHOLD

        print(f"  P(disease)={prob_disease:.4f}  →  {'RISK' if has_disease else 'NO RISK'}")
        return jsonify({"Disease": has_disease, "probability_disease": prob_disease})

    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route('/report', methods=['POST'])
def report():
    """Generate and return a PDF report for the given patient data."""
    try:
        body = request.json
        required = ['age','sex','cp','trestbps','chol','fbs',
                    'restecg','thalach','exang','oldpeak','slope','ca','thal']
        for f in required:
            if f not in body:
                return jsonify({"error": f"Missing field: {f}"}), 400

        df           = preprocess_input(body, boxcox_lambdas)
        proba        = model.predict_proba(df)[0]
        prob_disease = float(proba[1])
        has_disease  = prob_disease >= DISEASE_THRESHOLD

        pdf_buf = generate_pdf_report(body, prob_disease, has_disease)

        filename = f"CardioScan_Report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        return send_file(
            pdf_buf,
            mimetype='application/pdf',
            as_attachment=True,
            download_name=filename
        )

    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ══════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--retrain', action='store_true', help='Force retrain')
    args = parser.parse_args()
    model, boxcox_lambdas = load_or_train(force_retrain=args.retrain)
    print("✓ Starting Flask — http://127.0.0.1:5000\n")
    app.run(debug=False)
else:
    model, boxcox_lambdas = load_or_train(force_retrain=False)