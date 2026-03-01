from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
from datetime import date
import numpy as np
import os

app = Flask(__name__)

# ── Load stacking model & preprocessor ────────────────────────
try:
    preprocessor = joblib.load('preprocessor.joblib')
    model = joblib.load('model.joblib')
    print("Stacking model loaded successfully!")
except Exception as e:
    print(f"Model not found ({e}). Please run model.py first to train the model.")
    preprocessor = None
    model = None

# ── Load TabNet (optional but used in training augmentation) ──
try:
    from pytorch_tabnet.tab_model import TabNetClassifier
    tabnet_model = TabNetClassifier()
    tabnet_model.load_model('tabnet_model.zip')
    print("TabNet model loaded successfully!")
    _tabnet_available = True
except Exception as e:
    print(f"TabNet not loaded ({e}). Falling back to zero-padded column.")
    tabnet_model = None
    _tabnet_available = False

# Categories for dropdowns
CATEGORIES = {
    'continent': ['Asia', 'Europe', 'North America', 'South America', 'Africa', 'Oceania'],
    'education_of_employee': ["Bachelor's", "Master's", "High School", "Doctorate"],
    'has_job_experience': ['Y', 'N'],
    'requires_job_training': ['Y', 'N'],
    'region_of_employment': ['Northeast', 'Midwest', 'South', 'West'],
    'unit_of_wage': ['Year', 'Month', 'Week', 'Hour'],
    'full_time_position': ['Y', 'N']
}


def predict_visa_status(data):
    """Predict visa status based on input data."""
    if model is None or preprocessor is None:
        return "Model not available", 0.5

    input_df = pd.DataFrame([data])
    current_year = date.today().year
    input_df['company_age'] = current_year - input_df['yr_of_estab']
    input_df.drop('yr_of_estab', axis=1, inplace=True)

    expected_columns = [
        'continent', 'education_of_employee', 'has_job_experience',
        'requires_job_training', 'no_of_employees', 'region_of_employment',
        'prevailing_wage', 'unit_of_wage', 'full_time_position', 'company_age'
    ]
    input_df = input_df[expected_columns]

    processed = preprocessor.transform(input_df)

    # Augment with TabNet probability column (mirrors training pipeline)
    if _tabnet_available and tabnet_model is not None:
        tabnet_prob = tabnet_model.predict_proba(
            processed.astype(np.float32))[:, 1]
    else:
        # Graceful fallback: use 0.5 so meta-learner ignores this feature
        tabnet_prob = np.array([0.5])

    processed_aug = np.column_stack([processed, tabnet_prob])

    prediction = model.predict(processed_aug)
    probability = model.predict_proba(processed_aug)[0][1]

    status = "⚠️ DENIED" if prediction[0] == 1 else "✅ CERTIFIED"
    return status, probability


@app.route('/')
def home():
    current_year = date.today().year
    return render_template('index.html', categories=CATEGORIES, current_year=current_year)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = {
            'continent':             request.form['continent'],
            'education_of_employee': request.form['education_of_employee'],
            'has_job_experience':    request.form['has_job_experience'],
            'requires_job_training': request.form['requires_job_training'],
            'no_of_employees':       float(request.form['no_of_employees']),
            'yr_of_estab':           int(request.form['yr_of_estab']),
            'region_of_employment':  request.form['region_of_employment'],
            'prevailing_wage':       float(request.form['prevailing_wage']),
            'unit_of_wage':          request.form['unit_of_wage'],
            'full_time_position':    request.form['full_time_position'],
        }

        status, risk = predict_visa_status(data)

        if risk < 0.3:
            risk_level, risk_text = "low", "Low Risk"
        elif risk < 0.6:
            risk_level, risk_text = "medium", "Medium Risk"
        else:
            risk_level, risk_text = "high", "High Risk"

        return jsonify({
            'success':        True,
            'status':         status,
            'risk_percentage': f"{risk:.2%}",
            'risk_level':     risk_level,
            'risk_text':      risk_text,
            'recommendation': (
                "Consider improving application details to reduce denial risk."
                if risk > 0.5 else "Application looks strong!"
            ),
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


if __name__ == '__main__':
    app.run(debug=True, port=5000)
