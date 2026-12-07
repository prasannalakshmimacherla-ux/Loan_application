"""Quick end-to-end test of the ML pipeline (prediction -> risk -> SHAP)."""
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
os.chdir(BASE_DIR)

sample = {
    'full_name':         'Ravi Kumar',
    'gender':            'Male',
    'married':           'Yes',
    'dependents':        2,
    'education':         'Graduate',
    'employment_type':   'Salaried',
    'monthly_income':    60000,
    'coapplicant_income': 15000,
    'loan_amount':       300000,
    'loan_tenure':       120,
    'credit_score':      730,
    'existing_loans':    1,
    'existing_monthly_emi': 5000,
    'property_area':     'Urban',
}

from ml.predictor import predict
from ml.explainer import explain
from ml.risk import get_risk_level

p = predict(sample)
assert p.get('available', True), f"Prediction unavailable: {p.get('error_reason')}"
prob = p['probability']
assert prob is not None and 0.0 <= prob <= 1.0, f"Probability out of range: {prob}"
print(f"[OK] Prediction: {p.get('prediction')}  |  Probability: {prob:.4f}")

r = get_risk_level(prob, 'Passed')
assert r.get('level') in ('Low', 'Medium', 'High'), f"Unexpected risk level: {r}"
print(f"[OK] Risk: {r['level']}")

shap_data = explain(sample)
assert isinstance(shap_data, list) and shap_data, "SHAP returned no features"
print(f"[OK] SHAP: {len(shap_data)} features returned")
top = shap_data[0]
print(f"     Top factor: {top['feature']} (impact={top['impact']})")

print("\n[OK] Pipeline test passed.")
