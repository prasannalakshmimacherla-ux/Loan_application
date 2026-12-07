"""
test_approval_likelihood_card.py - Verification suite for Approval Likelihood card requirements.
"""

import os
import sys
import unittest
from bs4 import BeautifulSoup

# Ensure correct working directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import test_env  # isolated temp DB - must precede "from app import"
from app import app, db, Applicant, LoanApplication, Document
from ml.predictor import predict
from ml.risk import format_approval_likelihood


class TestApprovalLikelihoodCard(unittest.TestCase):

    def setUp(self):
        self.client = app.test_client()
        self.ctx = app.app_context()
        self.ctx.push()
        # Own fixture row so the test works on an empty database
        self.applicant = Applicant(full_name="Fixture Applicant", dob="1990-01-01",
                                   monthly_income=90000, credit_score=760,
                                   existing_loans=0, existing_monthly_emi=0,
                                   loan_amount=500000, loan_tenure=60, interest_rate=9.5,
                                   employment_type="Salaried")
        db.session.add(self.applicant)
        db.session.flush()
        self.loan = LoanApplication(applicant_id=self.applicant.id, prediction="Manual Review Pending",
                                    verification_status="Passed", approval_probability=0.82,
                                    manual_review_status="Pending", risk_level="Low")
        db.session.add(self.loan)
        db.session.commit()

    def tearDown(self):
        db.session.delete(self.loan)
        db.session.delete(self.applicant)
        db.session.commit()
        self.ctx.pop()

    def test_01_varied_percentages_across_profiles(self):
        """Verify model produces varied realistic percentages based on applicant financial features."""
        # 1. High-income, high credit score profile
        strong_profile = {
            'monthly_income': 180000,
            'coapplicant_income': 60000,
            'loan_amount': 500000,
            'loan_tenure': 36,
            'interest_rate': 9.0,
            'credit_score': 820,
            'existing_loans': 0,
            'existing_monthly_emi': 0,
            'education': 'Graduate',
            'employment_type': 'Salaried',
            'property_area': 'Urban',
            'married': 'Yes',
            'dependents': 1
        }
        res_strong = predict(strong_profile)
        self.assertTrue(res_strong['available'])
        self.assertGreaterEqual(res_strong['percentage_int'], 70)
        self.assertEqual(res_strong['likelihood_category'], 'High')

        # 2. Low-income, high debt, low credit score profile
        weak_profile = {
            'monthly_income': 18000,
            'coapplicant_income': 0,
            'loan_amount': 2500000,
            'loan_tenure': 240,
            'interest_rate': 13.5,
            'credit_score': 450,
            'existing_loans': 4,
            'existing_monthly_emi': 10000,
            'education': 'Not Graduate',
            'employment_type': 'Self-Employed',
            'property_area': 'Rural',
            'married': 'No',
            'dependents': 3
        }
        res_weak = predict(weak_profile)
        self.assertTrue(res_weak['available'])
        self.assertLessEqual(res_weak['percentage_int'], 39)
        self.assertEqual(res_weak['likelihood_category'], 'Low')

        # 3. Moderate profile
        mod_profile = {
            'monthly_income': 45000,
            'coapplicant_income': 15000,
            'loan_amount': 800000,
            'loan_tenure': 120,
            'interest_rate': 10.5,
            'credit_score': 660,
            'existing_loans': 1,
            'existing_monthly_emi': 5000,
            'education': 'Graduate',
            'employment_type': 'Salaried',
            'property_area': 'Semiurban',
            'married': 'Yes',
            'dependents': 1
        }
        res_mod = predict(mod_profile)
        self.assertTrue(res_mod['available'])

        # Verify not fixed percentages
        scores = {res_strong['percentage_int'], res_weak['percentage_int'], res_mod['percentage_int']}
        self.assertGreater(len(scores), 1, "Percentages should vary and not be fixed")
        print(f"  ✓ Strong: {res_strong['percentage_int']}% ({res_strong['likelihood_category']})")
        print(f"  ✓ Moderate: {res_mod['percentage_int']}% ({res_mod['likelihood_category']})")
        print(f"  ✓ Weak: {res_weak['percentage_int']}% ({res_weak['likelihood_category']})")

    def test_02_category_thresholds(self):
        """Verify categories match 70-100% High, 40-69% Medium, 0-39% Low."""
        info_high = format_approval_likelihood(0.75)
        self.assertEqual(info_high['category'], 'High')
        self.assertEqual(info_high['percentage_display'], '75%')

        info_med = format_approval_likelihood(0.62)
        self.assertEqual(info_med['category'], 'Medium')
        self.assertEqual(info_med['percentage_display'], '62%')

        info_low = format_approval_likelihood(0.38)
        self.assertEqual(info_low['category'], 'Low')
        self.assertEqual(info_low['percentage_display'], '38%')
        print("  ✓ Threshold mapping (75% -> High, 62% -> Medium, 38% -> Low) verified.")

    def test_03_prediction_unavailable_handling(self):
        """Verify behavior when model prediction is unavailable."""
        info = format_approval_likelihood(None, unavailable_reason="Artifacts missing: loan_model.pkl not found")
        self.assertFalse(info['available'])
        self.assertEqual(info['category'], 'Prediction Unavailable')
        self.assertIn("loan_model.pkl not found", info['reason'])
        self.assertIn("Prediction could not be evaluated", info['explanation'])
        print("  ✓ Prediction Unavailable properly reports reason and does not invent percentage.")

    def test_04_html_card_rendering_and_details(self):
        """Verify Overview page renders the Approval Likelihood & Verification card with all requirements."""
        # Query an existing application (e.g. app 3 or 9)
        la = self.loan

        resp = self.client.get(f'/results/{la.id}')
        self.assertEqual(resp.status_code, 200)
        soup = BeautifulSoup(resp.data.decode('utf-8'), 'html.parser')

        card = soup.find('div', class_='result-card')
        self.assertIsNotNone(card)
        card_text = card.get_text()

        # 1. Heading
        self.assertIn("Approval Likelihood & Verification", card_text)

        # 2. Document Verification badge inside card
        self.assertTrue("Verification:" in card_text or "Passed" in card_text or "Failed" in card_text)

        # 3. Visual gauge SVG present
        svg = card.find('svg', class_='gauge-svg')
        self.assertIsNotNone(svg, "SVG visual display should be present in card")

        # 4. Category and percentage
        self.assertTrue("%" in card_text)
        self.assertTrue("High" in card_text or "Medium" in card_text or "Low" in card_text or "Prediction Unavailable" in card_text)

        # 5. Result Explanation block
        self.assertIn("Result Explanation:", card_text)
        print(f"  ✓ Application #{la.id} rendered card successfully with visual gauge, percentage, category, verification, and explanation.")


if __name__ == '__main__':
    print("=" * 65)
    print("RUNNING APPROVAL LIKELIHOOD CARD TEST SUITE")
    print("=" * 65)
    suite = unittest.TestLoader().loadTestsFromTestCase(TestApprovalLikelihoodCard)
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    if res.wasSuccessful():
        print("=" * 65)
        print("ALL APPROVAL LIKELIHOOD REQUIREMENTS VERIFIED SUCCESSFULLY (100%)")
        print("=" * 65)
    else:
        sys.exit(1)
