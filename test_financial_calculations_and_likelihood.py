"""
test_financial_calculations_and_likelihood.py – End-to-end verification of:
1. Exact interest-free financial indicators:
   - Total Monthly Income = Applicant Income + Co-applicant Income
   - Estimated Monthly Principal Repayment (excludes interest) = Loan Amount / Loan Tenure in Months
   - Approximate Debt-to-Income Ratio = (Existing Monthly EMIs + Estimated Monthly Principal Repayment) / Total Monthly Income * 100
   - Annual Income = Total Monthly Income * 12
   - Loan-to-Annual-Income Ratio = Loan Amount / Annual Income
   - Available Monthly Income = Total Monthly Income - Existing Monthly EMIs - Estimated Monthly Principal Repayment
2. Handling missing existing EMIs safely without inventing values -> Prediction Unavailable
3. Actual trained ML model predict_proba() on Strong, Average, and Weak profiles WITHOUT interest rate
4. Overview UI rendering (percentage, High/Medium/Low, Principal Repayment, Approx. DTI, LTI, Available Income, Top Factors)
5. Independent verification + human-only final decision (never auto-approve or auto-reject) + permanent lock
"""

import os
import sys
import unittest
from bs4 import BeautifulSoup

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

import test_env  # isolated temp DB - must precede "from app import"
from app import app, db, Applicant, LoanApplication, Document, _run_pipeline
from ml.features import repayment_metrics, monthly_principal_repayment
from ml.predictor import predict
from ml.explainer import explain
from test_decision_logic_scenarios import create_sample_pdf


class TestFinancialCalculationsAndLikelihood(unittest.TestCase):

    def setUp(self):
        self.client = app.test_client()
        self.ctx = app.app_context()
        self.ctx.push()

    def tearDown(self):
        self.ctx.pop()

    def test_01_exact_interest_free_financial_formulas(self):
        """Verify Principal Repayment, Total Monthly Income, Approx DTI%, Annual Income, LTI, Available Income."""
        P = 1_200_000.0
        n = 120
        m_inc = 80_000.0
        c_inc = 20_000.0
        ex_emi = 10_000.0

        m = repayment_metrics(
            monthly_income=m_inc,
            coapplicant_income=c_inc,
            loan_amount=P,
            tenure_months=n,
            existing_loans=1,
            existing_monthly_emi=ex_emi,
        )

        expected_principal_repayment = P / n  # 10,000.00
        expected_total = 100_000.0
        expected_annual = 1_200_000.0
        expected_dti_pct = (ex_emi + expected_principal_repayment) / expected_total * 100.0  # 20.0%
        expected_lti = P / expected_annual  # 1.0x
        expected_avail = expected_total - ex_emi - expected_principal_repayment  # 80,000.00

        self.assertAlmostEqual(m['total_monthly_income'], expected_total, places=2)
        self.assertAlmostEqual(m['annual_income'], expected_annual, places=2)
        self.assertAlmostEqual(m['estimated_principal_repayment'], expected_principal_repayment, places=2)
        self.assertAlmostEqual(m['dti_percent'], expected_dti_pct, places=2)
        self.assertAlmostEqual(m['lti'], expected_lti, places=4)
        self.assertAlmostEqual(m['available_monthly_income'], expected_avail, places=2)
        self.assertTrue(m['available_for_ml'])
        print(
            f"\n[EXACT FORMULAS] Total=Rs {m['total_monthly_income']:,.0f}, "
            f"Est. Principal Repayment=Rs {m['estimated_principal_repayment']:,.2f}, "
            f"Approx DTI={m['dti_percent']:.2f}%, LTI={m['lti']:.2f}x, "
            f"Available=Rs {m['available_monthly_income']:,.2f}"
        )

    def test_02_missing_existing_emi_never_invented(self):
        """Missing existing monthly EMIs for active loans must return Unavailable instead of inventing defaults."""
        m_no_emi = repayment_metrics(80000, 0, 500000, 60, existing_loans=2, existing_monthly_emi=None)
        self.assertIsNone(m_no_emi['dti_percent'])
        self.assertIsNone(m_no_emi['available_monthly_income'])
        self.assertFalse(m_no_emi['available_for_ml'])
        self.assertTrue(any('existing monthly emis' in r.lower() for r in m_no_emi['missing_reasons']))

        p_no_emi = predict({
            'monthly_income': 80000, 'coapplicant_income': 0,
            'loan_amount': 500000, 'loan_tenure': 60,
            'credit_score': 780,
            'existing_loans': 2, 'existing_monthly_emi': None,
            'employment_type': 'Salaried',
        })
        self.assertFalse(p_no_emi['available'])
        self.assertIsNone(p_no_emi['probability'])
        self.assertEqual(p_no_emi['likelihood_category'], 'Prediction Unavailable')
        self.assertIn('existing monthly emis', p_no_emi['error_reason'].lower())
        print("\n[MISSING DATA CHECK] Missing existing EMIs cleanly returned Prediction Unavailable.")

    def test_03_strong_average_weak_profiles_without_interest_rate(self):
        """Test Strong, Average, and Weak financial profiles with actual trained ML model (no interest rate)."""
        profiles = [
            (
                'Strong Profile A',
                dict(
                    monthly_income=180000, coapplicant_income=60000,
                    loan_amount=500000, loan_tenure=36,
                    credit_score=820, existing_loans=0, existing_monthly_emi=0,
                    dependents=0, employment_type='Salaried',
                ),
                'High',
            ),
            (
                'Strong Profile B',
                dict(
                    monthly_income=95000, coapplicant_income=25000,
                    loan_amount=500000, loan_tenure=48,
                    credit_score=780, existing_loans=0, existing_monthly_emi=0,
                    dependents=1, employment_type='Salaried',
                ),
                'High',
            ),
            (
                'Average Profile',
                dict(
                    monthly_income=50000, coapplicant_income=0,
                    loan_amount=600000, loan_tenure=60,
                    credit_score=670, existing_loans=1, existing_monthly_emi=5000,
                    dependents=1, employment_type='Salaried',
                ),
                'Medium',
            ),
            (
                'Weak Profile',
                dict(
                    monthly_income=22000, coapplicant_income=0,
                    loan_amount=2000000, loan_tenure=60,
                    credit_score=480, existing_loans=4, existing_monthly_emi=15000,
                    dependents=3, employment_type='Self-Employed',
                ),
                'Low',
            ),
        ]

        print("\n[PROFILE BENCHMARK RESULTS - ACTUAL MODEL OUTPUTS (NO INTEREST RATE)]")
        for label, prof, expected_cat in profiles:
            res = predict(prof)
            fm = res['financial_metrics']
            factors = explain(prof)[:3]
            top_str = ', '.join(f"{x['feature']} ({x['impact']:+.3f})" for x in factors)
            print(
                f"  {label:18s} | Prob={res['probability']:.4f} ({res['likelihood_display']}) | "
                f"Principal/mo=Rs {fm['estimated_principal_repayment']:,.0f} | Approx DTI={fm['dti_percent']:.1f}% | "
                f"LTI={fm['lti']:.2f}x | Avail=Rs {fm['available_monthly_income']:,.0f}\n"
                f"                     Top Factors: {top_str}"
            )
            self.assertTrue(res['available'])
            self.assertNotIn('interest_rate', res['feature_vector'])
            self.assertEqual(res['likelihood_category'], expected_cat)
            self.assertTrue(len(factors) > 0)

    def test_04_end_to_end_ui_and_auto_approval_workflow(self):
        """Verify UI works without interest rate, labels principal repayment clearly, and auto-approves & locks eligible apps."""
        resp_post = self.client.post('/apply', data={
            'full_name': 'Aarav Mehta',
            'dob': '1990-05-15',
            'gender': 'Male',
            'married': 'Yes',
            'dependents': '1',
            'phone': '+91 9876543210',
            'email': 'aarav@example.com',
            'address': 'Flat 402, Green Heights, MG Road, Bangalore 560001',
            'employment_type': 'Salaried',
            'employer_name': 'Tata Consultancy Services',
            'education': 'Graduate',
            'property_area': 'Urban',
            'monthly_income': '120000',
            'coapplicant_income': '30000',
            'credit_score': '800',
            'existing_loans': '0',
            'existing_monthly_emi': '0',
            'loan_amount': '600000',
            'loan_tenure': '48',
            'loan_purpose': 'Home',
        }, follow_redirects=False)
        self.assertEqual(resp_post.status_code, 302)
        la = LoanApplication.query.order_by(LoanApplication.id.desc()).first()
        self.assertIsNotNone(la)

        app_dir = os.path.join(app.config['UPLOAD_FOLDER'], str(la.id))
        docs = {
            'aadhaar': ["Name: Aarav Mehta", "DOB: 15/05/1990", "Address: Flat 402, Green Heights, MG Road, Bangalore 560001"],
            'pan': ["Name: Aarav Mehta", "PAN: ABCPM1234A"],
            'salary_slip': ["Employee Name: Aarav Mehta", "Employer: Tata Consultancy Services", "Gross Monthly Salary: Rs 120,000"],
            'bank_statement': ["Account Holder: Aarav Mehta", "Salary Credits: Rs 120,000"],
            'employment_certificate': ["This certifies Aarav Mehta works at Tata Consultancy Services."],
            'address_proof': ["Name: Aarav Mehta", "Address: Flat 402, Green Heights, MG Road, Bangalore 560001"],
        }
        for dt, lines in docs.items():
            fpath = os.path.join(app_dir, f"{dt}.pdf")
            create_sample_pdf(fpath, lines)
            db.session.add(Document(application_id=la.id, doc_type=dt, file_path=fpath))
        db.session.commit()

        _run_pipeline(la.id)
        db.session.refresh(la)

        self.assertEqual(la.verification_status, "Passed")
        self.assertGreaterEqual(la.approval_probability, 0.70)
        self.assertEqual(la.prediction, "Approved")
        self.assertEqual(la.manual_review_status, "Not Required")
        self.assertTrue(la.is_locked)

        resp = self.client.get(f'/results/{la.id}')
        self.assertEqual(resp.status_code, 200)
        html = resp.data.decode('utf-8')
        text = BeautifulSoup(html, 'html.parser').get_text()

        self.assertIn("Total Monthly Income", text)
        self.assertIn("Estimated Monthly Principal Repayment", text)
        self.assertIn("Estimate excluding interest", text)
        self.assertIn("Approximate Debt-to-Income Ratio (DTI)", text)
        self.assertIn("Loan-to-Annual-Income Ratio", text)
        self.assertIn("Available Monthly Income", text)
        self.assertNotIn("Estimated Monthly EMI", text)
        self.assertIn("Important Factors Influencing Prediction", text)
        self.assertIn("High", text)
        self.assertIn("Satisfied", text)
        self.assertNotIn("Manual Review", text)
        self.assertNotIn("Approve Loan", html)
        self.assertNotIn("Reject Loan", html)

        # Attempting to override a permanently locked auto-approved loan must fail
        self.client.post(f'/manual_review/{la.id}', data={'action': 'reject', 'comments': 'Override'}, follow_redirects=True)
        db.session.refresh(la)
        self.assertEqual(la.prediction, "Approved")
        self.assertEqual(la.manual_review_status, "Not Required")
        self.assertTrue(la.is_locked)
        print("\n[END-TO-END WORKFLOW] Verified UI without interest rate, principal repayment labels, automatic approval, and lock.")

    def test_05_apply_form_with_missing_existing_emi_shows_unavailable(self):
        """Submit /apply with active existing loans but blank existing_monthly_emi -> Prediction Unavailable."""
        resp = self.client.post('/apply', data={
            'full_name': 'Neha Kulkarni',
            'dob': '1993-04-12',
            'gender': 'Female',
            'married': 'No',
            'dependents': '0',
            'phone': '+91 9876543210',
            'email': 'neha@example.com',
            'address': '10 FC Road, Pune 411004',
            'employment_type': 'Salaried',
            'employer_name': 'Infosys Ltd',
            'education': 'Graduate',
            'property_area': 'Urban',
            'monthly_income': '70000',
            'coapplicant_income': '0',
            'credit_score': '750',
            'existing_loans': '2',
            'existing_monthly_emi': '',
            'loan_amount': '500000',
            'loan_tenure': '60',
            'loan_purpose': 'Home',
        }, follow_redirects=False)
        self.assertEqual(resp.status_code, 302)
        app_obj = LoanApplication.query.order_by(LoanApplication.id.desc()).first()
        self.assertIsNotNone(app_obj)

        _run_pipeline(app_obj.id)
        db.session.refresh(app_obj)
        self.assertIsNone(app_obj.approval_probability)
        self.assertEqual(app_obj.prediction, "Action Required")

        res_page = self.client.get(f'/results/{app_obj.id}')
        self.assertEqual(res_page.status_code, 200)
        html_text = BeautifulSoup(res_page.data.decode('utf-8'), 'html.parser').get_text()
        self.assertIn("Prediction Unavailable", html_text)
        self.assertIn("Existing monthly EMIs were not provided", html_text)
        print("\n[MISSING FORM INPUT UI] Verified blank existing_monthly_emi with active loans displays Prediction Unavailable & reason.")


if __name__ == '__main__':
    unittest.main(verbosity=2)
