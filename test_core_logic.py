"""
test_core_logic.py - fast tests for the core logic (no database, no web server needed):
  OCR field extraction, document verification, lending rules, ML predictor, PDF report.

Run:  python test_core_logic.py        (train the model first: python ml/train_model.py)
"""
import os
import sys
import shutil
import tempfile
import unittest

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer

from ocr.ocr_engine import extract_text, extract_fields
from ocr.verifier import verify_document, aggregate_verification, REQUIRED_DOCS
from ml.rules import evaluate_lending_rules
from ml.features import monthly_principal_repayment, repayment_metrics

MODEL_READY = os.path.exists(os.path.join(BASE_DIR, 'ml', 'loan_model.pkl'))


def make_pdf(path, title, lines):
    styles = getSampleStyleSheet()
    story = [Paragraph(f"<b>{title}</b>", styles['Heading1']), Spacer(1, 10)]
    for line in lines:
        story += [Paragraph(line, styles['Normal']), Spacer(1, 5)]
    SimpleDocTemplate(path, pagesize=A4).build(story)


APPLICANT = dict(
    full_name='Aarav Mehta', dob='1992-05-12', address='Banjara Hills, Hyderabad',
    employer_name='Example Technologies Pvt Ltd', monthly_income=95000,
    coapplicant_income=25000, credit_score=810, existing_loans=0, existing_monthly_emi=0,
    loan_amount=400000, loan_tenure=60, interest_rate=9.5, employment_type='Salaried',
    gender='Male', married='No', education='Graduate', property_area='Urban', dependents=0,
)


def document_set(name='Aarav Mehta', pan_name=None, salary=95000, address='Banjara Hills, Hyderabad',
                 cert_text=None):
    pan_name = pan_name or name
    return {
        'aadhaar': ('Aadhaar Card', [f'Name: {name}', 'DOB: 12/05/1992', f'Address: {address}']),
        'pan': ('PAN Card', [f'Name: {pan_name}', 'PAN: ABCDE1234F']),
        'salary_slip': ('Salary Slip', [f'Employee Name: {name}', 'Employer: Example Technologies Pvt Ltd',
                                        f'Gross Monthly Salary: INR {salary}']),
        'bank_statement': ('Bank Statement', [f'Account Holder: {name}', f'Total Credits: INR {salary}']),
        'employment_certificate': ('Employment Certificate',
                                   [cert_text or f'This certifies {name} works at Example Technologies Pvt Ltd']),
        'address_proof': ('Address Proof', [f'Name: {name}', f'Address: {address}']),
    }


class TestVerification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def verify(self, docs, applicant=None, skip=()):
        applicant = applicant or APPLICANT
        results, uploaded = [], []
        for doc_type, (title, lines) in docs.items():
            if doc_type in skip:
                continue
            path = os.path.join(self.tmp, f'{doc_type}.pdf')
            make_pdf(path, title, lines)
            ocr = extract_text(path)
            fields = extract_fields(ocr['text'], doc_type)
            results.append(verify_document(doc_type, fields, applicant, ocr['status']))
            uploaded.append(doc_type)
        return aggregate_verification(results, uploaded)

    def test_all_matching_documents_pass(self):
        v = self.verify(document_set())
        self.assertEqual(v['overall_status'], 'Passed', v['summary'])
        self.assertFalse(v['missing_docs'] or v['mismatched_fields'] or v['ocr_uncertainties'])

    def test_missing_document_fails(self):
        v = self.verify(document_set(), skip=('employment_certificate',))
        self.assertEqual(v['overall_status'], 'Failed')
        self.assertIn('Employment Certificate', v['missing_docs'])

    def test_pan_name_mismatch_detected(self):
        v = self.verify(document_set(pan_name='Rahul Verma'))
        self.assertEqual(v['overall_status'], 'Failed')
        self.assertTrue(any('Name mismatch on PAN' in m for m in v['mismatched_fields']))

    def test_salary_mismatch_detected(self):
        v = self.verify(document_set(salary=40000))
        self.assertEqual(v['overall_status'], 'Failed')
        self.assertTrue(any('Salary discrepancy' in m or 'Income' in m for m in v['mismatched_fields']))

    def test_address_mismatch_detected(self):
        v = self.verify(document_set(address='Connaught Place, New Delhi'))
        self.assertEqual(v['overall_status'], 'Failed')
        self.assertTrue(any('Address mismatch' in m for m in v['mismatched_fields']))

    def test_certificate_wordings_are_read(self):
        for text in ('This certifies Aarav Mehta works at Example Technologies Pvt Ltd',
                     'This is to certify that Aarav Mehta is employed with Example Technologies Pvt Ltd'):
            path = os.path.join(self.tmp, 'cert.pdf')
            make_pdf(path, 'Employment Certificate', [text])
            f = extract_fields(extract_text(path)['text'], 'employment_certificate')
            self.assertEqual(f['name'], 'Aarav Mehta')
            self.assertEqual(f['employer'], 'Example Technologies Pvt Ltd')

    def test_unreadable_fields_are_not_silently_passed(self):
        """A certificate with no readable name/employer must NOT pass verification."""
        v = self.verify(document_set(cert_text='Lorem ipsum dolor sit amet consectetur'))
        self.assertEqual(v['overall_status'], 'Failed')
        self.assertTrue(v['ocr_uncertainties'])

    def test_corrupted_file_is_flagged(self):
        bad = os.path.join(self.tmp, 'bad.pdf')
        with open(bad, 'wb') as fh:
            fh.write(b'not really a pdf')
        ocr = extract_text(bad)
        self.assertNotEqual(ocr['status'], 'success')
        r = verify_document('pan', extract_fields(ocr['text'], 'pan'), APPLICANT, ocr['status'])
        self.assertEqual(r['status'], 'unverified')

    def test_required_documents_count(self):
        self.assertEqual(len(REQUIRED_DOCS), 6)


class TestRulesAndFeatures(unittest.TestCase):
    def test_principal_repayment_is_positive_and_sane(self):
        pr = monthly_principal_repayment(1_000_000, 120)
        self.assertAlmostEqual(pr, 1_000_000 / 120.0, places=2)
        self.assertEqual(monthly_principal_repayment(0, 60), 0.0)
        self.assertIsNone(monthly_principal_repayment(1_000_000, 0))

    def test_strong_profile_is_eligible(self):
        r = evaluate_lending_rules(APPLICANT, 0.9)
        self.assertTrue(r['eligible'], r['reason'])

    def test_weak_profile_is_not_eligible(self):
        weak = dict(APPLICANT, monthly_income=20000, coapplicant_income=0, credit_score=500,
                    existing_loans=4, existing_monthly_emi=12000, loan_amount=2_000_000)
        r = evaluate_lending_rules(weak, 0.05)
        self.assertFalse(r['eligible'])
        self.assertGreaterEqual(len(r['failed_rules']), 3)

    def test_zero_income_does_not_crash(self):
        r = evaluate_lending_rules(dict(APPLICANT, monthly_income=0, coapplicant_income=0), 0.5)
        self.assertFalse(r['eligible'])
        self.assertIsNone(repayment_metrics(0, 0, 100000, 60, 0)['dti'])


@unittest.skipUnless(MODEL_READY, 'train the model first: python ml/train_model.py')
class TestPredictor(unittest.TestCase):
    def setUp(self):
        from ml.predictor import predict
        self.predict = predict

    def test_probability_ordering(self):
        strong = self.predict(dict(APPLICANT, monthly_income=180000, coapplicant_income=60000,
                                   loan_amount=500000, loan_tenure=36, credit_score=820,
                                   existing_loans=0, existing_monthly_emi=0))
        weak = self.predict(dict(APPLICANT, monthly_income=18000, coapplicant_income=0,
                                 loan_amount=2_500_000, loan_tenure=240, credit_score=450,
                                 existing_loans=4, existing_monthly_emi=10000))
        self.assertTrue(strong['available'] and weak['available'])
        self.assertGreaterEqual(strong['percentage_int'], 70)
        self.assertEqual(strong['likelihood_category'], 'High')
        self.assertLessEqual(weak['percentage_int'], 39)
        self.assertEqual(weak['likelihood_category'], 'Low')

    def test_predicts_without_interest_rate(self):
        no_rate = dict(APPLICANT)
        no_rate.pop('interest_rate', None)
        res = self.predict(no_rate)
        self.assertTrue(res['available'])
        self.assertIsNotNone(res['probability'])
        self.assertNotIn('interest_rate', res['feature_vector'])

    def test_missing_existing_emi_returns_unavailable(self):
        missing = self.predict(dict(APPLICANT, existing_loans=2, existing_monthly_emi=None))
        self.assertFalse(missing['available'])
        self.assertIsNone(missing['probability'])
        self.assertEqual(missing['likelihood_category'], 'Prediction Unavailable')

    def test_protected_attributes_do_not_change_prediction(self):
        base = self.predict(APPLICANT)['probability']
        changed = self.predict(dict(APPLICANT, gender='Female', married='Yes',
                                    education='Not Graduate', property_area='Rural'))['probability']
        self.assertEqual(base, changed)

    def test_repayment_capacity_is_a_model_feature(self):
        fv = self.predict(APPLICANT)['feature_vector']
        self.assertIn('dti', fv)
        self.assertIn('lti', fv)
        self.assertNotIn('gender', fv)
        self.assertNotIn('married', fv)

    def test_explanation_is_never_empty(self):
        from ml.explainer import explain
        items = explain(APPLICANT)
        self.assertGreaterEqual(len(items), 8)
        self.assertTrue(all({'feature', 'value', 'impact'} <= set(i) for i in items))
        names = [i['feature'] for i in items]
        self.assertIn('Credit Score (CIBIL)', names)
        self.assertNotIn('Gender', names)
        weak = explain(dict(APPLICANT, credit_score=450, existing_loans=4, loan_amount=3_000_000))
        credit = next(i for i in weak if i['feature'] == 'Credit Score (CIBIL)')
        self.assertLess(credit['impact'], 0)       # a poor credit score must push the result down

    def test_bad_input_does_not_crash(self):
        r = self.predict({'monthly_income': 'abc', 'credit_score': None})
        self.assertIn('available', r)


class TestRiskAndLikelihood(unittest.TestCase):
    def test_likelihood_thresholds(self):
        from ml.risk import format_approval_likelihood as fmt
        self.assertEqual(fmt(0.70)['category'], 'High')
        self.assertEqual(fmt(0.699)['category'], 'High')     # rounds to 70%
        self.assertEqual(fmt(0.69)['category'], 'Medium')
        self.assertEqual(fmt(0.40)['category'], 'Medium')
        self.assertEqual(fmt(0.39)['category'], 'Low')
        self.assertFalse(fmt(None)['available'])

    def test_risk_matches_likelihood_bands(self):
        from ml.risk import get_risk_level as risk
        self.assertEqual(risk(0.85, 'Passed')['level'], 'Low')
        self.assertEqual(risk(0.45, 'Passed')['level'], 'Medium')   # 'Medium' likelihood must not be High risk
        self.assertEqual(risk(0.20, 'Passed')['level'], 'High')

    def test_failed_or_missing_data_is_high_risk(self):
        from ml.risk import get_risk_level as risk
        self.assertEqual(risk(0.95, 'Failed')['level'], 'High')
        self.assertEqual(risk(0.95, None)['level'], 'High')
        self.assertEqual(risk(None, 'Passed')['level'], 'High')


class TestPdfReport(unittest.TestCase):
    def test_manual_review_section_hidden_for_auto_approved(self):
        import reports.pdf_generator as pg
        from pypdf import PdfReader
        pg.REPORTS_DIR = tempfile.mkdtemp()
        ver = dict(overall_status='Passed', summary='ok', missing_docs=[], doc_results=[])
        base = dict(id=1, prediction='Approved', approval_probability=0.9,
                    verification_status='Passed', risk_level='Low')
        auto = pg.generate_report(APPLICANT, dict(base, manual_review_status='Not Required'), ver, [])
        done = pg.generate_report(APPLICANT, dict(base, manual_review_status='Completed',
                                                  reviewer_decision='Approved'), ver, [])
        text = lambda p: ''.join(pg_.extract_text() for pg_ in PdfReader(p).pages)
        self.assertNotIn('Manual Review Summary', text(auto))
        self.assertIn('Manual Review Summary', text(done))
        shutil.rmtree(pg.REPORTS_DIR, ignore_errors=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
