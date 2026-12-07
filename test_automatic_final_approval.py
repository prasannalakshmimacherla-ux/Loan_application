"""
test_automatic_final_approval.py – Validates Part 1, Part 2, and Part 3:
  1. Complete and consistent documents with eligible financial details -> automatically Approved & locked,
     with Manual Review tab, buttons, cards, status messages, and PDF Manual Review section completely removed.
  2. Missing documents -> Action Required and unlocked, editable to reach Approved.
  3. Incorrect applicant details -> Verification Failed and unlocked, editable via /edit/<id> to reach Approved.
  4. OCR failure -> Action Required and unlocked.
  5. Financial eligibility failure -> Not Approved and unlocked.
  6. ML prediction error / unavailable -> Action Required and unlocked, Prediction Unavailable displayed with reason.
  7. Different financial profiles show appropriately calibrated High (70-100%), Medium (40-69%), and Low (0-39%) ML probabilities.
"""

import os
import sys
import unittest
from unittest.mock import patch
from bs4 import BeautifulSoup
from pypdf import PdfReader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import test_env  # isolated temp DB - must precede "from app import"
import app as app_module
from app import app, db, Applicant, LoanApplication, Document, _run_pipeline
from ml.predictor import predict


def create_sample_pdf(filepath: str, lines: list):
    """Create a valid searchable PDF containing the given text lines."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    body = "BT\n/F1 12 Tf\n72 720 Td\n"
    for line in lines:
        escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        body += f"({escaped}) Tj\n0 -20 Td\n"
    body += "ET\n"
    stream_bytes = body.encode("latin1")
    pdf = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> /Contents 4 0 R >>\nendobj\n"
        b"4 0 obj\n<< /Length " + str(len(stream_bytes)).encode("ascii") + b" >>\nstream\n"
        + stream_bytes
        + b"\nendstream\nendobj\nxref\n0 5\n0000000000 65535 f \n"
          b"0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n0000000262 00000 n \n"
          b"trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n360\n%%EOF\n"
    )
    with open(filepath, "wb") as f:
        f.write(pdf)


def create_corrupted_pdf(filepath: str):
    """Create an unreadable corrupted PDF file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "wb") as f:
        f.write(b"%PDF-1.4 CORRUPTED UNREADABLE BYTES")


def make_applicant_and_app(**overrides):
    defaults = dict(
        full_name="Rohan Kulkarni",
        dob="1991-08-20",
        gender="Male",
        phone="+91 9811122233",
        email="rohan@example.com",
        address="Plot 18, Indiranagar, Bangalore 560038",
        married="Yes",
        dependents=1,
        employment_type="Salaried",
        employer_name="Wipro Technologies",
        education="Graduate",
        property_area="Urban",
        monthly_income=110000,
        coapplicant_income=20000,
        credit_score=790,
        existing_loans=0,
        existing_monthly_emi=0,
        loan_amount=500000,
        loan_tenure=48,
        loan_purpose="Home",
    )
    defaults.update(overrides)
    applicant = Applicant(**defaults)
    db.session.add(applicant)
    db.session.flush()
    loan_app = LoanApplication(applicant_id=applicant.id)
    db.session.add(loan_app)
    db.session.commit()
    return applicant, loan_app


def attach_matching_docs(loan_app, applicant, skip_types=None, overrides=None, corrupted_types=None):
    skip_types = set(skip_types or [])
    overrides = overrides or {}
    corrupted_types = set(corrupted_types or [])

    default_docs = {
        "aadhaar": [
            "UIDAI Government of India",
            f"Name: {applicant.full_name}",
            "DOB: 20/08/1991",
            f"Address: {applicant.address}",
        ],
        "pan": [
            "INCOME TAX DEPARTMENT",
            f"Name: {applicant.full_name}",
            "PAN Number: ABCDE1234F",
            "DOB: 20/08/1991",
        ],
        "salary_slip": [
            "MONTHLY SALARY SLIP",
            f"Employee Name: {applicant.full_name}",
            f"Employer: {applicant.employer_name}",
            f"Gross Monthly Salary: Rs {int(applicant.monthly_income):,}",
        ],
        "bank_statement": [
            "HDFC BANK STATEMENT",
            f"Account Holder: {applicant.full_name}",
            f"Salary Credits: Rs {int(applicant.monthly_income):,}",
        ],
        "employment_certificate": [
            "EMPLOYMENT CERTIFICATE",
            f"This is to certify that {applicant.full_name} is employed at {applicant.employer_name}.",
        ],
        "address_proof": [
            "PROOF OF RESIDENCE",
            f"Customer Name: {applicant.full_name}",
            f"Address: {applicant.address}",
        ],
    }

    app_dir = os.path.join(app.config["UPLOAD_FOLDER"], str(loan_app.id))
    for dt, lines in default_docs.items():
        if dt in skip_types:
            continue
        fpath = os.path.join(app_dir, f"{dt}.pdf")
        if dt in corrupted_types:
            create_corrupted_pdf(fpath)
        else:
            create_sample_pdf(fpath, overrides.get(dt, lines))
        db.session.add(Document(application_id=loan_app.id, doc_type=dt, file_path=fpath))
    db.session.commit()


class TestAutomaticFinalApproval(unittest.TestCase):

    def setUp(self):
        self.client = app.test_client()
        self.ctx = app.app_context()
        self.ctx.push()

    def tearDown(self):
        self.ctx.pop()

    def test_01_complete_matching_eligible_approved_without_manual_review_ui(self):
        """Complete 6 docs, OCR ok, match, eligible, ML ok -> Approved & locked, NO Manual Review UI anywhere."""
        appl, loan_app = make_applicant_and_app()
        attach_matching_docs(loan_app, appl)

        _run_pipeline(loan_app.id)
        db.session.refresh(loan_app)

        self.assertEqual(loan_app.prediction, "Approved")
        self.assertEqual(loan_app.verification_status, "Passed")
        self.assertEqual(loan_app.manual_review_status, "Not Required")
        self.assertTrue(loan_app.is_locked)
        self.assertNotIn("manual review", (loan_app.decision_reason or "").lower())

        # Results page: NO Manual Review tab, card, buttons, or status text
        r_res = self.client.get(f"/results/{loan_app.id}")
        self.assertEqual(r_res.status_code, 200)
        res_html = r_res.data.decode("utf-8")
        soup = BeautifulSoup(res_html, "html.parser")

        self.assertIsNone(soup.find(id="tab-btn-manual-review"))
        self.assertIsNone(soup.find(id="tab-manual-review"))
        self.assertNotIn("Approve Loan", res_html)
        self.assertNotIn("Reject Loan", res_html)

        banner = soup.find(class_="decision-banner").get_text(" ", strip=True)
        overview = soup.find(id="tab-overview").get_text(" ", strip=True)
        applicant_tab = soup.find(id="tab-applicant").get_text(" ", strip=True)

        self.assertIn("Approved", banner)
        self.assertIn("Application Status: Approved", banner)
        self.assertNotIn("Manual Review", banner)

        self.assertIn("Passed", overview)
        self.assertIn("Satisfied", overview)
        self.assertIn("Approved", overview)
        self.assertNotIn("Manual Review", overview)

        self.assertIn("Approved", applicant_tab)
        self.assertIn("Passed", applicant_tab)
        self.assertIn("Permanent & Locked", applicant_tab)
        self.assertNotIn("Manual Review", applicant_tab)

        # Dashboard & History show Approved and NO Manual Review messages for this auto-approved app
        r_dash = self.client.get("/")
        dash_text = BeautifulSoup(r_dash.data.decode("utf-8"), "html.parser").get_text(" ", strip=True)
        self.assertIn("Rohan Kulkarni", dash_text)
        self.assertIn("Approved", dash_text)
        self.assertNotIn("Manual Review Not Required", dash_text)

        r_hist = self.client.get("/history")
        hist_text = BeautifulSoup(r_hist.data.decode("utf-8"), "html.parser").get_text(" ", strip=True)
        self.assertIn("Rohan Kulkarni", hist_text)
        self.assertIn("Approved", hist_text)
        self.assertNotIn("Manual Review Not Required", hist_text)

        # PDF report has Final Decision: Approved, Application Status: Approved, Verification Status: Passed, ZERO Manual Review section
        r_pdf = self.client.get(f"/download/{loan_app.id}")
        self.assertEqual(r_pdf.status_code, 200)
        pdf_path = os.path.join(app.config["UPLOAD_FOLDER"], f"tmp_report_{loan_app.id}.pdf")
        with open(pdf_path, "wb") as f:
            f.write(r_pdf.data)
        r_pdf.close()
        pdf_text = "".join(p.extract_text() or "" for p in PdfReader(pdf_path).pages)
        os.remove(pdf_path)
        self.assertIn("Approved", pdf_text)
        self.assertNotIn("Manual Review", pdf_text)

        # Locked app cannot be edited or overridden
        r_edit = self.client.get(f"/edit/{loan_app.id}", follow_redirects=False)
        self.assertEqual(r_edit.status_code, 302)
        self.client.post(f"/manual_review/{loan_app.id}", data={"action": "reject", "comments": "x"}, follow_redirects=True)
        db.session.refresh(loan_app)
        self.assertEqual(loan_app.prediction, "Approved")
        self.assertTrue(loan_app.is_locked)

        print(f"\n[TEST 1 PASS] Auto-Approved #{loan_app.id}: Final Decision={loan_app.prediction}, Locked={loan_app.is_locked}, ZERO Manual Review UI.")

    def test_02_missing_documents_action_required_and_unlocked(self):
        """Missing documents -> Action Required, Failed verification, unlocked & editable."""
        appl, loan_app = make_applicant_and_app(full_name="Meera Nair")
        attach_matching_docs(loan_app, appl, skip_types={"employment_certificate", "address_proof"})

        _run_pipeline(loan_app.id)
        db.session.refresh(loan_app)

        self.assertEqual(loan_app.prediction, "Action Required")
        self.assertEqual(loan_app.verification_status, "Failed")
        self.assertFalse(loan_app.is_locked)
        self.assertIn("Mandatory documents missing", loan_app.decision_reason)

        r_res = self.client.get(f"/results/{loan_app.id}")
        self.assertEqual(r_res.status_code, 200)
        html = r_res.data.decode("utf-8")
        self.assertIn("Action Required", html)
        self.assertIn("Edit Application Details", html)
        self.assertIn("Upload / Update Documents", html)

        # Editable: upload missing 2 docs -> becomes Approved & locked
        attach_matching_docs(loan_app, appl, skip_types={"aadhaar", "pan", "salary_slip", "bank_statement"})
        _run_pipeline(loan_app.id)
        db.session.refresh(loan_app)
        self.assertEqual(loan_app.prediction, "Approved")
        self.assertTrue(loan_app.is_locked)
        print(f"\n[TEST 2 PASS] Missing docs -> Action Required (unlocked) -> uploaded remaining -> Approved (locked).")

    def test_03_incorrect_details_verification_failed_and_editable(self):
        """Incorrect applicant details (mismatch) -> Verification Failed, unlocked, editable to resolve."""
        appl, loan_app = make_applicant_and_app(full_name="Siddharth IncorrectName", monthly_income=90000)
        # Docs all say "Siddharth Rao"
        real_holder = Applicant(
            full_name="Siddharth Rao",
            employer_name=appl.employer_name,
            monthly_income=appl.monthly_income,
            address=appl.address,
        )
        attach_matching_docs(loan_app, real_holder)
        _run_pipeline(loan_app.id)
        db.session.refresh(loan_app)

        self.assertEqual(loan_app.prediction, "Verification Failed")
        self.assertEqual(loan_app.verification_status, "Failed")
        self.assertFalse(loan_app.is_locked)

        # Top banner must be soft yellow/amber (decision-warning) with heading "Manual Review Pending",
        # Reason below heading, and Risk Category badge on the right (never red "Verification Failed" banner)
        r_ver_fail = self.client.get(f"/results/{loan_app.id}")
        self.assertEqual(r_ver_fail.status_code, 200)
        soup_vf = BeautifulSoup(r_ver_fail.data.decode("utf-8"), "html.parser")
        banner_vf = soup_vf.find(class_="decision-banner")
        self.assertIn("decision-warning", banner_vf.get("class", []))
        self.assertNotIn("decision-rejected", banner_vf.get("class", []))
        self.assertEqual(banner_vf.find(class_="decision-label").get_text(strip=True), "Manual Review Pending")
        self.assertIn("Reason:", banner_vf.get_text(" ", strip=True))
        self.assertIn("Risk Category:", banner_vf.find(class_="risk-pill").get_text(" ", strip=True))

        # Applicant edits their name via /edit/<id> and re-runs verification
        r_edit = self.client.post(f"/edit/{loan_app.id}", data={
            "full_name": "Siddharth Rao",
            "dob": appl.dob,
            "gender": appl.gender,
            "married": appl.married,
            "dependents": str(appl.dependents),
            "phone": appl.phone,
            "email": appl.email,
            "address": appl.address,
            "employment_type": appl.employment_type,
            "employer_name": appl.employer_name,
            "education": appl.education,
            "property_area": appl.property_area,
            "monthly_income": str(int(appl.monthly_income)),
            "coapplicant_income": str(int(appl.coapplicant_income)),
            "credit_score": str(appl.credit_score),
            "existing_loans": str(appl.existing_loans),
            "existing_monthly_emi": str(int(appl.existing_monthly_emi)),
            "loan_amount": str(int(appl.loan_amount)),
            "loan_tenure": str(appl.loan_tenure),
            "loan_purpose": appl.loan_purpose,
        }, follow_redirects=False)
        self.assertEqual(r_edit.status_code, 302)

        _run_pipeline(loan_app.id)
        db.session.refresh(loan_app)
        self.assertEqual(loan_app.prediction, "Approved")
        self.assertEqual(loan_app.verification_status, "Passed")
        self.assertTrue(loan_app.is_locked)
        print(f"\n[TEST 3 PASS] Mismatch -> Verification Failed (unlocked) -> fixed via /edit/<id> -> Approved (locked).")

    def test_04_ocr_failure_action_required_and_unlocked(self):
        """OCR extraction failure -> Action Required and unlocked."""
        appl, loan_app = make_applicant_and_app(full_name="Kavya Iyer")
        attach_matching_docs(loan_app, appl, corrupted_types={"salary_slip"})

        _run_pipeline(loan_app.id)
        db.session.refresh(loan_app)

        self.assertEqual(loan_app.prediction, "Action Required")
        self.assertEqual(loan_app.verification_status, "Failed")
        self.assertFalse(loan_app.is_locked)
        print(f"\n[TEST 4 PASS] OCR failure -> Decision={loan_app.prediction}, Ver={loan_app.verification_status}, Locked={loan_app.is_locked}")

    def test_05_financial_eligibility_failure_not_approved_and_unlocked(self):
        """Failed underwriting eligibility -> Not Approved and unlocked."""
        appl, loan_app = make_applicant_and_app(
            full_name="Deepak Verma",
            monthly_income=25000,
            coapplicant_income=0,
            credit_score=500,
            existing_loans=3,
            existing_monthly_emi=10000,
            loan_amount=1500000,
            loan_tenure=24,
        )
        attach_matching_docs(loan_app, appl)

        _run_pipeline(loan_app.id)
        db.session.refresh(loan_app)

        self.assertEqual(loan_app.verification_status, "Passed")
        self.assertEqual(loan_app.prediction, "Not Approved")
        self.assertFalse(loan_app.is_locked)
        self.assertIn("eligibility criteria not satisfied", loan_app.decision_reason.lower())
        print(f"\n[TEST 5 PASS] Failed eligibility -> Ver={loan_app.verification_status}, Decision={loan_app.prediction}, Locked={loan_app.is_locked}")

    def test_06_ml_error_and_stale_incomplete_guard(self):
        """ML error/unavailable -> Action Required, Prediction Unavailable, never invents percentage."""
        appl, loan_app = make_applicant_and_app(full_name="Anjali Deshmukh")
        attach_matching_docs(loan_app, appl)

        with patch.object(app_module, "predict", side_effect=RuntimeError("Model artifact corrupted")):
            _run_pipeline(loan_app.id)

        db.session.refresh(loan_app)
        self.assertEqual(loan_app.verification_status, "Passed")
        self.assertIsNone(loan_app.approval_probability)
        self.assertEqual(loan_app.prediction, "Action Required")
        self.assertFalse(loan_app.is_locked)
        self.assertIn("Model artifact corrupted", loan_app.decision_reason)

        # Even if a legacy row stored a stale probability while existing_monthly_emi is missing,
        # results() must display Prediction Unavailable instead of stale High %.
        appl2, loan_app2 = make_applicant_and_app(
            full_name="Legacy Missing EMI",
            existing_loans=2,
            existing_monthly_emi=None,
        )
        loan_app2.approval_probability = 0.91
        loan_app2.prediction = "Action Required"
        db.session.commit()

        r_res = self.client.get(f"/results/{loan_app2.id}")
        self.assertEqual(r_res.status_code, 200)
        text = BeautifulSoup(r_res.data.decode("utf-8"), "html.parser").get_text(" ", strip=True)
        self.assertIn("Prediction Unavailable", text)
        self.assertNotIn("91%", text)
        print(f"\n[TEST 6 PASS] ML error -> Action Required; stale incomplete row -> Prediction Unavailable.")

    def test_07_varied_calibrated_probabilities_across_profiles(self):
        """Diverse financial profiles yield appropriately calibrated High / Medium / Low probabilities."""
        strong = predict(dict(
            monthly_income=130000, coapplicant_income=20000,
            credit_score=800, existing_loans=0, existing_monthly_emi=0,
            loan_amount=500000, loan_tenure=48,
        ))
        medium = predict(dict(
            monthly_income=50000, coapplicant_income=0,
            credit_score=680, existing_loans=1, existing_monthly_emi=6000,
            loan_amount=600000, loan_tenure=60,
        ))
        weak = predict(dict(
            monthly_income=25000, coapplicant_income=0,
            credit_score=540, existing_loans=2, existing_monthly_emi=9000,
            loan_amount=800000, loan_tenure=36,
        ))
        self.assertEqual(strong["likelihood_category"], "High")
        self.assertGreaterEqual(strong["percentage_int"], 70)
        self.assertEqual(medium["likelihood_category"], "Medium")
        self.assertTrue(40 <= medium["percentage_int"] <= 69)
        self.assertEqual(weak["likelihood_category"], "Low")
        self.assertLessEqual(weak["percentage_int"], 39)
        self.assertGreater(strong["probability"], medium["probability"])
        self.assertGreater(medium["probability"], weak["probability"])
        print(
            f"\n[TEST 7 PASS] Calibrated likelihood spread: "
            f"Strong={strong['likelihood_display']}, Medium={medium['likelihood_display']}, Weak={weak['likelihood_display']}"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
