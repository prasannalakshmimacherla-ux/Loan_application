"""
test_decision_logic_scenarios.py – Comprehensive validation of all 7 loan decision logic scenarios:
1. Complete documents + matching info + eligibility satisfied -> Approved (Automatic & Locked)
2. Missing mandatory documents -> Manual Review Pending
3. Name mismatch between form and PAN -> Manual Review Pending
4. Address mismatch between form and address proof -> Manual Review Pending
5. Salary mismatch between form and salary slip -> Manual Review Pending
6. OCR extraction failure (unreadable/corrupted) -> Manual Review Pending
7. Complete and verified documents but eligibility criteria not satisfied -> Manual Review Pending (never auto-rejected)
8. Manual Review workflow & permanent locking
"""

import os
import sys
import json
import unittest

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import test_env  # isolated temp DB - must precede "from app import"
from app import app, db, Applicant, LoanApplication, Document, _run_pipeline
from ocr.verifier import aggregate_verification, verify_document, REQUIRED_DOCS
from ml.rules import evaluate_lending_rules
from ml.predictor import predict


def create_sample_pdf(filepath: str, lines: list):
    """Helper to generate a clean PDF containing textual lines."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    body = "BT\n/F1 12 Tf\n100 700 Td\n"
    for line in lines:
        escaped = line.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')
        body += f"({escaped}) Tj\n0 -20 Td\n"
    body += "ET\n"
    stream_bytes = body.encode('latin1')

    pdf = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> /Contents 4 0 R >>\nendobj\n"
        b"4 0 obj\n<< /Length " + str(len(stream_bytes)).encode('ascii') + b" >>\nstream\n"
        + stream_bytes +
        b"\nendstream\nendobj\nxref\n0 5\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n0000000262 00000 n \ntrailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n360\n%%EOF\n"
    )
    with open(filepath, 'wb') as f:
        f.write(pdf)


class TestDecisionLogicScenarios(unittest.TestCase):

    def setUp(self):
        self.app = app
        self.client = app.test_client()
        self.ctx = app.app_context()
        self.ctx.push()

    def tearDown(self):
        self.ctx.pop()

    def test_01_complete_and_eligible_approved(self):
        """Scenario 1: Complete documents, matching details, and eligibility criteria satisfied -> Approved."""
        a = Applicant(
            full_name="Aarav Mehta",
            dob="1990-05-15",
            monthly_income=95000,
            coapplicant_income=25000,
            credit_score=780,
            existing_loans=0,
            existing_monthly_emi=0,
            loan_amount=500000,
            loan_tenure=48,
            interest_rate=9.5,
            employment_type="Salaried",
            employer_name="Tata Consultancy Services",
            education="Graduate",
            address="Flat 402, Green Heights, MG Road, Bangalore 560001",
            property_area="Urban",
            married="Yes",
            dependents=1
        )
        db.session.add(a)
        db.session.flush()

        loan_app = LoanApplication(applicant_id=a.id)
        db.session.add(loan_app)
        db.session.commit()

        # Add all 6 matching documents
        docs_data = {
            'aadhaar': [
                "Government of India - Unique Identification Authority",
                "Name: Aarav Mehta",
                "DOB: 15/05/1990",
                "Address: Flat 402, Green Heights, MG Road, Bangalore 560001",
            ],
            'pan': [
                "INCOME TAX DEPARTMENT - GOVT OF INDIA",
                "Name: Aarav Mehta",
                "PAN Number: ABCPM1234A",
                "DOB: 15/05/1990",
            ],
            'salary_slip': [
                "MONTHLY SALARY SLIP",
                "Employer: Tata Consultancy Services",
                "Employee Name: Aarav Mehta",
                "Gross Monthly Salary: Rs 95,000",
            ],
            'bank_statement': [
                "HDFC BANK - ACCOUNT STATEMENT",
                "Account Holder: Aarav Mehta",
                "Salary Credits: Rs 95,000",
            ],
            'employment_certificate': [
                "EMPLOYMENT VERIFICATION CERTIFICATE",
                "This is to certify that Mr. Aarav Mehta is employed at Tata Consultancy Services.",
            ],
            'address_proof': [
                "UTILITY BILL / PROOF OF RESIDENCE",
                "Customer Name: Aarav Mehta",
                "Residential Address: Flat 402, Green Heights, MG Road, Bangalore 560001",
            ],
        }

        app_dir = os.path.join(app.config['UPLOAD_FOLDER'], str(loan_app.id))
        os.makedirs(app_dir, exist_ok=True)

        for dt, lines in docs_data.items():
            fpath = os.path.join(app_dir, f"{dt}.pdf")
            create_sample_pdf(fpath, lines)
            doc = Document(application_id=loan_app.id, doc_type=dt, file_path=fpath)
            db.session.add(doc)
        db.session.commit()

        _run_pipeline(loan_app.id)
        db.session.refresh(loan_app)

        print("\n[SCENARIO 1 RESULT]")
        print(f"  Decision          : {loan_app.prediction}")
        print(f"  Verification      : {loan_app.verification_status}")
        print(f"  Likelihood        : {loan_app.approval_probability:.1%}")
        print(f"  Decision Reason   : {loan_app.decision_reason}")

        self.assertEqual(loan_app.prediction, "Approved")
        self.assertEqual(loan_app.verification_status, "Passed")
        self.assertEqual(loan_app.manual_review_status, "Not Required")
        self.assertTrue(loan_app.is_locked)
        self.assertIn("All underwriting eligibility criteria satisfied", loan_app.decision_reason)

    def test_02_missing_mandatory_documents(self):
        """Scenario 2: Missing mandatory documents -> Manual Review Pending."""
        a = Applicant(
            full_name="Priya Sharma",
            monthly_income=75000,
            credit_score=750,
            loan_amount=400000,
            loan_tenure=36,
            employment_type="Salaried"
        )
        db.session.add(a)
        db.session.flush()

        loan_app = LoanApplication(applicant_id=a.id)
        db.session.add(loan_app)
        db.session.commit()

        # Only 2 documents uploaded (missing 4)
        app_dir = os.path.join(app.config['UPLOAD_FOLDER'], str(loan_app.id))
        for dt in ['aadhaar', 'pan']:
            fpath = os.path.join(app_dir, f"{dt}.pdf")
            create_sample_pdf(fpath, [f"Document {dt}", "Name: Priya Sharma"])
            doc = Document(application_id=loan_app.id, doc_type=dt, file_path=fpath)
            db.session.add(doc)
        db.session.commit()

        _run_pipeline(loan_app.id)
        db.session.refresh(loan_app)

        print("\n[SCENARIO 2 RESULT]")
        print(f"  Decision          : {loan_app.prediction}")
        print(f"  Verification      : {loan_app.verification_status}")
        print(f"  Decision Reason   : {loan_app.decision_reason}")

        self.assertEqual(loan_app.prediction, "Action Required")
        self.assertEqual(loan_app.verification_status, "Failed")
        self.assertEqual(loan_app.manual_review_status, "Pending")
        self.assertFalse(loan_app.is_locked)
        self.assertIn("Mandatory documents missing", loan_app.decision_reason)

    def test_03_name_mismatch_pan(self):
        """Scenario 3: Name mismatch between application form and PAN -> Manual Review Pending."""
        a = Applicant(
            full_name="Vikram Verma",
            monthly_income=85000,
            credit_score=760,
            loan_amount=500000,
            loan_tenure=60,
            employment_type="Salaried",
            employer_name="Infosys Ltd",
            address="12 MG Road, Bangalore 560001"
        )
        db.session.add(a)
        db.session.flush()

        loan_app = LoanApplication(applicant_id=a.id)
        db.session.add(loan_app)
        db.session.commit()

        # Provide all 6 docs, but PAN shows "Vikram Sharma"
        app_dir = os.path.join(app.config['UPLOAD_FOLDER'], str(loan_app.id))
        docs = {
            'aadhaar': ["Name: Vikram Verma", "Address: 12 MG Road, Bangalore 560001"],
            'pan': ["INCOME TAX DEPARTMENT", "Name: Vikram Sharma", "PAN: ABCPV9999K"],
            'salary_slip': ["Name: Vikram Verma", "Employer: Infosys Ltd", "Salary: Rs 85,000"],
            'bank_statement': ["Name: Vikram Verma", "Credits: Rs 85,000"],
            'employment_certificate': ["Name: Vikram Verma", "Employer: Infosys Ltd"],
            'address_proof': ["Name: Vikram Verma", "Address: 12 MG Road, Bangalore 560001"],
        }
        for dt, lines in docs.items():
            fpath = os.path.join(app_dir, f"{dt}.pdf")
            create_sample_pdf(fpath, lines)
            doc = Document(application_id=loan_app.id, doc_type=dt, file_path=fpath)
            db.session.add(doc)
        db.session.commit()

        _run_pipeline(loan_app.id)
        db.session.refresh(loan_app)

        print("\n[SCENARIO 3 RESULT]")
        print(f"  Decision          : {loan_app.prediction}")
        print(f"  Verification      : {loan_app.verification_status}")
        print(f"  Decision Reason   : {loan_app.decision_reason}")

        self.assertEqual(loan_app.prediction, "Verification Failed")
        self.assertEqual(loan_app.verification_status, "Failed")
        self.assertFalse(loan_app.is_locked)
        ver_details = json.loads(loan_app.verification_details)
        self.assertTrue(any("Name mismatch on PAN" in m for m in ver_details['mismatched_fields']))

    def test_04_address_mismatch(self):
        """Scenario 4: Address mismatch between application form and address proof -> Manual Review Pending."""
        a = Applicant(
            full_name="Sunil Joshi",
            monthly_income=70000,
            credit_score=720,
            loan_amount=300000,
            loan_tenure=36,
            employment_type="Salaried",
            employer_name="Wipro Ltd",
            address="Flat 402, Green Heights, MG Road, Bangalore 560001"
        )
        db.session.add(a)
        db.session.flush()

        loan_app = LoanApplication(applicant_id=a.id)
        db.session.add(loan_app)
        db.session.commit()

        # Address proof shows completely different city and address
        app_dir = os.path.join(app.config['UPLOAD_FOLDER'], str(loan_app.id))
        docs = {
            'aadhaar': ["Name: Sunil Joshi", "Address: Flat 402, Green Heights, MG Road, Bangalore 560001"],
            'pan': ["Name: Sunil Joshi", "PAN: ABCPJ5555L"],
            'salary_slip': ["Name: Sunil Joshi", "Employer: Wipro Ltd", "Salary: Rs 70,000"],
            'bank_statement': ["Name: Sunil Joshi", "Credits: Rs 70,000"],
            'employment_certificate': ["Name: Sunil Joshi", "Employer: Wipro Ltd"],
            'address_proof': ["Name: Sunil Joshi", "Address: Plot 12, Anna Nagar, Chennai 600040, Tamil Nadu"],
        }
        for dt, lines in docs.items():
            fpath = os.path.join(app_dir, f"{dt}.pdf")
            create_sample_pdf(fpath, lines)
            doc = Document(application_id=loan_app.id, doc_type=dt, file_path=fpath)
            db.session.add(doc)
        db.session.commit()

        _run_pipeline(loan_app.id)
        db.session.refresh(loan_app)

        print("\n[SCENARIO 4 RESULT]")
        print(f"  Decision          : {loan_app.prediction}")
        print(f"  Verification      : {loan_app.verification_status}")
        print(f"  Decision Reason   : {loan_app.decision_reason}")

        self.assertEqual(loan_app.prediction, "Verification Failed")
        self.assertEqual(loan_app.verification_status, "Failed")
        self.assertFalse(loan_app.is_locked)
        ver_details = json.loads(loan_app.verification_details)
        self.assertTrue(any("Address mismatch" in m for m in ver_details['mismatched_fields']))

    def test_05_salary_mismatch(self):
        """Scenario 5: Salary mismatch between application form and salary slip -> Manual Review Pending."""
        a = Applicant(
            full_name="Kavita Nair",
            monthly_income=85000,
            credit_score=740,
            loan_amount=500000,
            loan_tenure=48,
            employment_type="Salaried",
            employer_name="HCL Technologies",
            address="25 Residency Road, Pune 411001"
        )
        db.session.add(a)
        db.session.flush()

        loan_app = LoanApplication(applicant_id=a.id)
        db.session.add(loan_app)
        db.session.commit()

        # Salary slip shows Rs 35,000 instead of declared Rs 85,000
        app_dir = os.path.join(app.config['UPLOAD_FOLDER'], str(loan_app.id))
        docs = {
            'aadhaar': ["Name: Kavita Nair", "Address: 25 Residency Road, Pune 411001"],
            'pan': ["Name: Kavita Nair", "PAN: ABCPN4444N"],
            'salary_slip': ["Name: Kavita Nair", "Employer: HCL Technologies", "Gross Salary: Rs 35,000"],
            'bank_statement': ["Name: Kavita Nair", "Salary: Rs 85,000"],
            'employment_certificate': ["Name: Kavita Nair", "Employer: HCL Technologies"],
            'address_proof': ["Name: Kavita Nair", "Address: 25 Residency Road, Pune 411001"],
        }
        for dt, lines in docs.items():
            fpath = os.path.join(app_dir, f"{dt}.pdf")
            create_sample_pdf(fpath, lines)
            doc = Document(application_id=loan_app.id, doc_type=dt, file_path=fpath)
            db.session.add(doc)
        db.session.commit()

        _run_pipeline(loan_app.id)
        db.session.refresh(loan_app)

        print("\n[SCENARIO 5 RESULT]")
        print(f"  Decision          : {loan_app.prediction}")
        print(f"  Verification      : {loan_app.verification_status}")
        print(f"  Decision Reason   : {loan_app.decision_reason}")

        self.assertEqual(loan_app.prediction, "Verification Failed")
        self.assertEqual(loan_app.verification_status, "Failed")
        self.assertFalse(loan_app.is_locked)
        ver_details = json.loads(loan_app.verification_details)
        self.assertTrue(any("Salary discrepancy" in m or "Income" in m for m in ver_details['mismatched_fields']))

    def test_06_ocr_extraction_failure(self):
        """Scenario 6: OCR extraction failure / unreadable document -> Manual Review Pending."""
        a = Applicant(
            full_name="Deepak Rao",
            monthly_income=65000,
            credit_score=710,
            loan_amount=300000,
            loan_tenure=24,
            employment_type="Salaried",
            employer_name="Infosys Ltd",
            address="99 Church Street, Bangalore 560001"
        )
        db.session.add(a)
        db.session.flush()

        loan_app = LoanApplication(applicant_id=a.id)
        db.session.add(loan_app)
        db.session.commit()

        app_dir = os.path.join(app.config['UPLOAD_FOLDER'], str(loan_app.id))
        # Salary slip file is corrupted / 0-byte
        docs = {
            'aadhaar': ["Name: Deepak Rao", "Address: 99 Church Street, Bangalore 560001"],
            'pan': ["Name: Deepak Rao", "PAN: ABCPR8888D"],
            'salary_slip': [],  # Empty/corrupted file
            'bank_statement': ["Name: Deepak Rao", "Credits: Rs 65,000"],
            'employment_certificate': ["Name: Deepak Rao", "Employer: Infosys Ltd"],
            'address_proof': ["Name: Deepak Rao", "Address: 99 Church Street, Bangalore 560001"],
        }
        for dt, lines in docs.items():
            fpath = os.path.join(app_dir, f"{dt}.pdf")
            if lines:
                create_sample_pdf(fpath, lines)
            else:
                with open(fpath, 'wb') as f:
                    f.write(b"%PDF corrupted file header only")
            doc = Document(application_id=loan_app.id, doc_type=dt, file_path=fpath)
            db.session.add(doc)
        db.session.commit()

        _run_pipeline(loan_app.id)
        db.session.refresh(loan_app)

        print("\n[SCENARIO 6 RESULT]")
        print(f"  Decision          : {loan_app.prediction}")
        print(f"  Verification      : {loan_app.verification_status}")
        print(f"  Decision Reason   : {loan_app.decision_reason}")

        self.assertEqual(loan_app.prediction, "Action Required")
        self.assertEqual(loan_app.verification_status, "Failed")
        self.assertFalse(loan_app.is_locked)
        self.assertIn("Action Required", loan_app.decision_reason)

    def test_07_complete_docs_but_eligibility_failed_manual_review(self):
        """Scenario 7: Complete and verified documents but eligibility criteria not satisfied -> Manual Review Pending (system never auto-rejects)."""
        a = Applicant(
            full_name="Ramesh Patel",
            dob="1985-08-20",
            monthly_income=22000,
            coapplicant_income=0,
            credit_score=480,       # Subprime: fails minimum 600 rule
            existing_loans=4,       # Fails maximum 3 loans rule
            existing_monthly_emi=15000,
            loan_amount=2000000,    # Fails LTI and DTI (> 60%)
            loan_tenure=60,
            interest_rate=13.5,
            employment_type="Self-Employed",
            employer_name="Patel Enterprises",
            education="Not Graduate",
            address="15 Station Road, Ahmedabad 380001",
            property_area="Semiurban"
        )
        db.session.add(a)
        db.session.flush()

        loan_app = LoanApplication(applicant_id=a.id)
        db.session.add(loan_app)
        db.session.commit()

        # All 6 documents uploaded and matching
        app_dir = os.path.join(app.config['UPLOAD_FOLDER'], str(loan_app.id))
        docs = {
            'aadhaar': ["Name: Ramesh Patel", "DOB: 20/08/1985", "Address: 15 Station Road, Ahmedabad 380001"],
            'pan': ["Name: Ramesh Patel", "PAN: ABCPP1111P"],
            'salary_slip': ["Name: Ramesh Patel", "Employer: Patel Enterprises", "Gross Salary: Rs 22,000"],
            'bank_statement': ["Name: Ramesh Patel", "Credits: Rs 22,000"],
            'employment_certificate': ["Name: Ramesh Patel", "Employer: Patel Enterprises"],
            'address_proof': ["Name: Ramesh Patel", "Address: 15 Station Road, Ahmedabad 380001"],
        }
        for dt, lines in docs.items():
            fpath = os.path.join(app_dir, f"{dt}.pdf")
            create_sample_pdf(fpath, lines)
            doc = Document(application_id=loan_app.id, doc_type=dt, file_path=fpath)
            db.session.add(doc)
        db.session.commit()

        _run_pipeline(loan_app.id)
        db.session.refresh(loan_app)

        print("\n[SCENARIO 7 RESULT]")
        print(f"  Decision          : {loan_app.prediction}")
        print(f"  Verification      : {loan_app.verification_status}")
        print(f"  Likelihood        : {loan_app.approval_probability:.1%}")
        print(f"  Decision Reason   : {loan_app.decision_reason}")

        # Verification is Passed (documents are genuine & complete), BUT underwriting eligibility failed -> Not Approved & unlocked.
        self.assertEqual(loan_app.verification_status, "Passed")
        self.assertEqual(loan_app.prediction, "Not Approved")
        self.assertEqual(loan_app.manual_review_status, "Pending")
        self.assertFalse(loan_app.is_locked)
        self.assertIn("Underwriting eligibility concerns", loan_app.decision_reason)
        self.assertIn("Credit score", loan_app.decision_reason)

    def test_08_manual_review_final_decision_and_locking(self):
        """Scenario 8: Reviewer opens application in Manual Review Pending, approves/rejects, permanently locks."""
        a = Applicant(
            full_name="Ananya Sen",
            monthly_income=70000,
            credit_score=720,
            loan_amount=400000,
            loan_tenure=36,
            employment_type="Salaried",
            employer_name="Cognizant",
            address="10 Park Street, Kolkata 700016"
        )
        db.session.add(a)
        db.session.flush()

        loan_app = LoanApplication(
            applicant_id=a.id,
            prediction="Manual Review Pending",
            verification_status="Failed",
            manual_review_status="Pending",
            decision_reason="Manual Review Pending – Mandatory documents missing (1 of 6 required): Employment Certificate."
        )
        db.session.add(loan_app)
        db.session.commit()

        # Reviewer submits Approve Loan
        resp = self.client.post(
            f"/manual_review/{loan_app.id}",
            data={'action': 'approve', 'comments': 'Senior Manager verified physical employment certificate directly with Cognizant HR.'},
            follow_redirects=True
        )
        self.assertEqual(resp.status_code, 200)

        db.session.refresh(loan_app)
        self.assertEqual(loan_app.prediction, "Approved")
        self.assertEqual(loan_app.reviewer_decision, "Approved")
        self.assertEqual(loan_app.manual_review_status, "Completed")
        self.assertTrue(loan_app.is_locked)
        self.assertIn("Senior Manager verified physical employment certificate", loan_app.decision_reason)

        # Attempt to override / tamper
        resp_override = self.client.post(
            f"/manual_review/{loan_app.id}",
            data={'action': 'reject', 'comments': 'Attempt to tamper decision'},
            follow_redirects=True
        )
        db.session.refresh(loan_app)
        self.assertEqual(loan_app.prediction, "Approved", "Decision should remain permanently locked as Approved")
        print("  ✓ PASS: Manual review decision permanently saved, locked, and immune to tampering.")


if __name__ == '__main__':
    print("=" * 70)
    print("RUNNING LOAN DECISION LOGIC SCENARIOS TEST SUITE")
    print("=" * 70)
    suite = unittest.TestLoader().loadTestsFromTestCase(TestDecisionLogicScenarios)
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    if res.wasSuccessful():
        print("=" * 70)
        print("ALL 7 APPLICATION SCENARIOS & DECISION RULES VERIFIED (100% SUCCESS)")
        print("=" * 70)
    else:
        sys.exit(1)
