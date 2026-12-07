"""
test_all_scenarios.py – Comprehensive automated test suite for all 5 loan scenarios:
1. Missing mandatory documents -> Incomplete Documents – Pending Review
2. Important document mismatch -> Verification Failed – Manual Review Required
3. OCR failure or uncertain extraction -> Manual Review Required
4. Complete & consistent docs + high ML likelihood -> Eligible for Approval Review
5. Complete & consistent docs + low ML likelihood -> Higher Risk – Manual Review Required
"""

import os
import sys
import tempfile
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')
import test_env  # isolated temp DB - must precede "from app import"
from app import app, db, _run_pipeline
from models.database import Applicant, LoanApplication, Document


def create_pdf(filepath, title, lines):
    """Generate a clean test PDF with text content."""
    doc = SimpleDocTemplate(filepath, pagesize=A4)
    styles = getSampleStyleSheet()
    story = [Paragraph(f"<b>{title}</b>", styles['Heading1']), Spacer(1, 10)]
    for line in lines:
        story.append(Paragraph(line, styles['Normal']))
        story.append(Spacer(1, 5))
    doc.build(story)


def run_tests():
    print("=" * 70)
    print("STARTING COMPREHENSIVE LOAN VERIFICATION & PREDICTION TEST SUITE")
    print("=" * 70)

    client = app.test_client()
    tmp_dir = tempfile.mkdtemp()

    with app.app_context():
        # ─────────────────────────────────────────────────────────────
        # Scenario 1: Missing Mandatory Documents
        # ─────────────────────────────────────────────────────────────
        print("\n[TEST 1] Scenario 1: Missing Mandatory Documents")
        app1_applicant = Applicant(
            full_name="Pooja Sharma",
            dob="1994-06-20",
            gender="Female",
            monthly_income=75000,
            coapplicant_income=0,
            credit_score=760,
            existing_loans=0,
            loan_amount=400000,
            loan_tenure=60,
            employer_name="Infosys Ltd",
            employment_type="Salaried"
        )
        db.session.add(app1_applicant)
        db.session.flush()

        app1 = LoanApplication(applicant_id=app1_applicant.id)
        db.session.add(app1)
        db.session.flush()

        # Upload only 3 of 6 documents (missing Bank Statement, Employment Cert, Address Proof)
        doc1_path = os.path.join(tmp_dir, f"{app1.id}_aadhaar.pdf")
        create_pdf(doc1_path, "Aadhaar Card", ["Name: Pooja Sharma", "DOB: 20/06/1994", "Address: MG Road, Bangalore"])
        doc2_path = os.path.join(tmp_dir, f"{app1.id}_pan.pdf")
        create_pdf(doc2_path, "PAN Card", ["Name: Pooja Sharma", "PAN: ABCPS1234F"])
        doc3_path = os.path.join(tmp_dir, f"{app1.id}_salary.pdf")
        create_pdf(doc3_path, "Salary Slip", ["Employee Name: Pooja Sharma", "Employer: Infosys Ltd", "Gross Monthly Salary: INR 75000"])

        db.session.add(Document(application_id=app1.id, doc_type='aadhaar', file_path=doc1_path))
        db.session.add(Document(application_id=app1.id, doc_type='pan', file_path=doc2_path))
        db.session.add(Document(application_id=app1.id, doc_type='salary_slip', file_path=doc3_path))
        db.session.commit()

        _run_pipeline(app1.id)

        db.session.refresh(app1)
        print(f"  Decision Status      : {app1.prediction}")
        print(f"  Verification Status  : {app1.verification_status}")
        assert app1.prediction == "Incomplete Documents – Pending Review", f"Expected Incomplete Documents – Pending Review, got {app1.prediction}"
        print("  ✓ PASS: Application with missing documents marked 'Incomplete Documents – Pending Review'")

        # ─────────────────────────────────────────────────────────────
        # Scenario 2: Important Document Mismatch
        # ─────────────────────────────────────────────────────────────
        print("\n[TEST 2] Scenario 2: Important Document Mismatches")
        app2_applicant = Applicant(
            full_name="Vikram Verma",
            dob="1990-03-12",
            gender="Male",
            monthly_income=90000,
            coapplicant_income=0,
            credit_score=780,
            existing_loans=0,
            loan_amount=500000,
            loan_tenure=60,
            employer_name="Tata Consultancy Services",
            employment_type="Salaried"
        )
        db.session.add(app2_applicant)
        db.session.flush()

        app2 = LoanApplication(applicant_id=app2_applicant.id)
        db.session.add(app2)
        db.session.flush()

        # Upload all 6, but Salary Slip has a massive income mismatch (INR 25,000 vs 90,000)
        # and PAN has a mismatched name ("Rajesh Kumar")
        p_aadhaar = os.path.join(tmp_dir, f"{app2.id}_aadhaar.pdf")
        create_pdf(p_aadhaar, "Aadhaar Card", ["Name: Vikram Verma", "DOB: 12/03/1990", "Address: Connaught Place, New Delhi"])

        p_pan = os.path.join(tmp_dir, f"{app2.id}_pan.pdf")
        create_pdf(p_pan, "PAN Card", ["Name: Rajesh Kumar", "PAN: ABCDE9999Z"])  # Name mismatch!

        p_sal = os.path.join(tmp_dir, f"{app2.id}_salary.pdf")
        create_pdf(p_sal, "Salary Slip", ["Employee Name: Vikram Verma", "Employer: Tata Consultancy Services", "Gross Monthly Salary: INR 25000"])  # Salary mismatch!

        p_bank = os.path.join(tmp_dir, f"{app2.id}_bank.pdf")
        create_pdf(p_bank, "Bank Statement", ["Account Holder: Vikram Verma", "Bank: HDFC Bank", "Total Credits: INR 25000"])

        p_emp = os.path.join(tmp_dir, f"{app2.id}_emp.pdf")
        create_pdf(p_emp, "Employment Certificate", ["This is to certify that Vikram Verma is employed with Tata Consultancy Services", "Designation: Senior Consultant"])

        p_addr = os.path.join(tmp_dir, f"{app2.id}_addr.pdf")
        create_pdf(p_addr, "Address Proof", ["Name: Vikram Verma", "Address: Connaught Place, New Delhi"])

        for dt, p in [('aadhaar', p_aadhaar), ('pan', p_pan), ('salary_slip', p_sal),
                      ('bank_statement', p_bank), ('employment_certificate', p_emp), ('address_proof', p_addr)]:
            db.session.add(Document(application_id=app2.id, doc_type=dt, file_path=p))
        db.session.commit()

        _run_pipeline(app2.id)

        db.session.refresh(app2)
        print(f"  Decision Status      : {app2.prediction}")
        print(f"  Verification Status  : {app2.verification_status}")
        assert app2.prediction == "Verification Failed – Manual Review Required", f"Expected Verification Failed – Manual Review Required, got {app2.prediction}"
        print("  ✓ PASS: Mismatch properly caught and flagged 'Verification Failed – Manual Review Required'")

        # ─────────────────────────────────────────────────────────────
        # Scenario 3: OCR Failure / Unreadable Document
        # ─────────────────────────────────────────────────────────────
        print("\n[TEST 3] Scenario 3: OCR Failure or Uncertain Extraction")
        app_ocr_applicant = Applicant(
            full_name="Kavita Sharma",
            dob="1995-08-20",
            gender="Female",
            monthly_income=60000,
            credit_score=750,
            existing_loans=0,
            loan_amount=300000,
            loan_tenure=48,
            employer_name="Infosys Limited",
            employment_type="Salaried"
        )
        db.session.add(app_ocr_applicant)
        db.session.flush()

        app_ocr = LoanApplication(applicant_id=app_ocr_applicant.id)
        db.session.add(app_ocr)
        db.session.flush()

        # All 6 docs uploaded, but Salary Slip is a blank/corrupt file (OCR failure)
        p_ocr_aadhaar = os.path.join(tmp_dir, f"{app_ocr.id}_aadhaar.pdf")
        create_pdf(p_ocr_aadhaar, "Aadhaar Card", ["Name: Kavita Sharma", "DOB: 20/08/1995", "Address: MG Road, Bangalore"])
        p_ocr_pan = os.path.join(tmp_dir, f"{app_ocr.id}_pan.pdf")
        create_pdf(p_ocr_pan, "PAN Card", ["Name: Kavita Sharma", "PAN: KSHAR1234F"])
        # Blank / unreadable file for salary slip
        p_ocr_sal = os.path.join(tmp_dir, f"{app_ocr.id}_salary.bin")
        with open(p_ocr_sal, 'wb') as f:
            f.write(b'\x00\x01\x02\x03\x04\x05')
        p_ocr_bank = os.path.join(tmp_dir, f"{app_ocr.id}_bank.pdf")
        create_pdf(p_ocr_bank, "Bank Statement", ["Account Holder: Kavita Sharma", "Total Credits: INR 60000"])
        p_ocr_emp = os.path.join(tmp_dir, f"{app_ocr.id}_emp.pdf")
        create_pdf(p_ocr_emp, "Employment Certificate", ["This certifies Kavita Sharma works at Infosys Limited"])
        p_ocr_addr = os.path.join(tmp_dir, f"{app_ocr.id}_addr.pdf")
        create_pdf(p_ocr_addr, "Address Proof", ["Name: Kavita Sharma", "Address: MG Road, Bangalore"])

        for dt, p in [('aadhaar', p_ocr_aadhaar), ('pan', p_ocr_pan), ('salary_slip', p_ocr_sal),
                      ('bank_statement', p_ocr_bank), ('employment_certificate', p_ocr_emp), ('address_proof', p_ocr_addr)]:
            db.session.add(Document(application_id=app_ocr.id, doc_type=dt, file_path=p))
        db.session.commit()

        _run_pipeline(app_ocr.id)
        db.session.refresh(app_ocr)
        print(f"  Decision Status      : {app_ocr.prediction}")
        print(f"  Verification Status  : {app_ocr.verification_status}")
        assert app_ocr.prediction == "Manual Review Required", f"Expected Manual Review Required, got {app_ocr.prediction}"
        assert app_ocr.verification_status == "Manual Review Required", f"Expected Manual Review Required, got {app_ocr.verification_status}"
        print("  ✓ PASS: OCR unreadable document caught and flagged 'Manual Review Required'")

        # ─────────────────────────────────────────────────────────────
        # Scenario 4: Complete & Consistent Docs + High Likelihood
        # ─────────────────────────────────────────────────────────────
        print("\n[TEST 4] Scenario 4: Complete & Consistent Documents + High ML Likelihood")
        app3_applicant = Applicant(
            full_name="Aarav Mehta",
            dob="1992-05-12",
            gender="Male",
            monthly_income=85000,
            coapplicant_income=15000,
            credit_score=780,
            existing_loans=0,
            loan_amount=400000,
            loan_tenure=60,
            employer_name="Example Technologies Pvt Ltd",
            employment_type="Salaried",
            education="Graduate",
            property_area="Urban"
        )
        db.session.add(app3_applicant)
        db.session.flush()

        app3 = LoanApplication(applicant_id=app3_applicant.id)
        db.session.add(app3)
        db.session.flush()

        # All 6 documents match declared details perfectly
        p3_aadhaar = os.path.join(tmp_dir, f"{app3.id}_aadhaar.pdf")
        create_pdf(p3_aadhaar, "Aadhaar Card", ["Name: Aarav Mehta", "DOB: 12/05/1992", "Address: Banjara Hills, Hyderabad"])

        p3_pan = os.path.join(tmp_dir, f"{app3.id}_pan.pdf")
        create_pdf(p3_pan, "PAN Card", ["Name: Aarav Mehta", "PAN: ABCDE1234F"])

        p3_sal = os.path.join(tmp_dir, f"{app3.id}_salary.pdf")
        create_pdf(p3_sal, "Salary Slip", ["Employee Name: Aarav Mehta", "Employer: Example Technologies Pvt Ltd", "Gross Monthly Salary: INR 85000", "Net Monthly Salary: INR 75000"])

        p3_bank = os.path.join(tmp_dir, f"{app3.id}_bank.pdf")
        create_pdf(p3_bank, "Bank Statement", ["Account Holder: Aarav Mehta", "Bank: Example National Bank", "Total Credits: INR 85000"])

        p3_emp = os.path.join(tmp_dir, f"{app3.id}_emp.pdf")
        create_pdf(p3_emp, "Employment Certificate", ["This is to certify that Aarav Mehta is employed with Example Technologies Pvt Ltd", "Designation: Lead Software Engineer"])

        p3_addr = os.path.join(tmp_dir, f"{app3.id}_addr.pdf")
        create_pdf(p3_addr, "Address Proof", ["Name: Aarav Mehta", "Address: Banjara Hills, Hyderabad", "City: Hyderabad"])

        for dt, p in [('aadhaar', p3_aadhaar), ('pan', p3_pan), ('salary_slip', p3_sal),
                      ('bank_statement', p3_bank), ('employment_certificate', p3_emp), ('address_proof', p3_addr)]:
            db.session.add(Document(application_id=app3.id, doc_type=dt, file_path=p))
        db.session.commit()

        _run_pipeline(app3.id)

        db.session.refresh(app3)
        print(f"  Decision Status      : {app3.prediction}")
        print(f"  Verification Status  : {app3.verification_status}")
        print(f"  Approval Probability : {app3.approval_probability:.1%}")
        print(f"  Risk Level           : {app3.risk_level}")
        assert app3.prediction == "Eligible for Approval Review", f"Expected Eligible for Approval Review, got {app3.prediction}"
        assert app3.verification_status == "Passed", f"Expected Passed, got {app3.verification_status}"
        print("  ✓ PASS: Eligible application marked 'Eligible for Approval Review'")

        # ─────────────────────────────────────────────────────────────
        # Scenario 4: Complete & Consistent Docs + Low Likelihood (High Risk)
        # ─────────────────────────────────────────────────────────────
        print("\n[TEST 4] Scenario 4: Complete & Consistent Docs + Low ML Likelihood (High Risk)")
        app4_applicant = Applicant(
            full_name="Deepak Joshi",
            dob="1988-11-05",
            gender="Male",
            monthly_income=20000,
            coapplicant_income=0,
            credit_score=520,  # Poor credit score
            existing_loans=3,   # Heavy debt
            loan_amount=2500000,  # Requesting 25 Lakhs on 20k salary (excessive DTI)
            loan_tenure=36,
            employer_name="Local Retail Store",
            employment_type="Salaried",
            education="Not Graduate",
            property_area="Rural"
        )
        db.session.add(app4_applicant)
        db.session.flush()

        app4 = LoanApplication(applicant_id=app4_applicant.id)
        db.session.add(app4)
        db.session.flush()

        # All 6 documents match declared details
        p4_aadhaar = os.path.join(tmp_dir, f"{app4.id}_aadhaar.pdf")
        create_pdf(p4_aadhaar, "Aadhaar Card", ["Name: Deepak Joshi", "DOB: 05/11/1988", "Address: Main Market, Meerut"])

        p4_pan = os.path.join(tmp_dir, f"{app4.id}_pan.pdf")
        create_pdf(p4_pan, "PAN Card", ["Name: Deepak Joshi", "PAN: DJOSH1234F"])

        p4_sal = os.path.join(tmp_dir, f"{app4.id}_salary.pdf")
        create_pdf(p4_sal, "Salary Slip", ["Employee Name: Deepak Joshi", "Employer: Local Retail Store", "Gross Monthly Salary: INR 20000"])

        p4_bank = os.path.join(tmp_dir, f"{app4.id}_bank.pdf")
        create_pdf(p4_bank, "Bank Statement", ["Account Holder: Deepak Joshi", "Bank: State Bank", "Total Credits: INR 20000"])

        p4_emp = os.path.join(tmp_dir, f"{app4.id}_emp.pdf")
        create_pdf(p4_emp, "Employment Certificate", ["This is to certify that Deepak Joshi is employed with Local Retail Store", "Designation: Store Assistant"])

        p4_addr = os.path.join(tmp_dir, f"{app4.id}_addr.pdf")
        create_pdf(p4_addr, "Address Proof", ["Name: Deepak Joshi", "Address: Main Market, Meerut"])

        for dt, p in [('aadhaar', p4_aadhaar), ('pan', p4_pan), ('salary_slip', p4_sal),
                      ('bank_statement', p4_bank), ('employment_certificate', p4_emp), ('address_proof', p4_addr)]:
            db.session.add(Document(application_id=app4.id, doc_type=dt, file_path=p))
        db.session.commit()

        _run_pipeline(app4.id)

        db.session.refresh(app4)
        print(f"  Decision Status      : {app4.prediction}")
        print(f"  Verification Status  : {app4.verification_status}")
        print(f"  Approval Probability : {app4.approval_probability:.1%}")
        print(f"  Risk Level           : {app4.risk_level}")
        assert app4.prediction == "Higher Risk – Manual Review Required", f"Expected Higher Risk – Manual Review Required, got {app4.prediction}"
        assert app4.risk_level == "High", f"Expected High Risk, got {app4.risk_level}"
        print("  ✓ PASS: High debt / poor credit applicant flagged 'Higher Risk – Manual Review Required'")

        # ─────────────────────────────────────────────────────────────
        # Scenario 6: Web UI & Refresh Consistency Test
        # ─────────────────────────────────────────────────────────────
        print("\n[TEST 6] Testing Web Rendering & Refresh Consistency")
        for app_obj in [app1, app2, app_ocr, app3, app4]:
            r1 = client.get(f'/results/{app_obj.id}')
            r2 = client.get(f'/results/{app_obj.id}')  # refresh
            assert r1.status_code == 200
            assert r2.status_code == 200
            assert app_obj.prediction in r1.data.decode('utf-8')
            assert app_obj.prediction in r2.data.decode('utf-8')
            print(f"  ✓ App #{app_obj.id}: Status consistent on refresh: '{app_obj.prediction}'")

        # Test History Page
        r_hist = client.get('/history')
        assert r_hist.status_code == 200
        html_hist = r_hist.data.decode('utf-8')
        assert 'Eligible for Approval Review' in html_hist
        assert 'Incomplete Documents – Pending Review' in html_hist
        assert 'Verification Failed – Manual Review Required' in html_hist
        assert 'Manual Review Required' in html_hist
        assert 'Higher Risk – Manual Review Required' in html_hist
        print("  ✓ PASS: History page lists all application statuses with proper badges")

        # Test PDF Report Download
        r_pdf = client.get(f'/download/{app3.id}')
        assert r_pdf.status_code == 200
        assert r_pdf.content_type == 'application/pdf'
        print(f"  ✓ PASS: PDF report generated successfully for App #{app3.id} ({len(r_pdf.data)} bytes)")

    print("\n" + "=" * 70)
    print("ALL TEST SCENARIOS PASSED WITH 100% SUCCESS!")
    print("=" * 70)


if __name__ == '__main__':
    run_tests()
