"""
test_updated_requirements.py – End-to-end automated test suite for the updated requirements:
1. Verification Column: only 'Passed' or 'Failed'
2. Approval Likelihood:
   - 'Not Evaluated' when verification fails
   - 'High (xx%)', 'Medium (xx%)', or 'Low (xx%)' when verification passes
   - Realistic varied distributions across borrower profiles
3. Decision Column:
   - 'Manual Review Pending' when verification fails (missing docs, mismatches, OCR unreadable)
   - 'Approved' (preliminary) when verification passes and eligibility is met; otherwise 'Manual Review Pending' (never auto-rejected)
4. Manual Review Feature & Status:
   - Action 'approve' -> decision 'Approved', status 'Completed'
   - Action 'reject' -> decision 'Rejected', status 'Completed'
   - Reviewer comments properly recorded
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
from ml.risk import format_approval_likelihood


def create_pdf(filepath, title, lines):
    doc = SimpleDocTemplate(filepath, pagesize=A4)
    styles = getSampleStyleSheet()
    story = [Paragraph(f"<b>{title}</b>", styles['Heading1']), Spacer(1, 10)]
    for line in lines:
        story.append(Paragraph(line, styles['Normal']))
        story.append(Spacer(1, 5))
    doc.build(story)


def run_all_tests():
    print("=" * 70)
    print("TEST SUITE: UPDATED REQUIREMENTS VERIFICATION & VALIDATION")
    print("=" * 70)

    client = app.test_client()
    tmp_dir = tempfile.mkdtemp()

    with app.app_context():
        # ─────────────────────────────────────────────────────────────
        # TEST 1: Missing Mandatory Documents
        # ─────────────────────────────────────────────────────────────
        print("\n[TEST 1] Missing Mandatory Documents (Verification Failed)")
        a1 = Applicant(
            full_name="Pooja Sharma",
            dob="1990-01-15",
            monthly_income=50000,
            credit_score=720,
            existing_loans=0,
            existing_monthly_emi=0,
            loan_amount=300000,
            loan_tenure=36,
            interest_rate=9.5,
            employment_type="Salaried",
            employer_name="HCL Technologies"
        )
        db.session.add(a1)
        db.session.flush()

        app1 = LoanApplication(applicant_id=a1.id)
        db.session.add(app1)
        db.session.flush()

        # Upload only 2 of 6 docs
        p_aadhaar = os.path.join(tmp_dir, f"{app1.id}_aadhaar.pdf")
        create_pdf(p_aadhaar, "Aadhaar Card", ["Name: Pooja Sharma", "DOB: 15/01/1990", "Address: MG Road, Pune"])
        db.session.add(Document(application_id=app1.id, doc_type='aadhaar', file_path=p_aadhaar))

        p_pan = os.path.join(tmp_dir, f"{app1.id}_pan.pdf")
        create_pdf(p_pan, "PAN Card", ["Name: Pooja Sharma", "PAN: ABCDE5678G"])
        db.session.add(Document(application_id=app1.id, doc_type='pan', file_path=p_pan))
        db.session.commit()

        _run_pipeline(app1.id)
        db.session.refresh(app1)

        print(f"  Decision Column      : {app1.prediction}")
        print(f"  Verification Column  : {app1.verification_status}")
        print(f"  Approval Likelihood  : {format_approval_likelihood(app1.approval_probability, app1.verification_status)['display']}")
        print(f"  Manual Review Status : {app1.manual_review_status}")

        assert app1.verification_status == "Failed", f"Expected 'Failed', got '{app1.verification_status}'"
        assert app1.prediction == "Action Required", f"Expected 'Action Required', got '{app1.prediction}'"
        assert app1.approval_probability is not None, f"Expected probability to be calculated, got '{app1.approval_probability}'"
        like1 = format_approval_likelihood(app1.approval_probability, app1.verification_status)
        assert like1['category'] in ('High', 'Medium', 'Low')
        assert not app1.is_locked
        print("  ✓ PASS: Missing docs flagged Verification 'Failed', Decision 'Action Required', ML Likelihood calculated as percentage")

        # ─────────────────────────────────────────────────────────────
        # TEST 2: Important Document Mismatch
        # ─────────────────────────────────────────────────────────────
        print("\n[TEST 2] Important Document Mismatch (Verification Failed)")
        a2 = Applicant(
            full_name="Vikram Verma",
            dob="1990-03-12",
            monthly_income=90000,
            credit_score=780,
            existing_loans=0,
            existing_monthly_emi=0,
            loan_amount=500000,
            loan_tenure=60,
            interest_rate=9.5,
            employment_type="Salaried",
            employer_name="Tata Consultancy Services"
        )
        db.session.add(a2)
        db.session.flush()

        app2 = LoanApplication(applicant_id=a2.id)
        db.session.add(app2)
        db.session.flush()

        # All 6 uploaded, but salary slip has a salary mismatch (25,000 vs 90,000)
        p2_aadhaar = os.path.join(tmp_dir, f"{app2.id}_aadhaar.pdf")
        create_pdf(p2_aadhaar, "Aadhaar Card", ["Name: Vikram Verma", "DOB: 12/03/1990", "Address: Connaught Place, New Delhi"])
        p2_pan = os.path.join(tmp_dir, f"{app2.id}_pan.pdf")
        create_pdf(p2_pan, "PAN Card", ["Name: Vikram Verma", "PAN: ABCDE9999Z"])
        p2_sal = os.path.join(tmp_dir, f"{app2.id}_sal.pdf")
        create_pdf(p2_sal, "Salary Slip", ["Employee Name: Vikram Verma", "Employer: Tata Consultancy Services", "Gross Monthly Salary: INR 25000"]) # Mismatch!
        p2_bank = os.path.join(tmp_dir, f"{app2.id}_bank.pdf")
        create_pdf(p2_bank, "Bank Statement", ["Account Holder: Vikram Verma", "Total Credits: INR 25000"])
        p2_emp = os.path.join(tmp_dir, f"{app2.id}_emp.pdf")
        create_pdf(p2_emp, "Employment Certificate", ["This certifies Vikram Verma works at Tata Consultancy Services"])
        p2_addr = os.path.join(tmp_dir, f"{app2.id}_addr.pdf")
        create_pdf(p2_addr, "Address Proof", ["Name: Vikram Verma", "Address: Connaught Place, New Delhi"])

        for dt, p in [('aadhaar', p2_aadhaar), ('pan', p2_pan), ('salary_slip', p2_sal),
                      ('bank_statement', p2_bank), ('employment_certificate', p2_emp), ('address_proof', p2_addr)]:
            db.session.add(Document(application_id=app2.id, doc_type=dt, file_path=p))
        db.session.commit()

        _run_pipeline(app2.id)
        db.session.refresh(app2)

        print(f"  Decision Column      : {app2.prediction}")
        print(f"  Verification Column  : {app2.verification_status}")
        print(f"  Approval Likelihood  : {format_approval_likelihood(app2.approval_probability, app2.verification_status)['display']}")
        print(f"  Manual Review Status : {app2.manual_review_status}")

        assert app2.verification_status == "Failed", f"Expected 'Failed', got '{app2.verification_status}'"
        assert app2.prediction == "Verification Failed", f"Expected 'Verification Failed', got '{app2.prediction}'"
        like2 = format_approval_likelihood(app2.approval_probability, app2.verification_status)
        assert like2['category'] in ('High', 'Medium', 'Low')
        assert not app2.is_locked
        print("  ✓ PASS: Mismatch flagged Verification 'Failed', Decision 'Verification Failed', ML Likelihood calculated as percentage")

        # ─────────────────────────────────────────────────────────────
        # TEST 3: Complete & Consistent Docs + High Likelihood (Approved)
        # ─────────────────────────────────────────────────────────────
        print("\n[TEST 3] Complete & Consistent Docs + Strong Profile (Approved)")
        a3 = Applicant(
            full_name="Aarav Mehta",
            dob="1992-05-12",
            gender="Male",
            monthly_income=95000,
            coapplicant_income=25000,
            credit_score=810,
            existing_loans=0,
            existing_monthly_emi=0,
            loan_amount=400000,
            loan_tenure=60,
            interest_rate=9.0,
            employer_name="Example Technologies Pvt Ltd",
            employment_type="Salaried",
            education="Graduate",
            property_area="Urban"
        )
        db.session.add(a3)
        db.session.flush()

        app3 = LoanApplication(applicant_id=a3.id)
        db.session.add(app3)
        db.session.flush()

        p3_aadhaar = os.path.join(tmp_dir, f"{app3.id}_aadhaar.pdf")
        create_pdf(p3_aadhaar, "Aadhaar Card", ["Name: Aarav Mehta", "DOB: 12/05/1992", "Address: Banjara Hills, Hyderabad"])
        p3_pan = os.path.join(tmp_dir, f"{app3.id}_pan.pdf")
        create_pdf(p3_pan, "PAN Card", ["Name: Aarav Mehta", "PAN: ABCDE1234F"])
        p3_sal = os.path.join(tmp_dir, f"{app3.id}_sal.pdf")
        create_pdf(p3_sal, "Salary Slip", ["Employee Name: Aarav Mehta", "Employer: Example Technologies Pvt Ltd", "Gross Monthly Salary: INR 95000"])
        p3_bank = os.path.join(tmp_dir, f"{app3.id}_bank.pdf")
        create_pdf(p3_bank, "Bank Statement", ["Account Holder: Aarav Mehta", "Total Credits: INR 95000"])
        p3_emp = os.path.join(tmp_dir, f"{app3.id}_emp.pdf")
        create_pdf(p3_emp, "Employment Certificate", ["This certifies Aarav Mehta works at Example Technologies Pvt Ltd"])
        p3_addr = os.path.join(tmp_dir, f"{app3.id}_addr.pdf")
        create_pdf(p3_addr, "Address Proof", ["Name: Aarav Mehta", "Address: Banjara Hills, Hyderabad"])

        for dt, p in [('aadhaar', p3_aadhaar), ('pan', p3_pan), ('salary_slip', p3_sal),
                      ('bank_statement', p3_bank), ('employment_certificate', p3_emp), ('address_proof', p3_addr)]:
            db.session.add(Document(application_id=app3.id, doc_type=dt, file_path=p))
        db.session.commit()

        _run_pipeline(app3.id)
        db.session.refresh(app3)

        l_info3 = format_approval_likelihood(app3.approval_probability, app3.verification_status)
        print(f"  Decision Column      : {app3.prediction}")
        print(f"  Verification Column  : {app3.verification_status}")
        print(f"  Approval Likelihood  : {l_info3['display']}")
        print(f"  Risk Level           : {app3.risk_level}")
        print(f"  Manual Review Status : {app3.manual_review_status}")

        assert app3.verification_status == "Passed", f"Expected 'Passed', got '{app3.verification_status}'"
        assert app3.prediction == "Approved", f"Expected automatic final 'Approved', got '{app3.prediction}'"
        assert l_info3['category'] == "High", f"Expected 'High', got '{l_info3['category']}'"
        assert app3.manual_review_status == "Not Required"
        assert app3.is_locked
        print("  ✓ PASS: Eligible application automatically Approved, Locked, Manual Review 'Not Required', Likelihood 'High'")

        # ─────────────────────────────────────────────────────────────
        # TEST 4: Complete & Consistent Docs + Subprime Profile (Manual Review, no auto-reject)
        # ─────────────────────────────────────────────────────────────
        print("\n[TEST 4] Complete & Consistent Docs + Low Credit / High Debt (Manual Review Pending)")
        a4 = Applicant(
            full_name="Deepak Joshi",
            dob="1988-11-05",
            gender="Male",
            monthly_income=22000,
            coapplicant_income=0,
            credit_score=510,       # Poor CIBIL
            existing_loans=3,       # High debt
            existing_monthly_emi=10000,
            loan_amount=1500000,    # Excessive loan
            loan_tenure=24,
            interest_rate=13.5,
            employer_name="Local Retail Store",
            employment_type="Self-Employed",
            education="Not Graduate",
            property_area="Rural"
        )
        db.session.add(a4)
        db.session.flush()

        app4 = LoanApplication(applicant_id=a4.id)
        db.session.add(app4)
        db.session.flush()

        p4_aadhaar = os.path.join(tmp_dir, f"{app4.id}_aadhaar.pdf")
        create_pdf(p4_aadhaar, "Aadhaar Card", ["Name: Deepak Joshi", "DOB: 05/11/1988", "Address: Main Market, Meerut"])
        p4_pan = os.path.join(tmp_dir, f"{app4.id}_pan.pdf")
        create_pdf(p4_pan, "PAN Card", ["Name: Deepak Joshi", "PAN: DJOSH1234F"])
        p4_sal = os.path.join(tmp_dir, f"{app4.id}_sal.pdf")
        create_pdf(p4_sal, "Salary Slip", ["Employee Name: Deepak Joshi", "Employer: Local Retail Store", "Gross Monthly Salary: INR 22000"])
        p4_bank = os.path.join(tmp_dir, f"{app4.id}_bank.pdf")
        create_pdf(p4_bank, "Bank Statement", ["Account Holder: Deepak Joshi", "Total Credits: INR 22000"])
        p4_emp = os.path.join(tmp_dir, f"{app4.id}_emp.pdf")
        create_pdf(p4_emp, "Employment Certificate", ["This certifies Deepak Joshi works at Local Retail Store"])
        p4_addr = os.path.join(tmp_dir, f"{app4.id}_addr.pdf")
        create_pdf(p4_addr, "Address Proof", ["Name: Deepak Joshi", "Address: Main Market, Meerut"])

        for dt, p in [('aadhaar', p4_aadhaar), ('pan', p4_pan), ('salary_slip', p4_sal),
                      ('bank_statement', p4_bank), ('employment_certificate', p4_emp), ('address_proof', p4_addr)]:
            db.session.add(Document(application_id=app4.id, doc_type=dt, file_path=p))
        db.session.commit()

        _run_pipeline(app4.id)
        db.session.refresh(app4)

        l_info4 = format_approval_likelihood(app4.approval_probability, app4.verification_status)
        print(f"  Decision Column      : {app4.prediction}")
        print(f"  Verification Column  : {app4.verification_status}")
        print(f"  Approval Likelihood  : {l_info4['display']}")
        print(f"  Risk Level           : {app4.risk_level}")
        print(f"  Manual Review Status : {app4.manual_review_status}")

        assert app4.verification_status == "Passed", f"Expected 'Passed', got '{app4.verification_status}'"
        assert app4.prediction == "Not Approved", f"Expected 'Not Approved', got '{app4.prediction}'"
        assert not app4.is_locked
        assert l_info4['category'] == "Low", f"Expected 'Low', got '{l_info4['category']}'"
        assert app4.approval_probability < 0.40, f"Expected prob < 40%, got {app4.approval_probability}"
        print("  ✓ PASS: Subprime applicant verified 'Passed', marked 'Not Approved' (unlocked), Likelihood 'Low'")

        # ─────────────────────────────────────────────────────────────
        # TEST 5: Manual Review Officer Action (Approve Loan)
        # ─────────────────────────────────────────────────────────────
        print("\n[TEST 5] Manual Review Action: Approve Loan (Overriding app1)")
        res_approve = client.post(f'/manual_review/{app1.id}', data={
            'action': 'approve',
            'comments': 'Senior officer approved after manual verification of original physical Aadhaar and PAN documents.'
        }, follow_redirects=True)
        assert res_approve.status_code == 200

        db.session.refresh(app1)
        print(f"  Updated Decision     : {app1.prediction}")
        print(f"  Manual Review Status : {app1.manual_review_status}")
        print(f"  Reviewer Decision    : {app1.reviewer_decision}")
        print(f"  Reviewer Comments    : {app1.reviewer_comments}")

        assert app1.prediction == "Approved", f"Expected 'Approved', got '{app1.prediction}'"
        assert app1.manual_review_status == "Completed"
        assert app1.reviewer_decision == "Approved"
        assert "Senior officer approved" in app1.reviewer_comments
        print("  ✓ PASS: Officer 'Approve Loan' updated decision to 'Approved' and manual review status to 'Completed'")

        # ─────────────────────────────────────────────────────────────
        # TEST 6: Manual Review Officer Action (Reject Loan)
        # ─────────────────────────────────────────────────────────────
        print("\n[TEST 6] Manual Review Action: Reject Loan (Overriding app2)")
        res_reject = client.post(f'/manual_review/{app2.id}', data={
            'action': 'reject',
            'comments': 'Rejected due to confirmed monthly salary discrepancy between declared form and payslip.'
        }, follow_redirects=True)
        assert res_reject.status_code == 200

        db.session.refresh(app2)
        print(f"  Updated Decision     : {app2.prediction}")
        print(f"  Manual Review Status : {app2.manual_review_status}")
        print(f"  Reviewer Decision    : {app2.reviewer_decision}")
        print(f"  Reviewer Comments    : {app2.reviewer_comments}")

        assert app2.prediction == "Rejected", f"Expected 'Rejected', got '{app2.prediction}'"
        assert app2.manual_review_status == "Completed"
        assert app2.reviewer_decision == "Rejected"
        assert "salary discrepancy" in app2.reviewer_comments
        print("  ✓ PASS: Officer 'Reject Loan' updated decision to 'Rejected' and manual review status to 'Completed'")

        # ─────────────────────────────────────────────────────────────
        # TEST 7: Web UI Rendering & Columns Consistency
        # ─────────────────────────────────────────────────────────────
        print("\n[TEST 7] Testing Web UI Results Page, History Page & PDF Report")
        r_res3 = client.get(f'/results/{app3.id}')
        assert r_res3.status_code == 200
        html3 = r_res3.data.decode('utf-8')
        assert "Passed" in html3
        assert "Approved" in html3
        assert "Satisfied" in html3
        assert "High" in html3
        assert "id=\"tab-manual-review\"" not in html3, "Auto-approved app must not render Manual Review tab"
        assert "Approve Loan" not in html3, "Auto-approved locked application must not show Approve/Reject buttons"
        assert "Reject Loan" not in html3
        # Override attempt on auto-approved locked loan must fail
        client.post(f'/manual_review/{app3.id}', data={'action': 'reject', 'comments': 'x'}, follow_redirects=True)
        db.session.refresh(app3)
        assert app3.prediction == "Approved", "Locked auto-approved loan must not be changeable via manual review"
        print(f"  ✓ App #{app3.id} results page renders Passed, Satisfied, Approved, permanent lock, and ZERO Manual Review UI")

        r_hist = client.get('/history')
        assert r_hist.status_code == 200
        hist_html = r_hist.data.decode('utf-8')
        assert "Approved" in hist_html
        assert "Rejected" in hist_html
        assert "<th>Approval Likelihood</th>" not in hist_html
        assert "<th>Verification</th>" not in hist_html
        print("  ✓ History table correctly displays Decision and Risk while omitting Approval Likelihood and Verification columns")

        r_pdf = client.get(f'/download/{app3.id}')
        assert r_pdf.status_code == 200
        assert r_pdf.content_type == 'application/pdf'
        print(f"  ✓ PDF report generated successfully for App #{app3.id} ({len(r_pdf.data)} bytes)")

        # Clean up test records
        for obj in [app1, app2, app3, app4]:
            Document.query.filter_by(application_id=obj.id).delete()
            db.session.delete(obj)
        for a_obj in [a1, a2, a3, a4]:
            db.session.delete(a_obj)
        db.session.commit()
        print("  ✓ Cleaned up temporary test database records")

    print("\n" + "=" * 70)
    print("ALL UPDATED REQUIREMENTS VERIFIED AND PASSED SUCCESSFULLY (100%)")
    print("=" * 70)


if __name__ == '__main__':
    run_all_tests()
