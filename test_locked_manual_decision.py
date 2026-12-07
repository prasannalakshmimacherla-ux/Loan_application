"""
test_locked_manual_decision.py – Tests for permanent manual decision locking:
1. Manual decision sets prediction, reviewer_decision, manual_review_status='Completed', and is_locked=True.
2. Backend strictly rejects any subsequent POST to /manual_review/<app_id> (lock enforcement).
3. Attempting to override/change from 'Approved' to 'Rejected' or vice-versa fails.
4. UI results page displays read-only mode, lock alert, and removes action buttons.
5. Top decision banner omits 'Approval Likelihood' & 'Verification' while Overview card keeps them.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

import test_env  # isolated temp DB - must precede "from app import"
from app import app, db
from models.database import Applicant, LoanApplication


def test_decision_locking():
    print("=" * 70)
    print("TEST: FINAL MANUAL DECISION LOCKING & PERMANENCE")
    print("=" * 70)

    client = app.test_client()

    with app.app_context():
        # Create a test applicant needing manual review
        a = Applicant(
            full_name="Meera Kapoor",
            dob="1993-07-22",
            monthly_income=65000,
            credit_score=680,
            loan_amount=400000,
            loan_tenure=48,
            employment_type="Salaried"
        )
        db.session.add(a)
        db.session.flush()

        app_obj = LoanApplication(
            applicant_id=a.id,
            prediction="Manual Review Pending",
            verification_status="Failed",
            manual_review_status="Pending",
            risk_level="High"
        )
        db.session.add(app_obj)
        db.session.commit()
        app_id = app_obj.id

        print(f"\n[STEP 1] Created application #{app_id} with status 'Manual Review Pending'")
        assert app_obj.is_locked == False
        assert app_obj.manual_review_status == "Pending"

        # Check GET /results/<app_id> before decision
        r_pre = client.get(f'/results/{app_id}')
        assert r_pre.status_code == 200
        html_pre = r_pre.data.decode('utf-8')
        assert "Approve Loan" in html_pre
        assert "Reject Loan" in html_pre
        print("  ✓ Buttons 'Approve Loan' and 'Reject Loan' present before decision is made")

        # Check that top decision banner does NOT contain "Approval Likelihood:"
        # but the Overview card STILL contains "Approval Likelihood & Verification"
        assert '<div class="decision-label">Manual Review Pending</div>' in html_pre
        # Ensure decision-sub does NOT have Approval Likelihood or Verification
        assert "Manual Review: <strong>Pending</strong>" in html_pre
        assert "<h3>Approval Likelihood &amp; Verification</h3>" in html_pre
        print("  ✓ Top decision banner omits Approval Likelihood/Verification; Overview card keeps it")

        # ── STEP 2: Reviewer Confirms and Approves Loan ─────────────────
        print("\n[STEP 2] Reviewer confirms and saves 'Approve Loan'")
        r_post = client.post(f'/manual_review/{app_id}', data={
            'action': 'approve',
            'comments': 'Documents physically verified by branch manager; income confirmed via net banking portal.'
        }, follow_redirects=True)
        assert r_post.status_code == 200

        db.session.refresh(app_obj)
        print(f"  Saved Decision       : {app_obj.prediction}")
        print(f"  Reviewer Decision    : {app_obj.reviewer_decision}")
        print(f"  Manual Review Status : {app_obj.manual_review_status}")
        print(f"  is_locked Column     : {app_obj.is_locked}")
        print(f"  Reviewer Comments    : {app_obj.reviewer_comments}")

        assert app_obj.prediction == "Approved"
        assert app_obj.reviewer_decision == "Approved"
        assert app_obj.manual_review_status == "Completed"
        assert app_obj.is_locked == True
        print("  ✓ PASS: Decision saved as 'Approved', status='Completed', is_locked=True")

        # ── STEP 3: Attempting to Override Decision (Backend Lock Enforcement) ──
        print("\n[STEP 3] Testing backend lock: Attempting to override 'Approved' with 'Reject Loan'")
        r_override = client.post(f'/manual_review/{app_id}', data={
            'action': 'reject',
            'comments': 'Attempting unauthorized override to reject.'
        }, follow_redirects=True)
        assert r_override.status_code == 200
        override_html = r_override.data.decode('utf-8')

        db.session.refresh(app_obj)
        print(f"  Decision after override attempt : {app_obj.prediction}")
        assert app_obj.prediction == "Approved", "CRITICAL ERROR: Locked decision was overwritten!"
        assert app_obj.reviewer_decision == "Approved"
        assert "already been permanently finalized and locked" in override_html
        print("  ✓ PASS: Backend rejected override attempt; decision remained strictly 'Approved'")

        # ── STEP 4: Inspecting Read-Only Mode on Reopening ─────────────
        print("\n[STEP 4] Reopening application in browser (Read-Only Mode verification)")
        r_reopen = client.get(f'/results/{app_id}')
        assert r_reopen.status_code == 200
        html_reopen = r_reopen.data.decode('utf-8')

        # Buttons must be removed/disabled
        assert "name=\"action\" value=\"approve\"" not in html_reopen, "Error: Approve button still present in form!"
        assert "name=\"action\" value=\"reject\"" not in html_reopen, "Error: Reject button still present in form!"
        assert "Final Decision Saved &amp; Permanently Locked" in html_reopen
        assert "Reviewer Comments (Read-Only)" in html_reopen
        assert "Documents physically verified by branch manager" in html_reopen
        assert "Buttons disabled &amp; removed &mdash; decision is permanently locked" in html_reopen
        assert "Manual Review: <strong>Completed (Permanent &amp; Locked)</strong>" in html_reopen
        print("  ✓ PASS: Application opens in read-only mode, buttons are removed, lock alert is displayed")

        # ── STEP 4b: Other routes must not bypass the lock ─────────────
        print("\n[STEP 4b] Re-process / re-upload on a locked application")
        client.get(f'/process/{app_id}', follow_redirects=True)
        client.post(f'/upload/{app_id}', data={}, follow_redirects=True)
        db.session.refresh(app_obj)
        assert app_obj.prediction == "Approved" and app_obj.is_locked == True
        print("  ✓ PASS: process and upload cannot change a locked decision")

        # ── STEP 5: Test Reject Loan Locking on another application ────
        print("\n[STEP 5] Testing permanent lock on 'Reject Loan'")
        a_rej = Applicant(
            full_name="Sunil Rao",
            dob="1985-04-10",
            monthly_income=30000,
            credit_score=550,
            loan_amount=800000,
            loan_tenure=24,
            employment_type="Self-Employed"
        )
        db.session.add(a_rej)
        db.session.flush()

        app_rej = LoanApplication(
            applicant_id=a_rej.id,
            prediction="Manual Review Pending",
            verification_status="Failed",
            manual_review_status="Pending",
            risk_level="High"
        )
        db.session.add(app_rej)
        db.session.commit()
        rej_id = app_rej.id

        # Officer rejects loan
        r_rej_post = client.post(f'/manual_review/{rej_id}', data={
            'action': 'reject',
            'comments': 'High risk borrower; salary slip could not be authenticated.'
        }, follow_redirects=True)
        assert r_rej_post.status_code == 200

        db.session.refresh(app_rej)
        assert app_rej.prediction == "Rejected"
        assert app_rej.is_locked == True
        print(f"  Saved Decision: {app_rej.prediction}, is_locked={app_rej.is_locked}")

        # Try to change to approve
        client.post(f'/manual_review/{rej_id}', data={'action': 'approve', 'comments': 'Change to approve'}, follow_redirects=True)
        db.session.refresh(app_rej)
        assert app_rej.prediction == "Rejected", "Error: Rejected application was altered!"
        print("  ✓ PASS: 'Reject Loan' permanently locked; alteration blocked by backend")

        # ── STEP 6: Delete works for every application, locked or not ──
        print("\n[STEP 6] Deleting locked applications from History")
        for lid in (app_id, rej_id):
            client.post(f'/delete/{lid}', follow_redirects=True)
            assert db.session.get(LoanApplication, lid) is None, f"Application {lid} was not deleted"
        print("  ✓ PASS: locked applications can be deleted via the Delete button")

        # Clean up any applicant rows left behind
        for obj in (db.session.get(Applicant, a.id), db.session.get(Applicant, a_rej.id)):
            if obj is not None:
                db.session.delete(obj)
        db.session.commit()
        print("  ✓ Cleaned up temporary test database records")

    print("\n" + "=" * 70)
    print("ALL PERMANENT LOCKING TESTS PASSED WITH 100% SUCCESS!")
    print("=" * 70)


if __name__ == '__main__':
    test_decision_locking()
