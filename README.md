# AI-Based Loan Document Verification & Approval Prediction Assistant

## 1. Setup (Windows)
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
Install Tesseract OCR (https://github.com/UB-Mannheim/tesseract/wiki). If it is not on PATH:
`set TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe`

## 2. Train the model (REQUIRED once, and after any change in ml/features.py)
```
python ml/train_model.py
```

## 3. Settings (works in cmd AND PowerShell)
Copy `.env.example` to `.env` and edit it:
```
SECRET_KEY=change-this-to-a-long-random-text
REVIEWER_PASSWORD=choose-a-password
REVIEWER_SESSION_MINUTES=0
```
The **login page appears first when the website is opened**. After that you stay signed in (History, Apply,
Results... never ask again) until you click **Logout** in the top bar or close the browser.
(Optional: a number such as 30 also signs you out after 30 idle minutes; 0 = never.) If you do not create a `.env` file, the demo password `loan@123` is used.
Leave `REVIEWER_PASSWORD=` empty to switch the login off.

## 4. Run
```
python app.py        (open http://127.0.0.1:5000)
```
The first lines printed must say `[INFO] Reviewer login ENABLED`. Then open the address: the login page shows first.

## 5. Tests
```
python test_core_logic.py                    (fast: OCR, verification, rules, model, PDF)
python test_locked_manual_decision.py
python test_decision_logic_scenarios.py
python test_updated_requirements.py
python test_approval_likelihood_card.py
```
`test_all_scenarios.py` is an old test that uses obsolete decision labels; it is kept only for reference.

## Decision logic
* All 6 documents present + verified + eligible  -> preliminary **Approved** (no manual review)
* Missing / mismatched / unreadable documents, or not eligible -> **Manual Review Pending**
* Reviewer approves or rejects with comments -> decision is **permanently locked**
* The system never rejects on its own. It is a decision-support tool.

## Model
Trained on synthetic data. Inputs: income, co-applicant income, credit score, existing loans,
loan amount, tenure, dependents, employment type, debt-to-income and loan-to-income.
Gender, marital status, education and property area are collected but NOT used.
