"""
patch_results.py - hides every Manual Review element for auto-approved loans.

Usage (from the project folder):   python patch_results.py
It edits templates/results.html in place and saves a backup as results.html.bak.
Safe to run twice (it detects an already patched file).
"""
import os
import re
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(BASE_DIR, 'templates', 'results.html')

COND = "{% if m_stat != 'Not Required' %}"
END = "{% endif %}"

if not os.path.exists(PATH):
    sys.exit(f'Not found: {PATH}')

with open(PATH, encoding='utf-8', newline='') as fh:
    original = fh.read()
if COND in original:
    sys.exit('Already patched - nothing to do.')

text = original.replace('\r\n', '\n')


def wrap(pattern, label, flags=re.DOTALL):
    """Wrap the first match of pattern in the manual-review condition."""
    global text
    m = re.search(pattern, text, flags)
    if not m:
        sys.exit(f'Could not find: {label}. File NOT changed.')
    text = text[:m.start()] + COND + '\n' + m.group(0) + '\n' + END + text[m.end():]


def wrap_between(start_pat, end_pat, label):
    """Wrap everything from the start marker up to (not including) the end marker."""
    global text
    s = re.search(start_pat, text)
    e = re.search(end_pat, text)
    if not s or not e or e.start() < s.start():
        sys.exit(f'Could not find section: {label}. File NOT changed.')
    block = text[s.start():e.start()].rstrip('\n')
    text = text[:s.start()] + COND + '\n' + block + '\n' + END + '\n\n' + text[e.start():]


# 1. Banner line "Manual Review: <status>"
wrap(r'[ ]*<div class="decision-sub">\s*Manual Review:.*?</div>', 'banner "Manual Review:" line')
# 2. Tab button
wrap(r'[ ]*<button class="tab-btn" onclick="showTab\(\'tab-manual-review\', this\)">.*?</button>',
     'Manual Review tab button')
# 3. Overview table row "Manual Review Status"
wrap(r'[ ]*<div class="kv-row">\s*<span>Manual Review Status</span>.*?</div>',
     'overview "Manual Review Status" row')
# 4. Manual Review card in the Overview tab (stops before the PDF download section)
wrap_between(r'[ ]*<!--[^>]*Manual Review Section in Overview[^>]*-->',
             r'[ ]*<!-- PDF Download', 'Overview manual review card')
# 5. The whole Manual Review tab pane (stops before the SHAP tab)
wrap_between(r'<!--[^>]*Tab: Manual Review[^>]*-->', r'<!--[^>]*Tab: SHAP[^>]*-->',
             'Manual Review tab pane')

with open(PATH + '.bak', 'w', encoding='utf-8', newline='') as fh:
    fh.write(original)
with open(PATH, 'w', encoding='utf-8', newline='') as fh:
    fh.write(text)
print('Patched templates/results.html (backup: results.html.bak)')
