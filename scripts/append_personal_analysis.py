"""Append the student's original observations and AI-assisted English translations.

Run after generating the reports: python -m scripts.append_personal_analysis
Use --check to verify the sections and dated status corrections without writing files.
"""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BEGIN = '<!-- BEGIN STUDENT PERSONAL ANALYSIS -->'
END = '<!-- END STUDENT PERSONAL ANALYSIS -->'

# Original student responses are preserved verbatim. English is an assisted
# translation; the business benefits are proposals, not measured outcomes.
ANALYSES = {
    'partA_data_audit.md': (
        'Rain ke time customer ko pehle hi delivery delay ke baare mein inform karna chahiye aur updated delivery time batana chahiye, taaki customer ko unnecessary wait aur frustration na ho.',
        'During rainy weather, customers should be informed about possible delivery delays in advance and provided with an updated estimated delivery time to reduce unnecessary waiting and frustration.',
    ),
    'partB_eta_model.md': (
        'Delivery time prediction accurate hone se customer ko apna order kab aayega iska sahi andaaza milega aur Zomato ko customer complaints kam karne aur customer satisfaction badhane mein madad milegi.',
        'Accurate delivery-time predictions help customers estimate when their orders will arrive. They can also help Zomato reduce customer complaints and improve customer satisfaction.',
    ),
    'partB_cancel_risk.md': (
        'Agar kisi order ka cancellation risk high hai, toh Zomato ko us order par extra attention dena chahiye aur delivery mein koi problem ho toh jaldi resolve karna chahiye, taaki cancellation ki possibility kam ho sake.',
        'If an order has a high cancellation risk, Zomato should give it additional attention and quickly resolve any delivery-related issues to reduce the possibility of cancellation.',
    ),
    'partB_neural_challenger.md': (
        'Main Zomato ke liye Logistic Regression model select karunga kyunki iska PR-AUC score zyada hai, estimated cost kam hai aur Neural Network ke comparison mein iske results ko samajhna aur explain karna bhi aasaan hai.',
        'I would select Logistic Regression for Zomato because it achieves a higher PR-AUC score, has a lower estimated operational cost, and is easier to understand and explain than the Neural Network.',
    ),
    'partC_customer_intelligence.md': (
        'Har customer group ki ordering habits ke hisaab se offers aur recommendations dene se Zomato ko customer satisfaction badhane, zyada orders generate karne aur marketing cost kam karne mein madad milegi.',
        'Providing offers and recommendations based on each customer group\'s ordering habits can help Zomato improve customer satisfaction, generate more orders and reduce marketing costs.',
    ),
    'partD_support_assistant.md': (
        'Agar Support Assistant ko correct answer nahi pata hai, toh usko galat information dene ke bajaye customer ko human support team se connect karna chahiye, taaki customer ko sahi information mile aur Zomato par uska trust bana rahe.',
        'If the Support Assistant cannot provide a correct answer, it should direct the customer to the human support team instead of providing incorrect information. This can help customers receive accurate information and maintain their trust in Zomato.',
    ),
    'partE_serving_and_responsible_ai.md': (
        'Zomato ko customer ki personal information protect karna aur AI models ki performance regularly check karna zaroori hai, taaki data ka misuse na ho, models accurate aur fair results dein aur customers ka company par trust bana rahe.',
        'Zomato should protect customers\' personal information and regularly monitor AI model performance to prevent data misuse, help maintain accurate and fair predictions, and preserve customer trust.',
    ),
}


def updated_report(raw, original, english):
    """Preserve report content, append or replace only the marked section."""
    newline = '\r\n' if b'\r\n' in raw else '\n'
    text = raw.decode('utf-8')
    block = newline.join([
        BEGIN,
        '## Student Personal Analysis',
        '',
        '**Original student observation (Roman Hindi):**',
        '',
        original,
        '',
        '**English translation (AI-assisted language editing):**',
        '',
        english,
        '',
        END,
        '',
    ])
    if text.count(BEGIN) == 0 and text.count(END) == 0:
        # Keep the original report bytes, including its existing line endings.
        separator = '' if text.endswith(newline * 2) else (
            newline if text.endswith(newline) else newline * 2
        )
        return (text + separator + block).encode('utf-8')
    if text.count(BEGIN) != 1 or text.count(END) != 1:
        raise ValueError('Unexpected number of personal analysis markers')
    start = text.index(BEGIN)
    stop = text.index(END) + len(END)
    if stop <= start:
        raise ValueError('Invalid personal analysis marker order')
    if text[stop:].startswith(newline):
        stop += len(newline)
    return (text[:start] + block + text[stop:]).encode('utf-8')


# Update only exact historical status statements; leave numerical results intact.
STATUS_UPDATES = {'partB_eta_model.md': [('API integration and final submission verification are still pending.',
                         'API integration and fresh-clone verification were subsequently completed on '
                         '17 December 2026; see the final audit in docs/verification_log.md. Submission '
                         'itself is not confirmed.'),
                        ('The complete project dependency file and fresh-clone verification\n'
                         'remain to be completed before submission. Stage 1 publication and\n'
                         'post-publication verification are also pending at this checkpoint.',
                         'The complete project dependency file, Stage 1 publication and fresh-clone '
                         'verification were subsequently completed. See the 17 December 2026 final '
                         'audit in docs/verification_log.md for the full rebuild and artifact '
                         'verification evidence.')],
 'partE_serving_and_responsible_ai.md': [('| RAG threshold | 0.30, loaded from saved JSON |',
                                          '| RAG threshold | 0.25 as of the 17 December 2026 D4 '
                                          'evaluation, loaded from saved JSON |'),
                                         ('Fresh-environment installation and Linux container\n'
                                          'compatibility remain unverified.',
                                          'Fresh Windows environment installation was subsequently '
                                          'verified on 17 December 2026. Linux container compatibility '
                                          'remains unverified.'),
                                         ('Final remote branch and public repository\n'
                                          'verification remain pending until publication.',
                                          'Remote branch and public repository verification were '
                                          'subsequently completed on 17 December 2026 at commit '
                                          '2dc2b9f.'),
                                         ('Part E publication, remote branch verification\n'
                                          'and complete fresh-clone reproduction remain\n'
                                          'pending.\n'
                                          '\n'
                                          'The combined ETA rebuild procedure has not\n'
                                          'yet been executed end to end.',
                                          'Part E publication, remote branch verification and '
                                          'fresh-clone reproduction were subsequently verified on 17 '
                                          'December 2026, including the end-to-end ETA rebuild. See '
                                          'docs/verification_log.md for evidence and limitations.'),
                                         ('Independent out-of-scope question authorship,\n'
                                          'personal grading and student own-word analysis\n'
                                          'remain outstanding academic requirements.',
                                          'The student supplied eight out-of-scope questions and '
                                          'personally graded eight answers in the final D4/D6 review. '
                                          'The student observation for this report is included below. '
                                          'Complete code-understanding verification remains '
                                          'outstanding.')]}


# Task-specific responses from the guided C1-C5 review, 17 December 2026.
C_RESPONSES = {'C1': ('Hamne K=3 select kiya kyunki is par sabse zyada WCSS reduction (74.89%) aur highest Dunn '
        'Index (0.3342) mila, jo indicate karta hai ki teen groups banane se customers apne '
        'cluster ke andar similar hain aur doosre clusters se achhi tarah separated hain.',
        'I selected K=3 because it had the largest WCSS reduction (74.89%) and the highest Dunn '
        'Index (0.3342) among the tested choices, indicating relatively compact and separated '
        'clusters.'),
 'C2': ('Agar ham StandardScaler use nahi karte, toh average order value jaise bade numerical '
        'scale wale features distance calculation mein dominate kar sakte hain, jiski wajah se '
        'K-Means doosre features ko kam importance dega aur customer groups balanced nahi banenge.',
        'Without StandardScaler, features with large numerical scales, such as average order '
        'value, could dominate distance calculations, causing K-Means to give less influence to '
        'other features. Standardization does not guarantee equally sized clusters.'),
 'C3': ('Agar Anomaly Detection model kisi order ko unusual flag karta hai, toh usko automatically '
        'fraud nahi maanna chahiye, kyunki customer kisi special occasion ya party ke liye bhi '
        'bada order kar sakta hai, isliye fraud confirm karne se pehle further investigation karni '
        'chahiye.',
        'An unusual order should not automatically be treated as fraud: a customer may place a '
        'large order for a special occasion or party. Further investigation is necessary before '
        'confirming fraud.'),
 'C4': ('Haan, contamination 1% se 5% badhane par model zyada orders ko anomaly flag karega, jiski '
        'wajah se kuch normal orders bhi incorrectly anomaly classify ho sakte hain aur false '
        'positives ka risk badh sakta hai.',
        'Increasing contamination from 1% to 5% can flag more orders, including normal orders, and '
        'increase the risk of false positives.'),
 'C5': ('Recommendation system User 3 ko Restaurant B recommend kar sakta hai kyunki Restaurant A '
        'aur B ki historical ratings similar hain aur User 3 ne Restaurant A ko achhi rating di '
        'hai, isliye possibility hai ki User 3 ko Restaurant B bhi pasand aaye.',
        'In the illustrative example, the system may recommend Restaurant B to User 3 because A '
        'and B have similar historical rating patterns and User 3 rated A highly. This suggests, '
        'but does not guarantee, that User 3 may like B.')}


def student_c_review(task):
    """Return the exact student response and assisted translation for a section."""
    original, english = C_RESPONSES[task]
    return "\n\n".join([
        "**Original student response (Roman Hindi; guided concept review):**",
        original,
        "**English translation (AI-assisted language editing):**",
        english,
        "This records a targeted concept review, not verification of every submitted code line.",
    ])


def update_c_reviews(text):
    """Migrate the five original or intermediate review notes, idempotently."""
    old_notes = (
        "Pending student interpretation and code-understanding review before final submission.",
        "Provisional interpretation; pending student own-words and code-understanding review before submission.",
        "A report-level student observation is included below. Task-specific interpretation and code-understanding verification remain outstanding.",
        "The technical interpretation is provisional. A report-level student observation is included below; task-specific interpretation and code-understanding verification remain outstanding.",
    )
    marker = "### Own-analysis review\n\n"
    parts = text.split(marker)
    if len(parts) != 6:
        raise ValueError("Expected exactly five Part C own-analysis headings")
    for i, task in enumerate(C_RESPONSES, 1):
        review = student_c_review(task)
        if parts[i].startswith(review + "\n"):
            continue
        matches = [note for note in old_notes if parts[i].startswith(note + "\n")]
        if len(matches) != 1:
            raise ValueError(f"Unexpected {task} review text; no report changes written")
        parts[i] = review + parts[i][len(matches[0]):]
    return marker.join(parts)


def update_status(raw, filename):
    """Apply the dated status corrections without changing other report content."""
    newline = '\r\n' if b'\r\n' in raw else '\n'
    text = raw.decode('utf-8')
    if filename == 'partC_customer_intelligence.md':
        text = update_c_reviews(text.replace('\r\n', '\n')).replace('\n', newline)
    for old, new in STATUS_UPDATES.get(filename, []):
        old = old.replace('\n', newline)
        new = new.replace('\n', newline)
        if old in text:
            text = text.replace(old, new)
        elif new not in text:
            raise ValueError(f'Unexpected status text in {filename}: {old[:70]}')
    return text.encode('utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()

    # Read and validate all seven reports before writing any of them.
    planned = []
    for filename, (original, english) in ANALYSES.items():
        path = ROOT / 'reports' / filename
        before = path.read_bytes()
        after = update_status(updated_report(before, original, english), filename)
        planned.append((path, before, after))

    failures = 0
    for path, before, after in planned:
        if args.check:
            ok = before == after
            failures += not ok
            print(f'{"PASS" if ok else "MISSING OR DIFFERENT"}: {path.name}')
        else:
            if before != after:
                path.write_bytes(after)
                print(f'UPDATED: {path.name}')
            else:
                print(f'UNCHANGED: {path.name}')
    if args.check:
        print(f'{len(planned) - failures}/{len(planned)} personal analysis sections verified.')
    else:
        print(f'{len(planned)}/{len(planned)} reports processed.')
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
