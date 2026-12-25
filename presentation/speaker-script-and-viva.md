# Spam vs. Ham Email Classifier — Speaker Script and Viva Notes

## One-line explanation

> Our system learns word and phrase patterns from labelled spam and ham emails, then uses Multinomial Naive Bayes probabilities to classify a new message.

## Simple analogy

Think of the model as a careful mail sorter. During training, it reads labelled spam and ham emails and remembers which words appear more often in each pile. When a new email arrives, it checks the words and phrases, compares the evidence for both piles, and places the email in the more likely pile.

## Slide-by-slide speaker script

### Slide 1 — Title

“Assalam-o-Alaikum. Our NLP final project is the Spam vs. Ham Email Classifier. The system uses machine learning to decide whether an email is unwanted spam or legitimate ham.”

### Slide 2 — Introduction and Problem

“Email is important for university, work, banking, and personal communication. But inboxes also receive spam, scams, fake prize messages, and requests for passwords or bank details. Checking every message manually is slow and risky, so we need an automatic classifier.”

### Slide 3 — Objectives and Scope

“Our objective was to build a complete text-classification system. It accepts pasted text or an uploaded .txt/.eml email file, preprocesses the text, extracts word and phrase features, predicts spam or ham, shows probabilities, and explains the decision using indicative words. It also includes a live inbox simulation. The core demo works fully offline.”

### Slide 4 — Dataset

“We used a built-in demonstration dataset of 160 labelled messages: 80 spam and 80 ham. We divided it into 120 training messages and 40 held-out test messages. The split is stratified, so both classes are balanced, and the seed is fixed at 42 so the result is repeatable.”

Important honesty line:

“This is a demonstration dataset, not a large real-world corpus, so our metrics describe performance on this included test set.”

### Slide 5 — Methodology

“The pipeline starts with email text. We lowercase it, remove punctuation and common stop words, extract single words and two-word phrases, count those features, and pass them to Multinomial Naive Bayes. The model returns spam and ham probabilities, and the higher probability becomes the prediction.”

### Slide 6 — Algorithm

“We selected Multinomial Naive Bayes because it is fast, works well for text counts, and is easy to explain. During training it learns how often each feature appears in spam and ham. Laplace smoothing handles words that were not seen during training. Log probabilities prevent very small numbers from underflowing.”

### Slide 7 — Working Demo: Paste, Spam and Ham

“These screenshots show the real working interface. The spam sample is predicted as Spam because words connected with prizes, claims and bank details provide strong evidence. The ham sample is predicted as Ham because words connected with a project report, department meeting and library support the legitimate class. In both cases, the probability bars and indicative words explain the decision.”

### Slide 8 — Working Demo: File Upload and Live Inbox

“The system also accepts .txt and .eml email files by upload or drag-and-drop. It extracts the sender, subject and readable body, removes HTML formatting, and classifies the email locally. The live inbox simulation shows sample emails arriving one by one and receiving automatic Spam or Ham badges. This is a simulation for the classroom; it is not connected to a real Gmail account.”

### Slide 9 — Results

“On 40 held-out test messages, accuracy was 95.00 percent. Spam precision was 0.9091, recall was 1.0000, and F1 score was 0.9524. The model detected all 20 spam messages. Two ham messages were incorrectly marked as spam, and no spam message was marked as ham.”

### Slide 10 — Limitations and Future Work

“The main limitation is the small demonstration dataset. The system also reads message text only; it does not inspect sender reputation, headers, links, or attachments. In future, we can use a larger real dataset, TF-IDF, Logistic Regression or transformer models, Urdu support, and user feedback. Real Gmail auto-checking is also future work: the user would sign in with their own Google account through OAuth, and a running checker or backend would monitor new Gmail messages through the Gmail API and classify or label them automatically.”

### Slide 11 — Conclusion

“In conclusion, we built a complete NLP pipeline with labelled data, preprocessing, feature extraction, machine-learning training, held-out evaluation, probability output, and an offline live demo. Thank you. We are ready for questions.”

## Live demo order

1. Press **Load Spam Sample**.
2. Point to **SPAM**, the probability bars, and the indicative words.
3. Press **Load Ham Sample**.
4. Point to **HAM**, the probability bars, and the indicative words.
5. Press **Try Sample .eml** and point out the extracted sender, subject, body and Spam result.
6. Press **Start Live Inbox**, let several sample emails arrive, click one to view details, then pause or reset it.
7. Scroll to **Training and test performance**.
8. Explain the confusion matrix: 18 ham correct, 2 ham marked spam, 0 spam marked ham, and 20 spam correct.
9. If a manual step fails, press **Run Full Demo**.

## Likely viva questions and short answers

### 1. What is ham?

Ham means legitimate, wanted email, such as a university notice, meeting invitation, assignment update, or personal message.

### 2. Why did you choose Naive Bayes?

It is simple, fast, works well with word-count features, needs relatively little training data, and gives probabilities that are easy to explain.

### 3. What does “Multinomial” mean here?

It means the model uses counts of features. If a word or phrase appears more than once, its count contributes to the probability calculation.

### 4. What features did you extract?

We extracted word unigrams and adjacent bigrams. For example, “free”, “cash”, and the phrase “free cash”.

### 5. Why use bigrams?

Bigrams preserve short phrase meaning. “Bank details” is a stronger spam signal than the separate words “bank” and “details”. Similarly, “project report” supports ham.

### 6. What preprocessing did you apply?

Lowercasing, tokenisation, punctuation removal, removal of one-character tokens, and removal of common stop words.

### 7. What is Laplace smoothing?

It adds a small count to every feature so an unseen word does not make the whole class probability zero. We used alpha equal to 1.0.

### 8. Why use log probabilities?

Multiplying many small probabilities can underflow to zero in a computer. Adding log probabilities is numerically safer and gives the same ranking.

### 9. How did you split the dataset?

We used a deterministic stratified split with seed 42: 120 messages for training and 40 for testing, with equal spam and ham counts in each split.

### 10. Why is a held-out test set important?

It checks the model on messages it did not train on. Testing only on training data would give an unfair and overly optimistic result.

### 11. What do precision and recall mean?

Precision asks: when the model predicts spam, how often is it correct? Recall asks: of all real spam, how much did the model catch? Our precision was 0.9091 and recall was 1.0000 on the included test set.

### 12. Why is F1 score used?

F1 balances precision and recall in one value. Our F1 score was 0.9524.

### 13. What is a false positive?

A false positive is legitimate ham incorrectly marked as spam. We had two false positives. This is serious because an important email could be hidden.

### 14. What is a false negative?

A false negative is spam incorrectly marked as ham. We had zero false negatives in this test split.

### 15. Why were two ham messages classified as spam?

They contained words such as “card”, “collect”, and “fee”, which also appear in suspicious payment or prize messages. This shows why more diverse training data is needed.

### 16. Does the system use the internet?

No. The browser demo contains the dataset and model code in one HTML file. Pasted text and uploaded files are classified locally, so the core demo is safe for a classroom without internet. The live inbox uses sample emails and is only a simulation.

### 17. Is the dataset real-world data?

It is a built-in demonstration dataset created for coursework. It is balanced and labelled, but it is not a large real-world corpus. We state this limitation clearly.

### 18. What are the main limitations?

Small English-only dataset, text-only analysis, no sender/header/link checking, sensitivity to new spam wording, and the Naive Bayes independence assumption.

### 19. How can the project be improved?

Use a larger real dataset, TF-IDF, stronger models, link and sender analysis, Urdu support, user feedback, separate cost analysis for false positives, and real Gmail API integration with the user’s own OAuth sign-in and a running backend.

### 20. How does file upload work?

The user uploads or drops a .txt or .eml file up to 1 MB. The parser extracts the sender, subject and readable body, strips HTML, and sends the subject and body to the same Naive Bayes model. The file is processed locally in the browser.

### 21. Is the live inbox connected to Gmail?

No. It is a clearly labelled simulation using sample emails. It demonstrates the automatic workflow without using anyone’s private account.

### 22. How would real Gmail checking work in future?

The user would sign in with their own Google account through OAuth and grant the minimum Gmail permission. A running checker or backend would use the Gmail API to detect new messages, classify them, show the result and optionally apply Gmail labels. Passwords and tokens must never be placed in the public repository.

### 23. What is the strongest line to remember?

“The model learns which words and phrases are more common in spam than ham, then compares the total probability evidence for a new email.”

## Emergency answers

- If asked for accuracy: **95.00% on 40 held-out demonstration test messages.**
- If asked for dataset size: **160 messages, 80 spam and 80 ham.**
- If asked for training size: **120 messages.**
- If asked for test size: **40 messages.**
- If asked for vocabulary: **1,165 word and bigram features.**
- If asked about Gmail: **real Gmail is future work; the current live inbox is a simulation.**
- If the live input fails: press **Run Full Demo**.
