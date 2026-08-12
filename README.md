# Naive Bayes — Machine Learning Practice

Hands-on implementation and experimentation with Naive Bayes for text classification using the SMS Spam Collection dataset.

The goal of this project was to understand the complete machine learning workflow for text classification rather than simply train a model:

- Dataset inspection
- Class distribution analysis
- Label encoding
- Train/test splitting
- Text preprocessing
- TF-IDF vectorization
- Naive Bayes classification
- Classification evaluation
- Precision and recall analysis

## Project

### SMS Spam Classification

Classifying SMS messages as **spam** or **ham** (legitimate messages) using their text content.

The dataset contains **5,572 SMS messages** divided into two classes:

- Ham: 4,825 messages
- Spam: 747 messages

The dataset is imbalanced, with legitimate messages occurring significantly more frequently than spam messages.

### Data Preprocessing

The original dataset was loaded from a CSV file and reduced to the two required columns:

- `label`
- `message`

The categorical labels were converted into numerical values:

- `ham` → `0`
- `spam` → `1`

The data was then divided into training and testing sets using an **80/20 split**.

Stratified sampling was used to preserve the original spam/ham class distribution in both sets.

### Text Vectorization

Since machine learning models cannot directly work with raw text, the SMS messages were converted into numerical feature representations using **TF-IDF (Term Frequency–Inverse Document Frequency)**.

`TfidfVectorizer` was used with English stop-word removal.

The vectorizer was fitted only on the training data and then used to transform both the training and test sets to avoid data leakage.

### Model Training

A **Multinomial Naive Bayes** classifier was trained using the TF-IDF features.

Multinomial Naive Bayes is particularly suitable for text classification problems because it works well with discrete word-based feature representations.

## Results

The Naive Bayes model achieved the following results on the test set:

| Metric    | Result |
| --------- | -----: |
| Accuracy  |  0.969 |
| Precision |  1.000 |
| Recall    |  0.765 |
| F1 Score  |  0.867 |

The model achieved approximately **96.9% accuracy** and **100% precision**.

The perfect precision indicates that every message predicted as spam by the model was actually spam in the test set.

However, recall was approximately **76.5%**, meaning the model failed to identify some of the actual spam messages.

This shows an important classification trade-off: the model is highly conservative when predicting spam, prioritizing avoiding false spam predictions at the cost of missing some spam messages.

## Evaluation

The project focused on multiple classification metrics rather than relying only on accuracy.

- **Accuracy** measures the overall proportion of correctly classified messages.
- **Precision** measures how many messages predicted as spam were actually spam.
- **Recall** measures how many of the actual spam messages were successfully detected.
- **F1 Score** provides a balance between precision and recall.

For spam detection, recall is particularly important because incorrectly classifying a spam message as legitimate means the unwanted message is missed.

The results demonstrate why evaluating an imbalanced classification problem using multiple metrics is more informative than looking at accuracy alone.

## Key Concepts Learned

- Naive Bayes Classification
- Multinomial Naive Bayes
- Natural Language Processing
- Text Classification
- TF-IDF
- Stop-word removal
- Label encoding
- Train/test split
- Stratified sampling
- Accuracy
- Precision
- Recall
- F1 Score
- Imbalanced datasets
- Precision-recall trade-off
- Data leakage prevention

## Tech Stack

- Python
- Pandas
- Scikit-learn

## Repository Structure

```text
ml-naive-bayes/
│
├── src/
│   └── train.py
│
├── spam.csv
│
├── README.md
├── requirements.txt
└── .gitignore