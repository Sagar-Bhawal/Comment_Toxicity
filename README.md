# Comment Toxicity Detection using LSTM

An NLP project that classifies online comments as **toxic** or **non-toxic**
using an LSTM neural network (TensorFlow / Keras), with a Streamlit app for
single comments and bulk CSV files.

## Problem

Online platforms receive a huge number of comments every day. Reviewing them
by hand is slow, so platforms need an automatic first filter that flags
comments likely to be toxic.

## Dataset

Jigsaw Toxic Comment Classification Challenge (Kaggle).

- 159,571 comments, 8 columns
- Only the `toxic` label is used (1 = toxic, 0 = non-toxic)
- 15,294 toxic comments (9.58%) and 144,277 non-toxic comments (90.42%)
- The data is imbalanced, so accuracy alone is misleading

## Approach

1. **Cleaning:** lowercase, remove URLs, keep only letters and spaces.
   24 comments became empty after cleaning and were removed (159,547 left).
2. **Split:** 80% train and 20% test (127,637 / 31,910), stratified so both
   parts keep the same toxic share (`random_state=42`).
3. **Tokenization:** Keras `Tokenizer` with the top 10,000 words and an
   out-of-vocabulary token. Each comment is padded or truncated to 300 tokens.
4. **Model:** Embedding (64) → LSTM (64) → Dropout (0.3) → Dense (sigmoid).
5. **Training:** Adam optimizer, binary cross-entropy, batch size 128,
   up to 8 epochs, 10% of the training data for validation, early stopping on
   validation loss (patience 2, best weights restored).
6. **Evaluation:** accuracy, precision, recall, F1-score and confusion matrix
   on the held-out test set, using a 0.5 threshold.

## Results

Test set: 31,910 comments.

| Metric | Value |
|---|---|
| Accuracy | 96.1% |
| Toxic precision | 0.87 |
| Toxic recall | 0.70 |
| Toxic F1-score | 0.77 |

Confusion matrix:

| | Predicted non-toxic | Predicted toxic |
|---|---|---|
| **Actual non-toxic** | 28,532 | 319 |
| **Actual toxic** | 924 | 2,135 |

### What the results mean

- Of the 3,059 toxic comments in the test set, the model caught 2,135 (70%)
  and missed 924.
- Of the 2,454 comments it flagged as toxic, 2,135 (87%) really were toxic.
- A model that always answers "non-toxic" would already score 90.4% accuracy,
  so the 96.1% accuracy is a smaller improvement than it looks. Precision,
  recall and F1 for the toxic class are the better measures here.
- During training, accuracy stayed near 90% (the share of non-toxic comments)
  for the first four epochs and only started improving at epoch 5.

## Streamlit app

- Predict a single comment with a toxicity score
- Upload a CSV with a `comment_text` column and download the predictions
- View the model's test metrics and the class distribution

<!-- Add your own screenshots to the screenshots/ folder and keep these lines -->
![Single comment prediction](screenshots/single_prediction.png)
![Bulk prediction](screenshots/bulk_prediction.png)

## Limitations

- The model misses about 30% of toxic comments (recall 0.70).
- It is trained on one label (`toxic`) and ignores the other five labels in
  the dataset (severe toxic, obscene, threat, insult, identity hate).
- It works on English text only and sees only the first 300 tokens.
- A model trained on online comments can reflect biases in its data, so its
  output should be reviewed by a person before any action is taken.

## Future improvements

- Compare against a TF-IDF + Logistic Regression baseline
- Tune the decision threshold to trade precision for higher recall
- Try class weights, pretrained embeddings or a transformer model
- Predict all six toxicity labels
- Save the model in the native `.keras` format

## Project structure

```text
Comment_Toxicity/
├── app.py                    Streamlit app
├── comment_toxicity.ipynb    Training and evaluation notebook
├── toxic_comment_lstm.h5     Trained model
├── tokenizer.pkl             Fitted tokenizer
├── metrics.json              Test metrics shown in the app
├── demo_sample.csv           Small CSV to try the bulk upload
├── requirements.txt
├── screenshots/
└── README.md
```

## How to run

1. Clone the repository and open the folder.
2. Install the libraries:

```bash
pip install -r requirements.txt
```

3. Start the app:

```bash
streamlit run app.py
```

To retrain the model, download `train.csv` from the Kaggle competition, put
it in the project folder and run `comment_toxicity.ipynb`. The dataset is
not included in this repository because of its size.

## Tools

Python, TensorFlow / Keras, Streamlit, Pandas, NumPy, scikit-learn,
Matplotlib, Seaborn

## Author

Sagar Bhawal — [GitHub](https://github.com/Sagar-Bhawal) |
[LinkedIn](https://www.linkedin.com/in/sagar-bhawal-957638245/)
