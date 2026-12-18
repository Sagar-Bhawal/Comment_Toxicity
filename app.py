import json
import pickle
import re

import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

MAX_LEN = 300       # must match the value used in training
THRESHOLD = 0.5     # probability above this is labelled Toxic

st.set_page_config(
    page_title="Comment Toxicity Detector",
    page_icon="💬",
    layout="wide",
)


# ---------- Load files ----------

@st.cache_resource
def load_files():
    model = load_model("toxic_comment_lstm.h5", compile=False)
    with open("tokenizer.pkl", "rb") as file:
        tokenizer = pickle.load(file)
    return model, tokenizer


def load_metrics():
    try:
        with open("metrics.json") as file:
            return json.load(file)
    except FileNotFoundError:
        return None


try:
    model, tokenizer = load_files()
except Exception as error:
    st.error("Model or tokenizer could not be loaded.")
    st.error(f"Error: {error}")
    st.stop()


# ---------- Text cleaning (same as the notebook) ----------

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------- Prediction ----------

def predict_probabilities(texts):
    cleaned = [clean_text(text) for text in texts]
    sequences = tokenizer.texts_to_sequences(cleaned)
    padded = pad_sequences(
        sequences, maxlen=MAX_LEN, padding="post", truncating="post"
    )
    return model.predict(padded, verbose=0).ravel()


def get_label(probability):
    if probability >= THRESHOLD:
        return "Toxic"
    return "Non-Toxic"


# ---------- Sidebar ----------

st.sidebar.title("About")
st.sidebar.info(
    "Comment Toxicity Detection\n\n"
    "Model: LSTM (TensorFlow / Keras)\n\n"
    "Deployment: Streamlit\n\n"
    "Classifies a comment as toxic or non-toxic."
)

# ---------- Title ----------

st.title("💬 Comment Toxicity Detector")
st.write(
    "Enter a comment and the trained LSTM model will predict "
    "whether it is toxic or non-toxic."
)

# ---------- Single comment ----------

st.subheader("Single Comment Prediction")

comment = st.text_area(
    "Enter comment",
    placeholder="Example: Thank you for helping me!",
)

if st.button("Predict"):
    if comment.strip() == "":
        st.warning("Please enter a comment.")
    else:
        probability = float(predict_probabilities([comment])[0])
        score = probability * 100

        if get_label(probability) == "Toxic":
            st.error("Toxic comment")
        else:
            st.success("Non-toxic comment")

        st.metric("Toxicity score", f"{score:.2f}%")

        if score <= 30:
            st.success("Low toxicity")
        elif score <= 60:
            st.warning("Moderate toxicity")
        else:
            st.error("High toxicity")

# ---------- Bulk CSV ----------

st.subheader("Bulk Prediction")
st.caption("Upload a CSV file with a 'comment_text' column.")

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file)

        if "comment_text" not in data.columns:
            st.error("CSV must contain a 'comment_text' column.")
        else:
            with st.spinner("Generating predictions..."):
                texts = data["comment_text"].astype(str).tolist()
                probabilities = predict_probabilities(texts)

            data["Toxicity_Score"] = (probabilities * 100).round(2)
            data["Prediction"] = [get_label(p) for p in probabilities]

            st.success("Prediction completed.")
            st.dataframe(data, use_container_width=True)

            csv = data.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download results",
                data=csv,
                file_name="toxicity_predictions.csv",
                mime="text/csv",
            )
    except Exception as error:
        st.error(f"Error processing CSV: {error}")

# ---------- Model performance ----------

st.subheader("Model Performance")

metrics = load_metrics()

if metrics is None:
    st.warning("metrics.json not found, so performance is not shown.")
else:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Test accuracy", f"{metrics['test_accuracy']:.1%}")
    col2.metric("Toxic precision", f"{metrics['toxic_precision']:.1%}")
    col3.metric("Toxic recall", f"{metrics['toxic_recall']:.1%}")
    col4.metric("Toxic F1-score", f"{metrics['toxic_f1']:.1%}")
    st.caption("Measured on the held-out test set (20% of the data).")

    # ---------- Dataset insights ----------

    st.subheader("Dataset Insights")

    total = metrics["total_comments"]
    toxic = metrics["toxic_comments"]
    non_toxic = total - toxic

    c1, c2, c3 = st.columns(3)
    c1.metric("Total comments", f"{total:,}")
    c2.metric("Toxic comments", f"{toxic:,}")
    c3.metric("Non-toxic comments", f"{non_toxic:,}")

    chart_data = pd.DataFrame(
        {"Comments": [non_toxic, toxic]},
        index=["Non-Toxic", "Toxic"],
    )
    st.bar_chart(chart_data)

# ---------- Sample test cases ----------

st.subheader("Sample Test Cases")

sample_comments = [
    "Thank you for helping me",
    "You are an idiot",
    "Have a nice day",
    "Nobody likes you",
]

sample_probabilities = predict_probabilities(sample_comments)

for sample, probability in zip(sample_comments, sample_probabilities):
    label = get_label(probability)
    st.write(f"**Comment:** {sample}")
    if label == "Toxic":
        st.error(f"Prediction: {label}")
    else:
        st.success(f"Prediction: {label}")
    st.write(f"Toxicity score: {probability * 100:.2f}%")
    st.write("---")

st.caption("Comment toxicity detection using LSTM and Streamlit")
