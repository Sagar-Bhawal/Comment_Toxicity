import streamlit as st
import pandas as pd
import pickle
import re
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Comment Toxicity Detector",
    page_icon="💬",
    layout="wide"
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("📌 About")

st.sidebar.info(
    """
    Comment Toxicity Detection System

    Model: LSTM
    Framework: TensorFlow
    Deployment: Streamlit

    Detects whether a comment is toxic or non-toxic.
    """
)


# ============================================================
# LOAD MODEL & TOKENIZER
# ============================================================

@st.cache_resource
def load_model_and_tokenizer():

    model = load_model("toxic_comment_lstm.h5")

    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    return model, tokenizer


try:

    model, tokenizer = load_model_and_tokenizer()

except Exception as e:

    st.error("❌ Model or tokenizer could not be loaded.")
    st.error(f"Error: {e}")
    st.stop()


# IMPORTANT:
# This must match the value used during model training.

MAX_LEN = 300

# Final classification threshold used by the trained project.
THRESHOLD = 0.50


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z ]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_toxicity(text):

    cleaned_text = clean_text(text)

    sequence = tokenizer.texts_to_sequences([cleaned_text])

    padded = pad_sequences(
        sequence,
        maxlen=300,
        padding="post",
        truncating="post"
    )

    probability = model.predict(
        padded,
        verbose=0
    )[0][0]

    return float(probability)


# ============================================================
# TITLE
# ============================================================

st.title("💬 Comment Toxicity Detector")

st.write(
    """
    Enter a comment below and the trained LSTM model will
    predict whether it is toxic or non-toxic.
    """
)


# ============================================================
# SINGLE COMMENT PREDICTION
# ============================================================

st.subheader("🔍 Single Comment Prediction")

comment = st.text_area(
    "Enter Comment",
    placeholder="Example: Thank you for helping me!"
)


if st.button("Predict"):

    if comment.strip() == "":

        st.warning("⚠️ Please enter a comment.")

    else:

        probability = predict_toxicity(comment)

        score = probability * 100

        # Classification
        if probability >= THRESHOLD:

            st.error("⚠️ Toxic Comment")
            prediction = "Toxic"

        else:

            st.success("✅ Non-Toxic Comment")
            prediction = "Non-Toxic"


        # Toxicity score
        st.metric(
            "Toxicity Score",
            f"{score:.2f}%"
        )


        # Score interpretation
        if score <= 30:

            st.success("🟢 Low Toxicity")

        elif score <= 60:

            st.warning("🟡 Moderate Toxicity")

        else:

            st.error("🔴 High Toxicity")


# ============================================================
# BULK CSV PREDICTION
# ============================================================

st.subheader("📂 Bulk Prediction")

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)


if uploaded_file is not None:

    try:

        df = pd.read_csv(uploaded_file)

        if "comment_text" not in df.columns:

            st.error(
                "❌ CSV must contain a 'comment_text' column."
            )

        else:

            with st.spinner(
                "Generating predictions..."
            ):

                probabilities = []

                predictions = []

                for text in df["comment_text"]:

                    probability = predict_toxicity(
                        str(text)
                    )

                    probabilities.append(
                        round(probability * 100, 2)
                    )

                    if probability >= THRESHOLD:

                        predictions.append("Toxic")

                    else:

                        predictions.append("Non-Toxic")


                df["Toxicity_Score"] = probabilities

                df["Prediction"] = predictions


            st.success(
                "✅ Prediction Completed!"
            )


            # Display results
            st.dataframe(
                df,
                use_container_width=True
            )


            # Download results
            csv = df.to_csv(
                index=False
            ).encode("utf-8")


            st.download_button(
                label="⬇️ Download Results",
                data=csv,
                file_name="toxicity_predictions.csv",
                mime="text/csv"
            )


    except Exception as e:

        st.error(
            f"❌ Error processing CSV: {e}"
        )


# ============================================================
# MODEL PERFORMANCE
# ============================================================

st.subheader("📊 Model Performance")

col1, col2, col3, col4 = st.columns(4)


col1.metric(
    "Test Accuracy",
    "91.25%"
)

col2.metric(
    "Toxic Precision",
    "55%"
)

col3.metric(
    "Toxic Recall",
    "47%"
)

col4.metric(
    "Toxic F1-Score",
    "51%"
)


st.caption(
    "Performance measured on the unseen test dataset."
)


# ============================================================
# DATASET INSIGHTS
# ============================================================

try:

    dataset = pd.read_csv(
        "train.csv"
    )


    st.subheader(
        "📈 Dataset Insights"
    )


    total_comments = len(dataset)

    toxic_comments = int(
        dataset["toxic"].sum()
    )

    non_toxic_comments = (
        total_comments - toxic_comments
    )


    c1, c2, c3 = st.columns(3)


    c1.metric(
        "Total Comments",
        f"{total_comments:,}"
    )

    c2.metric(
        "Toxic Comments",
        f"{toxic_comments:,}"
    )

    c3.metric(
        "Non-Toxic Comments",
        f"{non_toxic_comments:,}"
    )


    # --------------------------------------------------------
    # Class Distribution
    # --------------------------------------------------------

    st.subheader(
        "📊 Toxic vs Non-Toxic Distribution"
    )


    fig, ax = plt.subplots(
        figsize=(7, 4)
    )


    dataset["toxic"].value_counts().sort_index().plot(
        kind="bar",
        ax=ax
    )


    ax.set_title(
        "Toxic vs Non-Toxic Comments"
    )

    ax.set_xlabel(
        "Class"
    )

    ax.set_ylabel(
        "Number of Comments"
    )


    ax.set_xticklabels(
        ["Non-Toxic", "Toxic"],
        rotation=0
    )


    st.pyplot(fig)


    plt.close(fig)


except Exception:

    st.warning(
        "⚠️ train.csv not found. "
        "Dataset insights are unavailable."
    )


# ============================================================
# SAMPLE TEST CASES
# ============================================================

st.subheader(
    "🧪 Sample Test Cases"
)


sample_comments = [

    "Thank you for helping me",

    "You are an idiot",

    "Have a nice day",

    "Nobody likes you"

]


for sample in sample_comments:

    probability = predict_toxicity(
        sample
    )

    score = probability * 100


    if probability >= THRESHOLD:

        label = "Toxic"

    else:

        label = "Non-Toxic"


    st.write(
        f"**Comment:** {sample}"
    )


    if label == "Toxic":

        st.error(
            f"Prediction: ⚠️ {label}"
        )

    else:

        st.success(
            f"Prediction: ✅ {label}"
        )


    st.write(
        f"Toxicity Score: {score:.2f}%"
    )


    st.write("---")


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "Deep Learning for Comment Toxicity Detection "
    "using LSTM and Streamlit"
)