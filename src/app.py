import streamlit as st
import torch
import re
import matplotlib.pyplot as plt
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Cyber Bullying Detection",
    page_icon="🛡️",
    layout="centered"
)

# ---------------- LOAD MODEL ----------------
MODEL_PATH = "models/distilbert"

@st.cache_resource
def load_model():
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_PATH)
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

# ---------------- TOXIC WORD LIST ----------------
TOXIC_WORDS = [
    "stupid", "idiot", "hate", "dumb", "ugly", "loser",
    "kill", "trash", "worthless", "shut up", "fool",
    "moron", "bastard", "useless"
]

def count_toxic_words(text):
    text = text.lower()
    count = 0
    found_words = []
    for word in TOXIC_WORDS:
        if re.search(rf"\b{word}\b", text):
            count += 1
            found_words.append(word)
    return count, found_words

st.markdown(
    """
    <h1 style='text-align:center; color:#4CAF50;'> Cyber Bullying Detection System</h1>

    """,
    unsafe_allow_html=True
)

st.write("---")

user_input = st.text_area(
    " Enter text to analyze:",
    height=120,
    placeholder="Example: You are stupid and completely useless"
)

if st.button("🔍 Analyze Text", use_container_width=True):

    if user_input.strip() == "":
        st.warning(" Please enter some text")
    else:
        inputs = tokenizer(
            user_input,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )

        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)
            confidence, prediction = torch.max(probs, dim=1)

        label = prediction.item()
        confidence = confidence.item() * 100

        toxic_count, toxic_words_found = count_toxic_words(user_input)

        st.write("---")

        if label == 1:
            st.error(" Toxic Content Detected")
        else:
            st.success(" Not Toxic Content")

        col1, col2 = st.columns(2)
        col1.metric("Confidence (%)", f"{confidence:.2f}")
        col2.metric("Toxic Words Used", toxic_count)

        if toxic_words_found:
            st.warning(f" Toxic words detected: {', '.join(toxic_words_found)}")

        severity_score = min((confidence + toxic_count * 10), 100)

        st.write("###  Severity Level")
        st.progress(int(severity_score))

        st.write("###  Severity Analysis Chart")

        labels = ["Non-Toxic Probability", "Toxic Probability"]
        values = [probs[0][0].item() * 100, probs[0][1].item() * 100]

        fig, ax = plt.subplots()
        ax.bar(labels, values)
        ax.set_ylabel("Percentage")
        ax.set_ylim(0, 100)

        st.pyplot(fig)

st.write("---")

st.markdown(
    """

    """,
    unsafe_allow_html=True
)
