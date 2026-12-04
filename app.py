import json
import re
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

maxLength = 150
numWords = 10000
indexOffset = 3
oovTokenId = 2

st.set_page_config(
    page_title="Sentiment Analyzer · Deep Learning",
    page_icon="✨",
    layout="centered"
)

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top left, #241934 0%, #14111d 60%, #0f0d16 100%);
        color: #f5efff;
    }
    .mainTitle {
        font-size: 2.1rem;
        font-weight: 700;
        background: linear-gradient(90deg, #f9a8d4, #c4b5fd, #93c5fd);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.25rem;
    }
    .subCaption {
        color: #d8c7f0;
        font-size: 1rem;
        margin-bottom: 1.2rem;
    }
    .stTextArea textarea {
        background-color: #1f182d !important;
        color: #faf5ff !important;
        border: 1px solid #6d5999 !important;
        border-radius: 12px !important;
    }
    .stTextArea textarea:focus {
        border-color: #f472b6 !important;
        box-shadow: 0 0 0 1px #f472b6 !important;
    }
    .stButton > button {
        background: linear-gradient(90deg, #9d4edd, #d946ef) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.55rem 1.4rem !important;
        font-weight: 600 !important;
    }
    .stButton > button:hover {
        filter: brightness(1.1);
    }
    </style>
    """,
    unsafe_allow_html=True
)

@st.cache_resource
def loadAssets():
    model = load_model("imdbSimpleRnnModel.keras")
    with open("imdbWordIndex.json", "r") as file:
        wordIndex = json.load(file)
    return model, wordIndex

model, wordIndex = loadAssets()

def encodeText(text):
    tokens = re.findall(r"[a-z']+", text.lower())
    encoded = []
    for token in tokens:
        idx = wordIndex.get(token)
        if idx is None:
            encoded.append(oovTokenId)
        else:
            shiftedIdx = idx + indexOffset
            encoded.append(shiftedIdx if shiftedIdx < numWords else oovTokenId)
    return pad_sequences([encoded], maxlen=maxLength, padding="post", truncating="post")

st.markdown('<div class="mainTitle">Sentiment Analyzer · Deep Learning</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subCaption">Write any English sentence or review (movies, books, products, or experiences) to detect Positive or Negative sentiment.</div>',
    unsafe_allow_html=True
)

userText = st.text_area(
    "Enter your text",
    placeholder="Type a sentence here, e.g., This book is very boring...",
    height=130
)

if st.button("Analyze Sentiment"):
    cleanedText = userText.strip()
    if not cleanedText:
        st.warning("Please write a sentence first before analyzing.")
    else:
        paddedInput = encodeText(cleanedText)
        prob = float(model.predict(paddedInput, verbose=0)[0][0])
        if prob >= 0.5:
            st.success(f"Positive Sentiment · Confidence: {prob * 100:.1f}% ({prob:.4f})")
        else:
            negConf = 1.0 - prob
            st.error(f"Negative Sentiment · Confidence: {negConf * 100:.1f}% (Positive score: {prob:.4f})")