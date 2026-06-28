import streamlit as st
import pickle
import re
import PyPDF2
from nltk.corpus import stopwords
import nltk
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lex_rank import LexRankSummarizer

# -----------------------------------------
# LOAD STOPWORDS
# -----------------------------------------
@st.cache_resource
def load_stopwords():
    nltk.download('stopwords')
    return stopwords.words('english')

# -----------------------------------------
# LOAD YOUR PICKLE MODEL + VECTORIZER
# -----------------------------------------
@st.cache_resource
def load_model_and_vectorizer():
    with open('model.pkl', 'rb') as model_file:
        model = pickle.load(model_file)
    with open('vectorizer.pkl', 'rb') as vectorizer_file:
        vectorizer = pickle.load(vectorizer_file)
    return model, vectorizer

# -----------------------------------------
# SENTIMENT USING YOUR ML MODEL
# -----------------------------------------
def predict_sentiment(text, model, vectorizer, stop_words):
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower().split()
    text = ' '.join([word for word in text if word not in stop_words])
    vectorized = vectorizer.transform([text])
    result = model.predict(vectorized)
    return "Negative" if result == 0 else "Positive"

# -----------------------------------------
# TEXT SUMMARIZATION USING SUMY
# -----------------------------------------
def summarize_text(text, sentence_count=3):
    parser = PlaintextParser.from_string(text, Tokenizer("english"))
    summarizer = LexRankSummarizer()
    summary = summarizer(parser.document, sentence_count)
    return " ".join(str(sentence) for sentence in summary)

# -----------------------------------------
# PDF TEXT EXTRACTION
# -----------------------------------------
def extract_pdf_text(uploaded_pdf):
    reader = PyPDF2.PdfReader(uploaded_pdf)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text

# -----------------------------------------
# MAIN UI
# -----------------------------------------
def main():
    st.title("📘 Smart Text Analyzer")

    st.write("Choose what you want to do:")

    option = st.radio(
        "Select an Option:",
        ["Sentiment Analysis (Text Input)", "PDF Summary Extraction"]
    )

    stop_words = load_stopwords()
    model, vectorizer = load_model_and_vectorizer()

    # ----------------------------
    # SENTIMENT ANALYSIS OPTION
    # ----------------------------
    if option == "Sentiment Analysis (Text Input)":
        st.subheader("✏️ Enter Text for Sentiment Prediction")
        user_text = st.text_area("Type or paste your text here:")

        if st.button("Analyze Sentiment"):
            if user_text.strip() == "":
                st.warning("Please enter text!")
            else:
                sentiment = predict_sentiment(user_text, model, vectorizer, stop_words)
                st.success(f"Predicted Sentiment: **{sentiment}**")

    # ----------------------------
    # PDF SUMMARY OPTION
    # ----------------------------
    elif option == "PDF Summary Extraction":
        st.subheader("📄 Upload PDF for Summary")
        uploaded_pdf = st.file_uploader("Upload a PDF file", type=["pdf"])

        if uploaded_pdf is not None:
            extracted = extract_pdf_text(uploaded_pdf)
            st.write("### Extracted Content:")
            st.text_area("PDF Extracted Text", extracted, height=200)

            if st.button("Generate Summary"):
                if extracted.strip() == "":
                    st.warning("No readable text found in the PDF!")
                else:
                    summary = summarize_text(extracted, 4)
                    st.success("PDF Summary:")
                    st.write(summary)


if __name__ == "__main__":
    main()
