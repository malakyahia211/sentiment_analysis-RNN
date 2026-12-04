# Sentiment Analyzer · Recurrent Neural Network (RNN)

An end-to-end Deep Learning web application for binary sentiment classification of English text and reviews. Built around a Recurrent Neural Network trained on the IMDB dataset (`25,000` training / `25,000` test reviews) and deployed with an interactive, dark-themed Streamlit interface that supports general English sentences across movies, books, products, and everyday feedback.

---

## Key Features
- **General-Purpose English Sentiment Inference:** Evaluates arbitrary English text inputs in real time, returning both the predicted sentiment class (`Positive` or `Negative`) and the model's confidence probability.
- **Consistent Preprocessing Pipeline:** Replicates the exact training-time tokenization, vocabulary offset mapping, out-of-vocabulary (`OOV`) handling, and fixed-length post-padding (`maxlen=150`) during inference.
- **Optimized Resource Caching:** Uses Streamlit resource caching (`@st.cache_resource`) to load the serialized Keras model and vocabulary dictionary once per session for fast, low-latency predictions.
- **Custom Dark UI:** Styled with a custom lavender-and-plum dark theme designed for clean readability and responsive user interaction.

---

## Model Architecture & Training Pipeline

The classification model is implemented in TensorFlow/Keras and structured to capture sequential word dependencies while controlling overfitting:

| Component | Configuration / Details |
| :--- | :--- |
| **Vocabulary Size (`num_words`)** | `10,000` most frequent tokens (with Keras index offset `+3` and OOV token ID `2`) |
| **Sequence Length (`maxlen`)** | `150` tokens (`post` padding and `post` truncation) |
| **Embedding Layer** | Dense word representations mapping integer token IDs into continuous vector space |
| **Recurrent Layer** | `SimpleRNN` with `64` hidden units (`tanh` activation) |
| **Classification Head** | Fully connected `Dense(1, activation="sigmoid")` output layer |
| **Loss & Optimization** | Binary Cross-Entropy loss with `Adam` optimizer and dynamic learning rate scheduling |
| **Training Callbacks** | `ModelCheckpoint` (saving best validation weights) & `ReduceLROnPlateau` |

---

## Iterative Performance Progression

Rather than stopping at an initial baseline, the model underwent systematic hyperparameter and sequence-length tuning to resolve early underfitting and stabilize generalization:

- **Baseline Model (`57.0%` Test Accuracy):** Initial configuration suffered from limited sequence context and suboptimal learning dynamics.
- **Tuned Model (`75.0%` Test Accuracy):** Expanding sequence coverage to `150` tokens, scaling recurrent capacity to `64` units, refining batch size (`64`), and introducing `ReduceLROnPlateau` alongside `ModelCheckpoint` raised generalization accuracy across all `25,000` unseen test samples:
  - **Negative Class:** Precision `0.76` · Recall `0.73` · F1-Score `0.75`
  - **Positive Class:** Precision `0.74` · Recall `0.77` · F1-Score `0.76`
  - **Overall Test Accuracy:** `0.75` (`25,000` samples)

---

## Repository Structure

```text
sentiment_analysis-RNN/
├── app.py                        # Streamlit web application & inference pipeline
├── IMDb.ipynb                    # End-to-end training, evaluation & tuning notebook
├── imdbSimpleRnnModel.keras      # Serialized best-performing Keras RNN model
├── imdbWordIndex.json            # Token-to-index vocabulary mapping used at inference
├── requirements.txt              # Python runtime dependencies
└── README.md                     # Project documentation
