📘 Universal Sentiment Analyzer — Streamlit App

A powerful and flexible sentiment analysis tool that supports single text, batch text sentiment classification using either:

Pretrained Transformers (BERT-based)

Custom ML Models (TF-IDF + Logistic Regression)

Built with Streamlit, scikit-learn, and  HuggingFace Transformers.

🚀 Features
🔹 1. Two Analysis Modes

Single / Batch Text Input
Paste one or multiple lines of text and analyze their sentiment instantly.


🔹 2. Two Model Options
Option A — Pretrained Transformer (Best Accuracy)

Uses HuggingFace pipeline

Works with: distilbert-base-uncased-finetuned-sst-2-english

Requires transformers installed and internet for first download

Delivers positive/negative sentiments with confidence scores

Option B — Train Your Own Model

If your CSV contains a label column:

Trains TF-IDF + Logistic Regression

Shows:

Classification report

Confusion matrix

Test split performance

Predicts sentiment for entire dataset

Exports results as CSV

🔹 3. Auto Text Cleaning

Optional preprocessing:

Lowercasing

URL removal

Punctuation removal

Whitespace normalization

🔹 4. Intelligent Text-Column Detection

Automatically suggests text columns using:

Data type

Average string length

🔹 5. Visualizations

Bar chart of predictions

Confusion matrix (for ML model)

🔹 6. Downloadable Results

Export results as:

sentiment_results.csv

predictions.csv

predictions_with_labels.csv

📦 Installation
1. Clone the repo
git clone https://github.com/yourusername/universal-sentiment-analyzer.git
cd universal-sentiment-analyzer

2. Create a virtual environment
python -m venv venv
source venv/bin/activate  # (Linux/Mac)
venv\Scripts\activate     # (Windows)

3. Install dependencies
pip install -r requirements.txt


If you want to use the Transformer model:

pip install transformers

▶️ Run the App
streamlit run app.py


Then open the local URL shown in the terminal:

http://localhost:8501

📁 Project Structure
universal-sentiment-analyzer/
│
├── app.py               # Main Streamlit application
├── requirements.txt     # Required Python packages
├── README.md            # Documentation
└── models/              # Saved models (TF-IDF + LR)
