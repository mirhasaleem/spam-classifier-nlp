## SMS / Email Spam Classifier (Naive Bayes, NLP)

This project builds an **SMS/Email spam detection system** using **Natural Language Processing (NLP)** and a **Naive Bayes classifier**.  
It includes both an interactive Jupyter notebook and a reusable Python module (`spam_classifier.py`) that can be run from the command line.

### Project Structure

- **`Project 6 - Spam Classifier using Naive Bayes.ipynb`**: Exploratory notebook with data analysis, model building, and visualizations.
- **`spam_classifier.py`**: Python script containing the `SpamClassifier` class and a CLI-style `main()` pipeline.
- **`emails.csv`**: Dataset of labeled SMS/Email messages (`spam` vs `ham`).
- **`requirements.txt`**: Python dependencies for this project.

### Dataset

The classifier expects a CSV file named **`emails.csv`** in the project root with at least:

- **`text`**: the raw message content.
- **`spam`**: label (`1` for spam, `0` for ham).

By default, `SpamClassifier(data_path='emails.csv')` will load this file.

### Environment Setup

1. **Create and activate a virtual environment** (recommended):

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

2. **Install dependencies**:

```bash
pip install -r requirements.txt
```

3. **Download NLTK resources (first run only)**  
The script will try to download these automatically if missing, but you can also do it manually:

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
```

### Running the Full Pipeline (Script)

From the project directory:

```bash
python spam_classifier.py
```

This will:

- Load and inspect `emails.csv`.
- Perform exploratory data analysis and visualizations.
- Clean and preprocess text (lowercasing, removing punctuation, stopwords, lemmatization).
- Vectorize text using **TF‑IDF** (default) or CountVectorizer.
- Train a **Multinomial Naive Bayes** spam classifier.
- Evaluate the model (accuracy, precision, recall, F1, confusion matrix, cross‑validation).
- Analyze important features for spam vs ham.
- Run sample predictions on a few example messages.
- Enter an **interactive loop** where you can type your own messages and see spam/ham predictions with confidence scores.

To exit the interactive loop, type:

```text
quit
```

### Using the `SpamClassifier` in Your Own Code

You can also import and use the classifier programmatically:

```python
from spam_classifier import SpamClassifier

clf = SpamClassifier(data_path="emails.csv")
clf.load_data()
clf.explore_data()
clf.preprocess_data(use_tfidf=True)
clf.train_model(model_type="multinomial")
metrics = clf.evaluate_model()

preds, probs = clf.predict([
    "Congratulations! You've won a prize!",
    "Hey, are we still on for tomorrow?"
])
```

### Running the Notebook

To explore the analysis and visualizations interactively:

```bash
jupyter notebook "Project 6 - Spam Classifier using Naive Bayes.ipynb"
```

If you are committing to GitHub, it is recommended to **clear notebook outputs** before pushing (done once already, but you can repeat using Jupyter or `nbconvert` if needed).

### Notes

- The project uses basic visualizations via **matplotlib** and **seaborn**.
- NLTK stopwords and lemmatization are used to improve text normalization.
- The design focuses on clarity and educational value, making it easy to extend with other models or vectorizers.


