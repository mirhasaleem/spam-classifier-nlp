"""
SMS Spam Classification using Natural Language Processing
Email/SMS spam detection using Naive Bayes with TF-IDF vectorization
Dataset: SMS Spam Collection with 5,574 labeled messages
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import string
import warnings
from collections import Counter
import re

# NLP and ML libraries
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Scikit-learn components
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (classification_report, confusion_matrix, 
                           accuracy_score, precision_score, recall_score, f1_score)
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

# Download NLTK resources
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    print("Downloading NLTK resources...")
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')

# Suppress warnings
warnings.filterwarnings('ignore')

# Set visualization style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class SpamClassifier:
    """
    SMS/Email Spam Detection System using Natural Language Processing
    and Machine Learning (Naive Bayes Classifier)
    """
    
    def __init__(self, data_path='emails.csv'):
        """Initialize the spam classifier with data path"""
        self.data_path = data_path
        self.df = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.model = None
        self.vectorizer = None
        self.lemmatizer = WordNetLemmatizer()
        
        # Initialize stopwords
        self.stop_words = set(stopwords.words('english'))
        
    def load_data(self):
        """Load and explore the dataset"""
        print("="*60)
        print("LOADING SMS SPAM DATASET")
        print("="*60)
        
        try:
            # Load dataset
            self.df = pd.read_csv(self.data_path)
            
            print(f"✓ Dataset loaded successfully")
            print(f"✓ Dataset shape: {self.df.shape}")
            print(f"✓ Columns: {list(self.df.columns)}")
            
            # Display basic info
            print("\nDataset Info:")
            print(self.df.info())
            
            print("\nFirst 5 rows:")
            print(self.df.head())
            
            print("\nLast 5 rows:")
            print(self.df.tail())
            
            print("\nBasic Statistics:")
            print(self.df.describe())
            
        except FileNotFoundError:
            print(f"Error: File '{self.data_path}' not found.")
            print("Please ensure the file exists or provide the correct path.")
            return None
        
        return self.df
    
    def explore_data(self):
        """Explore and visualize the dataset"""
        if self.df is None:
            print("Error: Data not loaded. Call load_data() first.")
            return
        
        print("\n" + "="*60)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*60)
        
        # Check for missing values
        print("\n1. Missing Values:")
        print(self.df.isnull().sum())
        
        # Analyze spam vs ham distribution
        print("\n2. Spam/Ham Distribution:")
        spam_ham_counts = self.df['spam'].value_counts()
        print(spam_ham_counts)
        
        # Calculate percentages
        spam_percentage = (spam_ham_counts[1] / len(self.df)) * 100
        ham_percentage = (spam_ham_counts[0] / len(self.df)) * 100
        
        print(f"\nSpam percentage: {spam_percentage:.2f}%")
        print(f"Ham percentage: {ham_percentage:.2f}%")
        
        # Add message length column
        self.df['length'] = self.df['text'].apply(len)
        
        print("\n3. Message Length Statistics:")
        print(self.df['length'].describe())
        
        # Find longest message
        max_length_idx = self.df['length'].idxmax()
        print(f"\nLongest message (length: {self.df['length'].max()}):")
        print(f"{self.df.loc[max_length_idx, 'text'][:200]}...")
        
        # Separate spam and ham
        self.ham_df = self.df[self.df['spam'] == 0]
        self.spam_df = self.df[self.df['spam'] == 1]
        
        print(f"\nHam messages: {len(self.ham_df)}")
        print(f"Spam messages: {len(self.spam_df)}")
        
        # Visualizations
        self.plot_distributions()
        
        return self.df
    
    def plot_distributions(self):
        """Plot various distributions and visualizations"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. Spam/Ham count plot
        sns.countplot(x='spam', data=self.df, ax=axes[0, 0])
        axes[0, 0].set_title('Spam vs Ham Distribution', fontsize=14)
        axes[0, 0].set_xlabel('Category (0=Ham, 1=Spam)')
        axes[0, 0].set_ylabel('Count')
        axes[0, 0].set_xticklabels(['Ham', 'Spam'])
        
        # 2. Message length histogram
        self.df['length'].plot.hist(bins=50, ax=axes[0, 1])
        axes[0, 1].set_title('Message Length Distribution', fontsize=14)
        axes[0, 1].set_xlabel('Message Length')
        axes[0, 1].set_ylabel('Frequency')
        
        # 3. Spam vs Ham length comparison
        axes[0, 2].hist(self.ham_df['length'], bins=50, alpha=0.7, label='Ham', color='blue')
        axes[0, 2].hist(self.spam_df['length'], bins=50, alpha=0.7, label='Spam', color='red')
        axes[0, 2].set_title('Length Distribution: Spam vs Ham', fontsize=14)
        axes[0, 2].set_xlabel('Message Length')
        axes[0, 2].set_ylabel('Frequency')
        axes[0, 2].legend()
        
        # 4. Box plot of lengths
        boxplot_data = [self.ham_df['length'], self.spam_df['length']]
        axes[1, 0].boxplot(boxplot_data, labels=['Ham', 'Spam'])
        axes[1, 0].set_title('Message Length: Spam vs Ham (Box Plot)', fontsize=14)
        axes[1, 0].set_ylabel('Length')
        
        # 5. Word cloud would go here (requires wordcloud package)
        axes[1, 1].text(0.5, 0.5, 'Word Cloud\n(install wordcloud package)', 
                       ha='center', va='center', fontsize=12)
        axes[1, 1].set_title('Most Common Words', fontsize=14)
        axes[1, 1].axis('off')
        
        # 6. Top words frequency (simple bar chart)
        # Get most common words
        all_words = ' '.join(self.df['text']).lower().split()
        common_words = Counter(all_words).most_common(10)
        
        if common_words:
            words, counts = zip(*common_words)
            axes[1, 2].barh(range(len(words)), counts)
            axes[1, 2].set_yticks(range(len(words)))
            axes[1, 2].set_yticklabels(words)
            axes[1, 2].set_title('Top 10 Most Common Words', fontsize=14)
            axes[1, 2].set_xlabel('Frequency')
        
        plt.suptitle('SMS Spam Dataset Analysis', fontsize=18, y=1.02)
        plt.tight_layout()
        plt.show()
        
        # Additional plot: Length by category
        plt.figure(figsize=(10, 6))
        self.df.groupby('spam')['length'].plot(kind='kde', legend=True)
        plt.title('Message Length Distribution by Category', fontsize=16)
        plt.xlabel('Message Length')
        plt.ylabel('Density')
        plt.legend(['Ham', 'Spam'])
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def clean_text(self, text):
        """Clean and preprocess text"""
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and short words
        tokens = [word for word in tokens if word not in self.stop_words and len(word) > 2]
        
        # Lemmatize
        tokens = [self.lemmatizer.lemmatize(word) for word in tokens]
        
        return ' '.join(tokens)
    
    def preprocess_data(self, use_tfidf=True, max_features=5000):
        """Preprocess data and create feature vectors"""
        if self.df is None:
            print("Error: Data not loaded.")
            return
        
        print("\n" + "="*60)
        print("DATA PREPROCESSING")
        print("="*60)
        
        # Clean text data
        print("Cleaning text data...")
        self.df['clean_text'] = self.df['text'].apply(self.clean_text)
        
        # Prepare features and labels
        self.X = self.df['clean_text']
        self.y = self.df['spam']
        
        print(f"\nSample cleaned text:")
        print(f"Original: {self.df['text'].iloc[0][:100]}...")
        print(f"Cleaned: {self.df['clean_text'].iloc[0][:100]}...")
        
        # Choose vectorizer
        if use_tfidf:
            print("\nUsing TF-IDF Vectorizer...")
            self.vectorizer = TfidfVectorizer(
                max_features=max_features,
                stop_words='english',
                ngram_range=(1, 2)  # Use uni-grams and bi-grams
            )
        else:
            print("\nUsing Count Vectorizer...")
            self.vectorizer = CountVectorizer(
                max_features=max_features,
                stop_words='english',
                ngram_range=(1, 2)
            )
        
        # Transform text to feature vectors
        print("Transforming text to feature vectors...")
        X_vectorized = self.vectorizer.fit_transform(self.X)
        
        print(f"✓ Feature matrix shape: {X_vectorized.shape}")
        print(f"✓ Vocabulary size: {len(self.vectorizer.get_feature_names_out())}")
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X_vectorized, self.y, test_size=0.2, random_state=42, stratify=self.y
        )
        
        print(f"\n✓ Training set: {self.X_train.shape[0]} samples")
        print(f"✓ Test set: {self.X_test.shape[0]} samples")
        print(f"✓ Positive samples in training: {self.y_train.sum()} ({self.y_train.sum()/len(self.y_train)*100:.1f}%)")
        print(f"✓ Positive samples in test: {self.y_test.sum()} ({self.y_test.sum()/len(self.y_test)*100:.1f}%)")
        
        return X_vectorized, self.y
    
    def train_model(self, model_type='multinomial'):
        """Train the classification model"""
        if self.X_train is None:
            print("Error: Data not preprocessed.")
            return
        
        print("\n" + "="*60)
        print("MODEL TRAINING")
        print("="*60)
        
        # Choose model
        if model_type.lower() == 'multinomial':
            print("Using Multinomial Naive Bayes...")
            self.model = MultinomialNB(alpha=0.1)
        elif model_type.lower() == 'gaussian':
            print("Using Gaussian Naive Bayes...")
            self.model = GaussianNB()
        else:
            print("Using Multinomial Naive Bayes (default)...")
            self.model = MultinomialNB(alpha=0.1)
        
        # Train model
        print("Training model...")
        self.model.fit(self.X_train, self.y_train)
        
        # Training accuracy
        train_accuracy = self.model.score(self.X_train, self.y_train)
        print(f"✓ Training accuracy: {train_accuracy:.4f}")
        
        return self.model
    
    def evaluate_model(self):
        """Evaluate model performance"""
        if self.model is None:
            print("Error: Model not trained.")
            return
        
        print("\n" + "="*60)
        print("MODEL EVALUATION")
        print("="*60)
        
        # Make predictions
        y_pred_train = self.model.predict(self.X_train)
        y_pred_test = self.model.predict(self.X_test)
        
        # Calculate metrics
        train_accuracy = accuracy_score(self.y_train, y_pred_train)
        test_accuracy = accuracy_score(self.y_test, y_pred_test)
        precision = precision_score(self.y_test, y_pred_test)
        recall = recall_score(self.y_test, y_pred_test)
        f1 = f1_score(self.y_test, y_pred_test)
        
        print(f"Training Accuracy: {train_accuracy:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        
        # Confusion Matrix
        print("\nConfusion Matrix (Test Set):")
        cm = confusion_matrix(self.y_test, y_pred_test)
        self.plot_confusion_matrix(cm)
        
        # Classification Report
        print("\nClassification Report (Test Set):")
        print(classification_report(self.y_test, y_pred_test, 
                                  target_names=['Ham', 'Spam']))
        
        # Cross-validation
        print("\nCross-Validation Scores:")
        cv_scores = cross_val_score(self.model, self.X_train, self.y_train, cv=5)
        print(f"CV Scores: {cv_scores}")
        print(f"Mean CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        metrics = {
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std()
        }
        
        return metrics
    
    def plot_confusion_matrix(self, cm):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Ham', 'Spam'], 
                   yticklabels=['Ham', 'Spam'])
        plt.title('Confusion Matrix', fontsize=16)
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        plt.show()
    
    def predict(self, messages):
        """Predict if messages are spam or ham"""
        if self.model is None or self.vectorizer is None:
            print("Error: Model or vectorizer not initialized.")
            return
        
        print("\n" + "="*60)
        print("MAKING PREDICTIONS")
        print("="*60)
        
        # Clean input messages
        cleaned_messages = [self.clean_text(msg) for msg in messages]
        
        # Vectorize
        message_vectors = self.vectorizer.transform(cleaned_messages)
        
        # Make predictions
        predictions = self.model.predict(message_vectors)
        probabilities = self.model.predict_proba(message_vectors)
        
        # Display results
        print("\nPredictions:")
        for i, (msg, pred, prob) in enumerate(zip(messages, predictions, probabilities)):
            category = "SPAM" if pred == 1 else "HAM"
            confidence = prob[1] if pred == 1 else prob[0]
            
            print(f"\n{i+1}. Message: {msg[:80]}...")
            print(f"   Prediction: {category}")
            print(f"   Confidence: {confidence:.2%}")
            print(f"   Probabilities - Ham: {prob[0]:.2%}, Spam: {prob[1]:.2%}")
        
        return predictions, probabilities
    
    def analyze_features(self, top_n=20):
        """Analyze most important features for classification"""
        if self.model is None or self.vectorizer is None:
            print("Error: Model or vectorizer not initialized.")
            return
        
        print("\n" + "="*60)
        print("FEATURE ANALYSIS")
        print("="*60)
        
        # Get feature names
        feature_names = self.vectorizer.get_feature_names_out()
        
        # Get feature importance (log probabilities)
        if hasattr(self.model, 'feature_log_prob_'):
            # For Naive Bayes models
            spam_log_prob = self.model.feature_log_prob_[1]  # Spam class
            ham_log_prob = self.model.feature_log_prob_[0]   # Ham class
            
            # Calculate difference (higher = more indicative of spam)
            feature_importance = spam_log_prob - ham_log_prob
            
            # Get top features for spam and ham
            top_spam_indices = np.argsort(feature_importance)[-top_n:][::-1]
            top_ham_indices = np.argsort(feature_importance)[:top_n]
            
            print("\nTop Spam Indicators:")
            for idx in top_spam_indices:
                print(f"  {feature_names[idx]}: {feature_importance[idx]:.4f}")
            
            print("\nTop Ham Indicators:")
            for idx in top_ham_indices:
                print(f"  {feature_names[idx]}: {feature_importance[idx]:.4f}")
            
            # Visualize top features
            self.plot_top_features(feature_names, feature_importance, top_n)
        
        return feature_names
    
    def plot_top_features(self, feature_names, feature_importance, top_n=15):
        """Plot top features for spam and ham"""
        # Get top spam and ham features
        top_spam_idx = np.argsort(feature_importance)[-top_n:][::-1]
        top_ham_idx = np.argsort(feature_importance)[:top_n][::-1]
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        
        # Plot spam indicators
        spam_features = [feature_names[i] for i in top_spam_idx]
        spam_scores = [feature_importance[i] for i in top_spam_idx]
        
        axes[0].barh(range(len(spam_features)), spam_scores)
        axes[0].set_yticks(range(len(spam_features)))
        axes[0].set_yticklabels(spam_features)
        axes[0].set_title(f'Top {top_n} Spam Indicators', fontsize=14)
        axes[0].set_xlabel('Spam Score (log prob difference)')
        axes[0].invert_yaxis()
        
        # Plot ham indicators
        ham_features = [feature_names[i] for i in top_ham_idx]
        ham_scores = [feature_importance[i] for i in top_ham_idx]
        
        axes[1].barh(range(len(ham_features)), ham_scores)
        axes[1].set_yticks(range(len(ham_features)))
        axes[1].set_yticklabels(ham_features)
        axes[1].set_title(f'Top {top_n} Ham Indicators', fontsize=14)
        axes[1].set_xlabel('Ham Score (log prob difference)')
        axes[1].invert_yaxis()
        
        plt.suptitle('Feature Importance for Spam Detection', fontsize=16, y=1.02)
        plt.tight_layout()
        plt.show()
    
    def run_pipeline(self, use_tfidf=True, model_type='multinomial'):
        """Run complete pipeline"""
        print("="*70)
        print("SMS SPAM CLASSIFICATION PIPELINE")
        print("="*70)
        
        # Step 1: Load data
        print("\n[STEP 1] Loading data...")
        self.load_data()
        
        # Step 2: Explore data
        print("\n[STEP 2] Exploring data...")
        self.explore_data()
        
        # Step 3: Preprocess data
        print("\n[STEP 3] Preprocessing data...")
        self.preprocess_data(use_tfidf=use_tfidf)
        
        # Step 4: Train model
        print("\n[STEP 4] Training model...")
        self.train_model(model_type=model_type)
        
        # Step 5: Evaluate model
        print("\n[STEP 5] Evaluating model...")
        metrics = self.evaluate_model()
        
        # Step 6: Analyze features
        print("\n[STEP 6] Analyzing features...")
        self.analyze_features(top_n=15)
        
        # Step 7: Make sample predictions
        print("\n[STEP 7] Making sample predictions...")
        test_messages = [
            "Congratulations! You've won a $1000 Walmart gift card. Call 555-1234 to claim.",
            "Hi John, are we still meeting for lunch tomorrow at 1 PM?",
            "URGENT: Your bank account has been compromised. Click here to secure: bit.ly/fakebank",
            "Hey, don't forget to bring the documents to the meeting today.",
            "FREE VIAGRA!!! Limited time offer. Order now at ourwebsite.com"
        ]
        
        self.predict(test_messages)
        
        print("\n" + "="*70)
        print("PIPELINE COMPLETE!")
        print("="*70)
        
        return metrics


def main():
    """Main execution function"""
    # Initialize classifier
    classifier = SpamClassifier(data_path='emails.csv')
    
    # Run complete pipeline
    metrics = classifier.run_pipeline(
        use_tfidf=True,
        model_type='multinomial'
    )
    
    # Interactive testing
    print("\n" + "="*60)
    print("INTERACTIVE TESTING")
    print("="*60)
    
    while True:
        print("\nEnter a message to check if it's spam or ham (or 'quit' to exit):")
        user_input = input("> ")
        
        if user_input.lower() == 'quit':
            break
        
        if user_input.strip():
            predictions, probabilities = classifier.predict([user_input])
            
            print(f"\nResult: {'SPAM' if predictions[0] == 1 else 'HAM'}")
            print(f"Confidence: {max(probabilities[0]):.2%}")
        
        else:
            print("Please enter a message.")
    
    print("\nThank you for using the Spam Classifier!")


if __name__ == "__main__":
    print("SMS/Email Spam Classification System")
    print("Note: Make sure you have installed the required packages:")
    print("pip install pandas numpy matplotlib seaborn scikit-learn nltk")
    
    try:
        main()
    except Exception as e:
        print(f"\nError occurred: {e}")
        print("\nTroubleshooting tips:")
        print("1. Ensure 'emails.csv' is in the current directory")
        print("2. Install NLTK: pip install nltk")
        print("3. Run NLTK downloads: python -c \"import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')\"")