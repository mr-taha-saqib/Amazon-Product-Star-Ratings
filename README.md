# Predicting Amazon Product Star Ratings from Review Text and Metadata

## 📌 Project Overview
This project aims to predict Amazon product star ratings (1–5) using review text and additional metadata such as helpfulness scores and timestamps.  
The task is framed as a **multi-class classification problem** and solved using both **traditional machine learning models** and a **deep learning approach (LSTM)**.

Dataset: [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) (Reviews.csv)

---

## 📂 Table of Contents
1. [Introduction](#-introduction)  
2. [Data Preprocessing & Exploration](#-data-preprocessing--exploration)  
3. [Feature Engineering](#-feature-engineering)  
4. [Traditional Machine Learning Models](#-traditional-machine-learning-models)  
5. [Deep Learning Model (LSTM)](#-deep-learning-model-lstm)  
6. [Evaluation & Comparison](#-evaluation--comparison)  
7. [Code & Report Quality](#-code--report-quality)  
8. [Conclusion](#-conclusion)  
9. [References](#-references)  

---

## 🔍 Introduction
The goal of this project is to estimate a product's star rating from customer reviews and metadata.  
We compare **Logistic Regression**, **Random Forest**, and an **LSTM neural network**, analyzing their performance across metrics such as **accuracy, precision, recall, and F1-score**.  

---

## 🛠️ Data Preprocessing & Exploration
- **Handling Missing Values**: Removed incomplete and inconsistent rows.  
- **Text Preprocessing**: Lowercasing, punctuation removal, tokenization, stopword removal, lemmatization.  
- **EDA**:  
  - Skewed distribution towards 5-star ratings (class imbalance).  
  - Word clouds for positive vs. negative reviews.  
  - Correlation analysis of numerical features.  

---

## ⚙️ Feature Engineering
- **Text Vectorization**: TF-IDF (top 5000 terms).  
- **Numerical Standardization**: Z-score normalization for `HelpfulnessNumerator`, `HelpfulnessDenominator`, and `Time`.  

---

## 🤖 Traditional Machine Learning Models
1. **Logistic Regression**  
   - Multi-class (one-vs-rest).  
   - Biased towards frequent classes (5-star).  
   - Accuracy: ~0.69  

2. **Random Forest**  
   - Better handling of imbalanced data.  
   - Improved predictions for minority classes.  
   - Accuracy: ~0.73  

---

## 🧠 Deep Learning Model (LSTM)
- **Architecture**:  
  - Embedding Layer (128-dim vectors)  
  - LSTM Layer  
  - Dropout (0.5)  
  - Dense Softmax Output  
- **Training**:  
  - Loss: Sparse Categorical Crossentropy  
  - Optimizer: Adam  
  - Early stopping applied  
- **Performance**:  
  - Accuracy: ~0.74  
  - Stronger generalization, especially for minority classes  

---

## 📊 Evaluation & Comparison
| Model               | Accuracy | Key Observations |
|----------------------|----------|------------------|
| Logistic Regression  | ~0.69    | Fast, interpretable, biased towards dominant classes |
| Random Forest        | ~0.73    | Balanced across classes, fewer misclassifications |
| LSTM Neural Network  | ~0.74    | Best overall, captures semantic meaning of text |

- Logistic Regression slightly underfit.  
- Random Forest performed well but risked overfitting.  
- LSTM generalized best with proper regularization (dropout + early stopping).  

---

## 📑 Code & Report Quality
- Jupyter Notebook is well-documented and modular.  
- Visualizations include confusion matrices, word clouds, and performance plots.  
- Results presented in clear tables with commentary.  

---

## ✅ Conclusion
This project demonstrates the effectiveness of combining **NLP techniques, ML models, and deep learning** for review-based star rating prediction.  
The **LSTM model** achieved the best performance, though improvements such as **oversampling, hyperparameter tuning, and pre-trained embeddings (e.g., GloVe)** could further enhance results.  

---

## 📚 References
- McAuley, J., & Leskovec, J. (2013). *From amateurs to connoisseurs: Modeling the evolution of user expertise through online reviews.* WWW.  
- [Scikit-learn Documentation](https://scikit-learn.org/)  
- [Keras Documentation](https://keras.io/)  
- [NLTK Documentation](https://www.nltk.org/)  
