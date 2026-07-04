# CineClassify AI 🎬
### *Dynamic Movie Genre Classification & Explainable AI Portal*

CineClassify AI is a professional, full-stack machine learning web application that predicts movie genres from plot summaries or movie titles. It features a modern, responsive user interface and implements a **dual-engine architecture** (Offline Classical Machine Learning & Online Generative AI) with **Explainable AI (XAI)** to highlight exactly which words influenced the classification decisions.

---

## 🌟 Key Features

1. **Interactive Glassmorphic Welcome Screen**: A premium landing page featuring a curated gallery of iconic Hollywood and Bollywood movies. Clicking any poster instantly pre-fills and analyzes the movie.
2. **Dynamic Title Search (Hollywood & Bollywood)**: Enter only the title of *any* movie. The backend dynamically queries Wikipedia (with no API keys required) to retrieve official release data, posters, and plot summaries in real time, or leverages official TMDB metadata.
3. **Explainable AI (XAI) Word Highlighting**: Demonstrates mathematical interpretability. The interface highlights specific plot words that contributed most to the local model's decision boundary by evaluating input TF-IDF weights against multiclass SVM coefficients.
4. **Dual Engine Execution**:
   - **Offline ML Engine**: Runs a high-performance scikit-learn Linear Support Vector Machine (SVM) locally, returning predictions and full class-probability margins in milliseconds.
   - **Dynamic Generative AI Engine**: Leverages Google Gemini API (zero-shot) to categorize summaries against *custom, user-defined genres* (e.g. "Space Opera", "Neo-noir", "Techno-thriller") and provides a thematic description.
5. **Aesthetic Visualizations**: Glowing, animated bar graphs mapping confidence percentages for all genres, complete with custom styled fallback cards for missing poster images.

---

## 🛠️ Tech Stack

- **Backend**: Python, Flask, Scikit-learn, Joblib, NumPy, Pandas
- **Frontend**: HTML5, Vanilla CSS (Glassmorphism & custom variables), Vanilla JavaScript (async APIs & DOM management)
- **Data Integrations**: Wikipedia API (Open lookup), TMDB API (Optional metadata enhancement), Google Gemini API (Optional generative classification)

---

## 📂 System Architecture

```
                       +----------------------------------+
                       |           User Interface         |
                       |  (Movie Title or Plot Summary)   |
                       +----------------+-----------------+
                                        |
                                        v
                       +----------------+-----------------+
                       |         Flask Web Server         |
                       +-------+------------------+-------+
                               |                  |
              [If Movie Title] |                  | [If Manual Plot]
                               v                  |
        +----------------------+-------+          |
        | Wikipedia Scraper/TMDB API   |          |
        | (Fetches plot, poster, year) |          |
        +----------------------+-------+          |
                               |                  |
                               +--------+---------+
                                        |
                                        v
                       +----------------+-----------------+
                       |         Engine Router            |
                       +-------+------------------+-------+
                               |                  |
                 [Offline SVM] |                  | [Dynamic Generative AI]
                               v                  v
         +---------------------+-----+   +--------+----------------+
         |  TF-IDF Vectorizer        |   | Google Gemini API       |
         |  Linear SVM Classifier    |   | (Zero-shot JSON model)  |
         |  XAI Matrix Coefficient   |   +--------+----------------+
         +-------------+-------------+            |
                       |                          |
                       +------------+-------------+
                                    |
                                    v
                       +------------+-------------+
                       |      Rendered Results    |
                       | (Confidence bars, poster,|
                       |    highlighted words)    |
                       +--------------------------+
```

---

## 🚀 Quick Start Guide

### 1. Prerequisites
Ensure you have Python 3.8+ installed. 

### 2. Clone the Repository & Install Dependencies
Navigate to the directory and run:
```bash
# Create a virtual environment
python -m venv .venv

# Activate the virtual environment
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Re-train the Model (Optional)
To re-generate the TF-IDF vectorizer and SVM weights supporting probability estimation:
```bash
python train-model.py
```
This writes the serialized models into the `/models` folder.

### 4. Run the Web Application
Start the Flask dev server:
```bash
python app.py
```
Open **`http://127.0.0.1:5000/`** in your web browser.

---

## ⚙️ Configuration & API Settings

Click the **Settings Icon** in the top navigation bar to configure optional API Keys. They are saved entirely in your browser's local storage (`localStorage`) for privacy and security:

- **Google Gemini API Key**: Enables the **Dynamic AI** toggle, allowing zero-shot custom-genre categorization and theme explanations. You can get a free key from Google AI Studio.
- **TMDB API Key**: Enables higher-resolution, official movie posters and metadata from The Movie Database.
