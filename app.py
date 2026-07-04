from flask import Flask, request, jsonify, render_template
import joblib
import os
import time
import urllib.request
import urllib.parse
import json
import re
import numpy as np

app = Flask(__name__)

# --- Define paths relative to the current script's directory ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
VECTORIZER_PATH = os.path.join(MODELS_DIR, 'tfidf_vectorizer.joblib')
MODEL_PATH = os.path.join(MODELS_DIR, 'genre_predictor_model.joblib')

# Global variables to store the loaded model and vectorizer
tfidf_vectorizer = None
model = None


def load_assets():
    """Loads the saved TF-IDF Vectorizer and ML model, with robust path checks."""
    global tfidf_vectorizer, model

    # Check if the model files actually exist
    if not os.path.exists(VECTORIZER_PATH) or not os.path.exists(MODEL_PATH):
        print("--- WARNING: ASSETS MISSING ---")
        print(f"Required files not found in: {MODELS_DIR}/")
        print("Please ensure you have successfully run 'python train-model.py'.")
        return

    try:
        # Load the vectorizer
        tfidf_vectorizer = joblib.load(VECTORIZER_PATH)
        # Load the trained model
        model = joblib.load(MODEL_PATH)
        print("Successfully loaded model and vectorizer for deployment.")

    except Exception as e:
        print(f"An unexpected error occurred while loading assets: {e}")
        tfidf_vectorizer = None
        model = None


# Load assets when the application starts
load_assets()


# --- HTML Template Routes ---
@app.route('/')
def home():
    """Renders the landing page with interactive movie showcase."""
    return render_template('landing.html')


@app.route('/predict-portal')
def predictor_portal():
    """Renders the main prediction application screen."""
    return render_template('predictor.html')


# --- API Endpoints ---
@app.route('/api/search-movie', methods=['GET'])
def search_movie():
    """
    Searches for a movie details dynamically.
    First checks if the user provided a TMDB API Key in headers (to query TMDB).
    Otherwise, falls back to a free, keyless search on Wikipedia to retrieve
    the official plot summary, title, year, and poster image.
    """
    title = request.args.get('title', '').strip()
    if not title:
        return jsonify({'error': 'No movie title provided.'}), 400

    tmdb_key = request.headers.get('X-TMDB-Key', '').strip()

    # --- Option 1: TMDB API Search ---
    if tmdb_key:
        try:
            encoded_title = urllib.parse.quote(title)
            search_url = f"https://api.themoviedb.org/3/search/movie?api_key={tmdb_key}&query={encoded_title}&language=en-US"
            
            req = urllib.request.Request(search_url, headers={'User-Agent': 'CineClassifyAI/1.0'})
            with urllib.request.urlopen(req) as response:
                data = json.loads(response.read().decode('utf-8'))
                
            results = data.get('results', [])
            if results:
                best_match = results[0]
                release_date = best_match.get('release_date', '')
                year = release_date.split('-')[0] if release_date else ''
                
                poster_path = best_match.get('poster_path', '')
                poster_url = f"https://image.tmdb.org/t/p/w500{poster_path}" if poster_path else ""
                
                original_lang = best_match.get('original_language', '')
                industry = "Bollywood" if original_lang == 'hi' else "Hollywood"

                return jsonify({
                    'title': best_match.get('title', ''),
                    'year': year,
                    'plot': best_match.get('overview', ''),
                    'poster': poster_url,
                    'industry': industry,
                    'source': 'TMDB API'
                })
        except Exception as e:
            app.logger.warning(f"TMDB query failed, falling back to Wikipedia: {e}")

    # --- Option 2: Wikipedia Search (Fallback, No API Key Required) ---
    try:
        # Step 1: Search Wikipedia articles for "<title> movie"
        search_query = f"{title} movie"
        encoded_query = urllib.parse.quote(search_query)
        search_url = f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={encoded_query}&format=json"
        
        req = urllib.request.Request(
            search_url,
            headers={'User-Agent': 'CineClassifyAI/1.0 (contact: info@cineclassify.ai)'}
        )
        with urllib.request.urlopen(req) as response:
            search_data = json.loads(response.read().decode('utf-8'))
            
        search_results = search_data.get("query", {}).get("search", [])
        if not search_results:
            return jsonify({'error': f'No matching movie found for "{title}" on Wikipedia.'}), 404
            
        best_match_title = search_results[0]["title"]
        
        # Step 2: Fetch Page details (extract, thumbnail/poster)
        encoded_title = urllib.parse.quote(best_match_title)
        detail_url = f"https://en.wikipedia.org/w/api.php?action=query&titles={encoded_title}&prop=pageimages|extracts&exintro&explaintext&format=json&pithumbsize=500"
        
        req_detail = urllib.request.Request(
            detail_url,
            headers={'User-Agent': 'CineClassifyAI/1.0 (contact: info@cineclassify.ai)'}
        )
        with urllib.request.urlopen(req_detail) as response_detail:
            detail_data = json.loads(response_detail.read().decode('utf-8'))
            
        pages = detail_data.get("query", {}).get("pages", {})
        for page_id, page_info in pages.items():
            if page_id == "-1":
                return jsonify({'error': f'Failed to retrieve details for "{best_match_title}"'}), 404
                
            wiki_title = page_info.get("title", "")
            plot = page_info.get("extract", "")
            thumbnail_url = page_info.get("thumbnail", {}).get("source", "")
            
            # Clean up Wikipedia title formatting, e.g. "Inception (film)" -> "Inception"
            clean_title = re.sub(r'\s*\([^)]*\)', '', wiki_title).strip()
            
            # Try to extract the release year using Regex looking for (19XX or 20XX) in title/plot
            year_match = re.search(r'\b(19\d\d|20\d\d)\b', wiki_title)
            if not year_match:
                year_match = re.search(r'\b(19\d\d|20\d\d)\b', plot[:400]) # Look in introductory text
            year = year_match.group(1) if year_match else ""
            
            # Estimate Hollywood / Bollywood industry from text signals
            plot_lower = plot.lower()
            title_lower = wiki_title.lower()
            bollywood_signals = [
                "bollywood", "hindi-language", "hindi language", "indian film", "indian cinema",
                "telugu-language", "telugu language", "tamil-language", "tamil language",
                "malayalam-language", "kannada-language", "marathi-language", "bengali-language",
                "india", "indian", "tollywood", "kollywood", "hindi", "telugu", "tamil", "bengali",
                "punjabi", "malayalam", "kannada", "marathi", "bhojpuri", "urdu language", "hindi cinema"
            ]
            if any(sig in plot_lower or sig in title_lower for sig in bollywood_signals):
                industry = "Bollywood"
            else:
                industry = "Hollywood"

            return jsonify({
                'title': clean_title,
                'year': year,
                'plot': plot,
                'poster': thumbnail_url,
                'industry': industry,
                'source': 'Wikipedia API'
            })

    except Exception as e:
        app.logger.error(f"Wikipedia search error: {e}")
        return jsonify({'error': f'Internal server lookup error: {str(e)}'}), 500


@app.route('/api/predict', methods=['POST'])
def predict_genre():
    """
    Endpoint to predict movie genre. Supports:
    1. Local Engine: TF-IDF + SVC (supports relative confidence, feature highlighting)
    2. Dynamic AI Engine: LLM Zero-shot classification using Gemini API (with key in headers)
    """
    try:
        data = request.get_json(force=True)
    except Exception:
        return jsonify({'error': 'Invalid JSON request payload.'}), 400

    plot_summary = data.get('plot_summary', '').strip()
    engine = data.get('engine', 'local').strip()

    if not plot_summary:
        return jsonify({'error': 'No plot_summary provided.'}), 400

    # --- 1. Dynamic Generative AI Engine ---
    if engine == 'dynamic':
        gemini_key = request.headers.get('X-Gemini-Key', '').strip()
        if not gemini_key:
            return jsonify({'error': 'Google Gemini API Key is required for Dynamic AI. Set it in Settings.'}), 400

        custom_genres = data.get('custom_genres', ["Action", "Comedy", "Drama", "Fantasy", "Horror", "Romance", "Sci-Fi", "Thriller"])
        genres_str = ", ".join(custom_genres)

        try:
            # Call Google Gemini API directly using urllib
            gemini_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={gemini_key}"
            
            prompt = f"""You are a professional film studies AI classifier. Your task is to analyze the plot summary of a movie and map it into the target list of genres.

Plot Summary:
"{plot_summary}"

Target Genre Set (strictly classify into these categories):
[{genres_str}]

Analyze the theme, tone, and character dynamics.
You must return a JSON response matching the following structure:
{{
  "primary_genre": "The single most dominant genre from the target set",
  "confidences": [
    {{"genre": "GenreName1", "confidence": 0.85}},
    {{"genre": "GenreName2", "confidence": 0.15}}
  ],
  "explanation": "A 1-2 sentence explanation connecting specific plot themes to the classification decision.",
  "key_themes": ["theme1", "theme2", "theme3"]
}}
Ensure the sum of all confidences is 1.0. Use EXACT spelling from the Target Genre Set for the keys. Return only clean JSON."""

            gemini_payload = {
                "contents": [{
                    "parts": [{"text": prompt}]
                }],
                "generationConfig": {
                    "responseMimeType": "application/json"
                }
            }

            req = urllib.request.Request(
                gemini_url,
                method='POST',
                headers={'Content-Type': 'application/json'},
                data=json.dumps(gemini_payload).encode('utf-8')
            )

            with urllib.request.urlopen(req) as response:
                gemini_data = json.loads(response.read().decode('utf-8'))

            # Parse structural text response from Gemini response
            text_response = gemini_data['candidates'][0]['content']['parts'][0]['text']
            parsed_result = json.loads(text_response)

            return jsonify({
                'plot_summary': plot_summary,
                'predicted_genre': parsed_result.get('primary_genre', 'Unknown'),
                'confidences': parsed_result.get('confidences', []),
                'explanation': parsed_result.get('explanation', ''),
                'key_themes': parsed_result.get('key_themes', []),
                'engine': 'Dynamic Generative AI (Gemini)'
            })

        except Exception as e:
            app.logger.error(f"Gemini API request failed: {e}")
            return jsonify({'error': f'Generative AI service error: {str(e)}'}), 500

    # --- 2. Local Machine Learning Engine (TF-IDF + Logistic Regression Hybrid) ---
    else:
        if model is None or tfidf_vectorizer is None:
            return jsonify({'error': 'Local model assets not loaded. Run train-model.py first.'}), 500

        try:
            # 1. Base prediction using Local Logistic Regression Model
            summary_tfidf = tfidf_vectorizer.transform([plot_summary])
            probabilities = model.predict_proba(summary_tfidf)[0]
            classes = list(model.classes_)
            
            # Map classes to float probabilities
            genre_probs = {c: float(p) for c, p in zip(classes, probabilities)}

            # 2. Hybrid Genre Keyword Booster
            # Boost genre confidence based on direct keyword matching in the intro text (first 400 chars)
            search_text = plot_summary.lower()[:400]
            genre_keywords = {
                "Action": ["action", "martial arts", "superhero", "explosive", "vigilante", "stunt", "heist", "chases"],
                "Comedy": ["comedy", "comedic", "hilarious", "humor", "slacker", "spoof", "funny", "laugh"],
                "Drama": ["drama", "dramatic", "tragedy", "biographical", "coming-of-age", "melodrama"],
                "Fantasy": ["fantasy", "magical", "wizards", "dragons", "mythical", "elves", "magic"],
                "Horror": ["horror", "slasher", "demon", "zombies", "ghosts", "haunted", "terrifying", "paranormal", "scary"],
                "Romance": ["romance", "romantic", "love story", "lovers", "boyfriend", "girlfriend", "falling in love"],
                "Sci-Fi": ["sci-fi", "science fiction", "space travel", "alien", "spaceship", "time traveler", "futuristic", "cyberpunk", "clones"],
                "Thriller": ["thriller", "suspense", "serial killer", "hostage", "bombs", "spy", "conspiracy", "espionage"],
                "Crime": ["crime", "heist", "gangsters", "mafia", "detective", "police officer", "robbery", "criminal", "undercover"],
                "Animation": ["animation", "animated", "cartoon", "anime", "pixar"],
                "Mystery": ["mystery", "sleuth", "locked-room", "forensics", "uncover the truth", "disappearance", "murder mystery"],
                "Adventure": ["adventure", "expedition", "explorer", "archeologist", "quest", "treasure", "journey"],
                "Family": ["family", "children", "whimsical", "nanny", "bakery", "heartwarming", "kids"]
            }
            
            boosts = {c: 0.0 for c in classes}
            found_boost = False
            
            for genre, keywords in genre_keywords.items():
                if genre in classes:
                    for kw in keywords:
                        if re.search(r'\b' + re.escape(kw) + r'\b', search_text):
                            if kw == genre.lower() or kw == "science fiction":
                                boosts[genre] += 0.9  # Strong direct boost
                            else:
                                boosts[genre] += 0.35  # Secondary boost
                            found_boost = True
            
            if found_boost:
                for genre, boost in boosts.items():
                    genre_probs[genre] += boost

            # Re-normalize probabilities
            total_prob = sum(genre_probs.values())
            if total_prob > 0:
                genre_probs = {c: p / total_prob for c, p in genre_probs.items()}

            # Primary predicted genre (highest probability)
            predicted_class = max(genre_probs, key=genre_probs.get)
            
            confidences = [
                {'genre': c, 'confidence': p}
                for c, p in genre_probs.items()
            ]

            # Explainable AI: Identify keyword feature weights contributing to the predicted class
            highlights = get_lr_word_contributions(tfidf_vectorizer, model, plot_summary, predicted_class)

            return jsonify({
                'plot_summary': plot_summary,
                'predicted_genre': predicted_class,
                'confidences': confidences,
                'highlights': highlights,
                'engine': 'Local Hybrid Classifier Engine'
            })

        except Exception as e:
            app.logger.error(f"Prediction error: {e}")
            return jsonify({'error': 'An internal error occurred during local prediction.'}), 500


def get_lr_word_contributions(vectorizer, lr_model, plot_text, predicted_class):
    """
    Computes mathematical word contributions for a multiclass Logistic Regression model.
    Contribution score = word's TF-IDF weight * logistic regression class coefficient.
    """
    try:
        classes = list(lr_model.classes_)
        if predicted_class not in classes:
            return []
        class_idx = classes.index(predicted_class)

        # Get TF-IDF vector representation of input text
        tfidf_vec = vectorizer.transform([plot_text]).toarray()[0]

        # Get coefficients for the predicted class
        # lr_model.coef_ shape is (n_classes, n_features)
        coef = lr_model.coef_[class_idx]

        # Tokenize document words cleanly to match vocabulary
        words_in_text = re.findall(r'\b\w+\b', plot_text.lower())
        
        word_scores = {}
        for word in words_in_text:
            if word in vectorizer.vocabulary_:
                vocab_idx = vectorizer.vocabulary_[word]
                tfidf_val = tfidf_vec[vocab_idx]
                
                # Weight contribution is TF-IDF * class coefficient weight
                if tfidf_val > 0:
                    weight = tfidf_val * coef[vocab_idx]
                    if weight > 0:  # Only count words that positively contribute to predicted class
                        word_scores[word] = float(weight)

        # Retrieve top 7 highest contributing words
        sorted_scores = sorted(word_scores.items(), key=lambda x: x[1], reverse=True)[:7]
        return [{'word': w, 'weight': s} for w, s in sorted_scores]

    except Exception as e:
        print(f"XAI calculation failed: {e}")
        return []


if __name__ == '__main__':
    print("--- Flask App Ready ---")
    print("Web App running on: http://127.0.0.1:5000/")
    app.run(debug=True)