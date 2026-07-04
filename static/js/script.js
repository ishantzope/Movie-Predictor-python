document.addEventListener('DOMContentLoaded', () => {
    // --- State Variables ---
    let currentInputType = 'title'; // 'title' or 'plot'
    let currentEngine = 'local'; // 'local' or 'dynamic'
    let geminiKey = localStorage.getItem('gemini_key') || '';
    let tmdbKey = localStorage.getItem('tmdb_key') || '';

    // --- DOM Elements ---
    const settingsBtn = document.getElementById('settingsBtn');
    const settingsModal = document.getElementById('settingsModal');
    const closeSettingsBtn = document.getElementById('closeSettingsBtn');
    const saveSettingsBtn = document.getElementById('saveSettingsBtn');
    const resetSettingsBtn = document.getElementById('resetSettingsBtn');
    const geminiKeyInput = document.getElementById('geminiKeyInput');
    const tmdbKeyInput = document.getElementById('tmdbKeyInput');

    const inputTypeToggle = document.getElementById('inputTypeToggle');
    const engineToggle = document.getElementById('engineToggle');
    const dynamicEngineBtn = document.getElementById('dynamicEngineBtn');
    const customGenresGroup = document.getElementById('customGenresGroup');

    const titleForm = document.getElementById('titleForm');
    const plotForm = document.getElementById('plotForm');
    const movieTitleInput = document.getElementById('movieTitleInput');
    const plotTextArea = document.getElementById('plotTextArea');
    const customGenresInput = document.getElementById('customGenresInput');

    const welcomePlaceholder = document.getElementById('welcomePlaceholder');
    const resultsLoader = document.getElementById('resultsLoader');
    const loaderText = document.getElementById('loaderText');
    const resultsContent = document.getElementById('resultsContent');

    const movieInfoHeader = document.getElementById('movieInfoHeader');
    const moviePosterContainer = document.getElementById('moviePosterContainer');
    const resultMovieTitle = document.getElementById('resultMovieTitle');
    const resultMovieYear = document.getElementById('resultMovieYear');
    const resultMovieIndustryBadge = document.getElementById('resultMovieIndustryBadge');

    const primaryGenre = document.getElementById('primaryGenre');
    const resultEngineBadge = document.getElementById('resultEngineBadge');
    const highlightedPlotText = document.getElementById('highlightedPlotText');
    const xaiLegend = document.getElementById('xaiLegend');
    const confidenceBars = document.getElementById('confidenceBars');
    const xaiCard = document.getElementById('xaiCard');

    const toastContainer = document.getElementById('toastContainer');

    // --- Init Keys ---
    geminiKeyInput.value = geminiKey;
    tmdbKeyInput.value = tmdbKey;
    updateDynamicBadgeState();

    // --- Event Listeners: Settings ---
    settingsBtn.addEventListener('click', (e) => {
        e.preventDefault();
        geminiKeyInput.value = localStorage.getItem('gemini_key') || '';
        tmdbKeyInput.value = localStorage.getItem('tmdb_key') || '';
        settingsModal.classList.remove('hidden');
    });

    closeSettingsBtn.addEventListener('click', () => {
        settingsModal.classList.add('hidden');
    });

    // Close on clicking overlay
    settingsModal.addEventListener('click', (e) => {
        if (e.target === settingsModal) {
            settingsModal.classList.add('hidden');
        }
    });

    saveSettingsBtn.addEventListener('click', () => {
        const geminiVal = geminiKeyInput.value.trim();
        const tmdbVal = tmdbKeyInput.value.trim();

        localStorage.setItem('gemini_key', geminiVal);
        localStorage.setItem('tmdb_key', tmdbVal);
        geminiKey = geminiVal;
        tmdbKey = tmdbVal;

        showToast('Settings saved successfully!', 'success');
        settingsModal.classList.add('hidden');
        updateDynamicBadgeState();
    });

    resetSettingsBtn.addEventListener('click', () => {
        localStorage.removeItem('gemini_key');
        localStorage.removeItem('tmdb_key');
        geminiKeyInput.value = '';
        tmdbKeyInput.value = '';
        geminiKey = '';
        tmdbKey = '';

        showToast('Settings cleared.', 'info');
        settingsModal.classList.add('hidden');
        updateDynamicBadgeState();

        // Fallback engine to local if key is removed
        if (currentEngine === 'dynamic') {
            setEngine('local');
        }
    });

    // --- Event Listeners: Input & Engine Toggles ---
    inputTypeToggle.addEventListener('click', (e) => {
        const btn = e.target.closest('.toggle-btn');
        if (!btn) return;

        inputTypeToggle.querySelectorAll('.toggle-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');

        currentInputType = btn.dataset.type;

        if (currentInputType === 'title') {
            titleForm.classList.remove('hidden');
            plotForm.classList.add('hidden');
        } else {
            titleForm.classList.add('hidden');
            plotForm.classList.remove('hidden');
        }
    });

    engineToggle.addEventListener('click', (e) => {
        const btn = e.target.closest('.toggle-btn');
        if (!btn) return;

        const engine = btn.dataset.engine;

        if (engine === 'dynamic' && !geminiKey) {
            showToast('Gemini API Key is required for Dynamic AI. Configure it in Settings.', 'error');
            // Open settings modal automatically to guide the user
            settingsModal.classList.remove('hidden');
            return;
        }

        setEngine(engine);
    });

    function setEngine(engine) {
        engineToggle.querySelectorAll('.toggle-btn').forEach(b => b.classList.remove('active'));
        const activeBtn = engineToggle.querySelector(`[data-engine="${engine}"]`);
        if (activeBtn) activeBtn.classList.add('active');

        currentEngine = engine;

        if (currentEngine === 'dynamic') {
            customGenresGroup.classList.remove('hidden');
            // XAI explanation card is not applicable for zero-shot LLM in the same mathematical way, we can hide or adapt it.
            // We will hide it for generative and show it for offline SVM.
        } else {
            customGenresGroup.classList.add('hidden');
        }
    }

    function updateDynamicBadgeState() {
        if (geminiKey) {
            dynamicEngineBtn.innerHTML = 'Dynamic AI <i class="fa-solid fa-sparkles" style="color: #00f2fe; margin-left: 4px;"></i>';
        } else {
            dynamicEngineBtn.innerHTML = 'Dynamic AI';
        }
    }

    // --- Toast Notification ---
    function showToast(message, type = 'info') {
        const toast = document.createElement('div');
        toast.className = `toast ${type}`;
        
        let icon = '<i class="fa-solid fa-info-circle"></i>';
        if (type === 'success') icon = '<i class="fa-solid fa-check-circle"></i>';
        if (type === 'error') icon = '<i class="fa-solid fa-exclamation-circle"></i>';
        
        toast.innerHTML = `${icon} <span>${message}</span>`;
        toastContainer.appendChild(toast);

        // Slide out and remove
        setTimeout(() => {
            toast.style.animation = 'toastSlideIn 0.3s cubic-bezier(0.16, 1, 0.3, 1) reverse forwards';
            setTimeout(() => toast.remove(), 300);
        }, 3500);
    }

    // --- Form Submissions ---
    titleForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const title = movieTitleInput.value.trim();
        if (!title) {
            showToast('Please enter a movie title first.', 'error');
            return;
        }
        await runClassificationFlow(title, null);
    });

    plotForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const plot = plotTextArea.value.trim();
        if (!plot) {
            showToast('Please provide a plot summary first.', 'error');
            return;
        }
        await runClassificationFlow(null, plot);
    });

    // --- Main Classification Controller ---
    async function runClassificationFlow(title, plot) {
        // Reset UI to loading state
        welcomePlaceholder.classList.add('hidden');
        resultsContent.classList.add('hidden');
        resultsLoader.classList.remove('hidden');

        try {
            let plotToPredict = plot;
            let movieDetails = null;

            // Step 1: If searching by title, fetch details first
            if (title) {
                loaderText.textContent = `Searching for "${title}"...`;
                
                const headers = {
                    'Content-Type': 'application/json'
                };
                if (tmdbKey) headers['X-TMDB-Key'] = tmdbKey;

                const response = await fetch(`/api/search-movie?title=${encodeURIComponent(title)}`, {
                    headers: headers
                });
                
                if (!response.ok) {
                    const errData = await response.json();
                    throw new Error(errData.error || 'Failed to search movie.');
                }

                movieDetails = await response.json();
                plotToPredict = movieDetails.plot;

                if (!plotToPredict) {
                    throw new Error(`Could not retrieve plot details for "${title}". Please try entering the plot manually.`);
                }
            }

            // Step 2: Call Predict Endpoint
            loaderText.textContent = 'Analyzing plot and calculating features...';
            
            const payload = {
                plot_summary: plotToPredict,
                engine: currentEngine
            };

            if (currentEngine === 'dynamic') {
                payload['custom_genres'] = customGenresInput.value.split(',').map(g => g.trim()).filter(Boolean);
            }

            const headers = {
                'Content-Type': 'application/json'
            };
            if (geminiKey) headers['X-Gemini-Key'] = geminiKey;

            const predResponse = await fetch('/api/predict', {
                method: 'POST',
                headers: headers,
                body: JSON.stringify(payload)
            });

            if (!predResponse.ok) {
                const errData = await predResponse.json();
                throw new Error(errData.error || 'Genre prediction failed.');
            }

            const predictionResult = await predResponse.json();

            // Hide Loader & Show Results
            resultsLoader.classList.add('hidden');
            resultsContent.classList.remove('hidden');

            // Render Results
            renderResults(movieDetails, predictionResult);

        } catch (error) {
            console.error(error);
            showToast(error.message, 'error');
            resultsLoader.classList.add('hidden');
            welcomePlaceholder.classList.remove('hidden');
        }
    }

    // --- Render Results UI ---
    function renderResults(movieDetails, predictionResult) {
        // 1. Render Title Header Info
        if (movieDetails) {
            movieInfoHeader.classList.remove('hidden');
            resultMovieTitle.textContent = movieDetails.title;
            resultMovieYear.textContent = movieDetails.year || 'Year Unknown';
            
            // Set Industry Badge
            resultMovieIndustryBadge.textContent = movieDetails.industry;
            resultMovieIndustryBadge.className = `movie-badge ${movieDetails.industry.toLowerCase()}`;

            // Render Poster Image
            moviePosterContainer.innerHTML = '';
            if (movieDetails.poster) {
                const img = document.createElement('img');
                img.src = movieDetails.poster;
                img.alt = movieDetails.title;
                img.onerror = () => {
                    // Fallback to stylized text gradient card if image fails to load
                    renderStylizedPlaceholder(movieDetails.title);
                };
                moviePosterContainer.appendChild(img);
            } else {
                renderStylizedPlaceholder(movieDetails.title);
            }
        } else {
            movieInfoHeader.classList.add('hidden');
        }

        // 2. Render Primary Prediction Genre
        primaryGenre.textContent = predictionResult.predicted_genre;
        resultEngineBadge.textContent = currentEngine === 'dynamic' ? 'Generative AI Engine' : 'Offline SVM Engine';

        // 3. Render Explainable AI (XAI) Feature Highlights (only in Local SVM Mode)
        if (currentEngine === 'local' && predictionResult.highlights && predictionResult.highlights.length > 0) {
            xaiCard.classList.remove('hidden');
            
            let originalPlot = predictionResult.plot_summary;
            let highlightedHtml = originalPlot;

            // Legend tags
            xaiLegend.innerHTML = '';
            
            // We want to replace matching words case-insensitively, sorting by length descending to prevent partial word overlap replacements
            const sortedHighlights = [...predictionResult.highlights].sort((a, b) => b.word.length - a.word.length);

            sortedHighlights.forEach(hl => {
                // Highlight words inside text using a regex that matches full words only
                // Escape special regex chars in word
                const escapedWord = hl.word.replace(/[-\/\\^$*+?.()|[\]{}]/g, '\\$&');
                const regex = new RegExp(`\\b(${escapedWord})\\b`, 'gi');
                
                highlightedHtml = highlightedHtml.replace(regex, `<span class="xai-highlight">$1</span>`);

                // Create legend tag
                const tag = document.createElement('span');
                tag.className = 'xai-legend-tag';
                tag.innerHTML = `<i class="fa-solid fa-microchip"></i> <strong>${hl.word}</strong> (${hl.weight.toFixed(3)})`;
                xaiLegend.appendChild(tag);
            });

            highlightedPlotText.innerHTML = highlightedHtml;
        } else if (currentEngine === 'dynamic' && predictionResult.explanation) {
            // Adapt XAI card for Gemini explanation
            xaiCard.classList.remove('hidden');
            highlightedPlotText.innerHTML = `<strong>Theme Summary:</strong> ${predictionResult.explanation}`;
            
            // Render Gemini theme tags as legend
            xaiLegend.innerHTML = '';
            if (predictionResult.key_themes) {
                predictionResult.key_themes.forEach(theme => {
                    const tag = document.createElement('span');
                    tag.className = 'xai-legend-tag';
                    tag.style.color = '#ff007f';
                    tag.style.borderColor = 'rgba(255, 0, 127, 0.2)';
                    tag.style.background = 'rgba(255, 0, 127, 0.05)';
                    tag.innerHTML = `<i class="fa-solid fa-hashtag"></i> <strong>${theme}</strong>`;
                    xaiLegend.appendChild(tag);
                });
            }
        } else {
            xaiCard.classList.add('hidden');
        }

        // 4. Render Confidence Bar Chart
        confidenceBars.innerHTML = '';
        if (predictionResult.confidences && predictionResult.confidences.length > 0) {
            // Sort by confidence score descending
            const sortedConfidences = [...predictionResult.confidences].sort((a, b) => b.confidence - a.confidence);

            sortedConfidences.forEach(item => {
                const confidencePercent = item.confidence * 100;
                
                const row = document.createElement('div');
                row.className = 'bar-row';
                row.innerHTML = `
                    <div class="bar-info">
                        <span>${item.genre}</span>
                        <span>${confidencePercent.toFixed(1)}%</span>
                    </div>
                    <div class="bar-track">
                        <div class="bar-fill" style="width: 0%"></div>
                    </div>
                `;
                
                confidenceBars.appendChild(row);

                // Animate bars on next tick
                setTimeout(() => {
                    const fill = row.querySelector('.bar-fill');
                    if (fill) fill.style.width = `${confidencePercent}%`;
                }, 50);
            });
        }
    }

    function renderStylizedPlaceholder(title) {
        const initials = title.split(' ').map(n => n[0]).join('').slice(0, 3).toUpperCase();
        moviePosterContainer.innerHTML = `
            <div class="stylized-poster-placeholder">
                <i class="fa-solid fa-ticket" style="font-size: 1.5rem; margin-bottom: 8px;"></i>
                <span>${initials}</span>
            </div>
        `;
    }

    // --- Auto Search Execution on Page Load ---
    const urlParams = new URLSearchParams(window.location.search);
    const autoSearchMovie = urlParams.get('auto_search');
    if (autoSearchMovie) {
        movieTitleInput.value = autoSearchMovie;
        // Trigger search flow
        runClassificationFlow(autoSearchMovie, null);
    }
});
