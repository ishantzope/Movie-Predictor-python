import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

print("--- Starting Movie Genre Classifier Training (MASSIVELY EXPANDED DATASET) ---")
# ... (rest of data and TfidfVectorizer remains identical, we will replace the SVC part below)

# --- 1. Define an Expanded and Balanced Sample Dataset (Approx. 100 entries) ---
# A large and diverse dataset is crucial for the model to distinguish genres accurately.
data = {
    'plot': [
        # --- ACTION (14 Samples) ---
        "A former spy must rescue his kidnapped family from a ruthless international crime syndicate, leading to explosive chases and martial arts battles.",
        "Two highly trained police officers must disarm a series of complex bombs planted across a major metropolitan city before time runs out.",
        "A rogue special forces soldier leads a team on an impossible mission deep behind enemy lines to retrieve a nuclear device.",
        "A group of mercenaries is hired to steal a priceless artifact from a seemingly impenetrable fortress guarded by robotic sentries.",
        "A lone motorcyclist races across a post-apocalyptic desert, fighting off gangs to protect a vital supply of clean water.",
        "The best pilot in the world is challenged to a dangerous, high-stakes dogfight against an advanced enemy aircraft.",
        "A martial arts expert seeks revenge on the organization that framed him, using his skills to dismantle their operation piece by piece.",
        "An entire skyscraper is taken hostage by terrorists, and only an off-duty police detective inside can save the captives.",
        "A naval commander fights off an alien invasion using a heavily armored fleet in the middle of the ocean.",
        "After a betrayal, a secret agent must clear his name while being pursued by both the police and his former agency.",
        "A team of explorers must navigate treacherous jungles filled with traps and ancient guardians to find a lost temple.",
        "A street racer enters a deadly cross-country race with illegal modifications to win the prize money and save his family home.",
        "Two estranged brothers, one a cop and the other a criminal, must team up to take down a shared powerful enemy.",
        "A vigilante cleans up the corrupt streets of his city, using inventive gadgets and superior hand-to-hand combat skills.",

        # --- COMEDY (14 Samples) ---
        "A high school slacker accidentally swaps bodies with his ambitious principal, leading to chaotic and hilarious misadventures in school.",
        "A group of friends attempts to throw the most elaborate and disastrous bachelor party of all time, with everything going wrong.",
        "A struggling actor moves to Hollywood and ends up working as a ridiculously awkward assistant to a demanding celebrity.",
        "Two completely mismatched buddies win a lottery and blow all the money in a week, forcing them to find absurd jobs to pay rent.",
        "A man who can suddenly hear everyone's thoughts finds himself in embarrassing and comical situations as he tries to filter the noise.",
        "An office drone discovers a secret dimension behind his filing cabinet, where everyone looks and acts exactly like him.",
        "A terrible singer dreams of performing on Broadway and drags his reluctant best friend into a series of hilariously bad auditions.",
        "A small town is obsessed with a giant, mythical squirrel, leading the local mayor and residents into absurd conflicts.",
        "Two incompetent detectives try to solve a simple case, but their laziness and ineptitude continuously complicate the investigation.",
        "A wedding photographer mixes up the memory cards, resulting in a slideshow full of embarrassing photos that weren't meant for the reception.",
        "A man tries to impress his crush by pretending to be a professional chef, only to host a dinner party where nothing goes as planned.",
        "A mischievous dog accidentally ruins every date night the dog's owner tries to plan, often involving spilled food and unexpected guests.",
        "A group of college students tries to cheat on their final exam using an overly complicated, Rube Goldberg-style system.",
        "An aspiring magician botches every single trick but earns fame for his spectacular failures.",

        # --- FANTASY (14 Samples) ---
        "A young orphan discovers he has the blood of ancient kings and must embark on a quest to reclaim a magical throne from an evil usurper.",
        "A traveler finds a hidden, mythical city high in the mountains where dragons and humans coexist in peace.",
        "The last surviving elf must unite the fragmented human kingdoms against the invading forces of the Shadow Lord.",
        "A cursed knight is forced to serve a powerful sorceress until he can complete three impossible labors.",
        "A magical ring holds the key to the universe, and a reluctant hero is tasked with delivering it to a distant council of mages.",
        "Two siblings accidentally cross into a wardrobe that leads to a perpetually snowy land ruled by an ice queen.",
        "A creature made of starlight grants a shepherd boy the power to speak with animals to protect his village from a wicked beast.",
        "Ancient gods awaken in the modern world, forcing a young woman with latent powers to choose sides in a celestial war.",
        "A time-traveling wizard must collect seven fragments of a shattered spell to prevent the destruction of reality.",
        "The realm's greatest warrior is banished to the mortal world without his memory, forcing him to rediscover his abilities.",
        "A young girl inherits a strange, glowing lantern that illuminates the hidden pathways of the fairy world.",
        "A mythical beast hunter tracks a griffin across a vast kingdom, finding unlikely allies in the process.",
        "An epic tale of a journey through enchanted forests, battling goblins and seeking the legendary Sword of Truth.",
        "A young apprentice must master the elements—earth, wind, fire, and water—to become the next great protector of the land.",

        # --- HORROR (14 Samples) ---
        "A family moves into a dilapidated mansion with a gruesome history, only to realize the spirits there never left.",
        "A cursed videotape circulates, killing anyone who watches it within seven days unless they pass the curse on to someone else.",
        "A group of college students investigates a local urban legend about a demon summoned by a specific phrase.",
        "A terrifying entity stalks a group of survivors trapped inside a remote cabin in the woods during a thunderstorm.",
        "A deep-sea exploration team discovers an ancient, cyclopean structure and awakens a cosmic horror beneath the waves.",
        "A series of brutal, ritualistic murders grips a quiet suburban town, suggesting a satanic cult is operating nearby.",
        "A woman suffering from sleep paralysis realizes the dark figure she sees every night is not a dream, but a real demonic presence.",
        "In a post-apocalyptic future, cannibalistic zombies roam the streets, and a small group tries to reach a safe zone.",
        "A killer clown terrorizes a small group of children who must confront their deepest fears to survive the night.",
        "A new dating app connects people with their \"soulmate,\" but the dates always end in horrific mutilation.",
        "A film crew shooting a documentary in an abandoned asylum finds themselves locked in with the former patients' malevolent ghosts.",
        "A mysterious infection rapidly turns people into rabid, violent creatures, and a man tries to protect his young daughter.",
        "A young babysitter is stalked by a masked figure while watching television late at night.",
        "Children start disappearing after a dark figure appears in their mirrors, beckoning them into the glass.",

        # --- ROMANCE (14 Samples) ---
        "A workaholic architect falls in love with the free-spirited street artist hired to paint a mural on his building.",
        "Two pen pals who have exchanged passionate letters for years finally decide to meet in person, but one of them has a huge secret.",
        "A cynical journalist is forced to write a holiday 'feel-good' story and unexpectedly finds love in a small, charming town.",
        "A shy librarian and a charismatic businessman strike up an unlikely, whirlwind affair that challenges their different lifestyles.",
        "A woman goes back to her hometown for a wedding and reconnects with her high school sweetheart, forcing them to confront their past.",
        "Two aspiring chefs compete in a high-stakes cooking competition but find themselves falling for each other amidst the pressure.",
        "A beautiful story about a chance encounter on a train that leads to a deep, lifelong connection between two strangers.",
        "A heartbroken musician writes a song that becomes a massive hit, only to discover the song was inspired by the person he left behind.",
        "A history professor and a museum curator must work together to authenticate an ancient artifact, and their professional relationship quickly turns personal.",
        "The story of a long-distance relationship maintained purely through video calls and letters, culminating in a dramatic reunion.",
        "A successful lawyer has an emotional breakthrough after volunteering at a local animal shelter and falling for the kindhearted veterinarian.",
        "A woman accidentally dials the wrong number and begins a profound, anonymous friendship with the man on the other end, leading to a romantic search.",
        "An enemies-to-lovers story set in a rival publishing house where two editors constantly clash until they are forced to collaborate.",
        "A wealthy socialite falls for her humble gardener, breaking down class barriers and family expectations.",

        # --- SCI-FI (14 Samples) ---
        "After Earth is rendered uninhabitable, the last remaining humans upload their consciousness into a massive virtual reality network.",
        "A team of intergalactic explorers lands on a rogue planet where time runs backward, threatening their very existence.",
        "A scientist develops a device that allows him to communicate with alien civilizations, but the messages he receives are warnings of doom.",
        "A totalitarian government controls its citizens through constant surveillance and mandatory brain implants, until one man resists.",
        "The crew of a deep-space freighter awakens from cryosleep to find they are trillions of miles off course and alone.",
        "A young hacker discovers a digital backdoor into the global power grid, holding the fate of the world in his hands.",
        "Genetic engineering allows people to customize their offspring, but a designer baby develops dangerous, unforeseen powers.",
        "A time traveler accidentally alters a minor event in the past, causing a devastating butterfly effect in the present day.",
        "Humans colonize Mars, but the first generation born on the red planet develops unique abilities and loyalty only to Mars itself.",
        "A corporate assassin hunts down a rogue android who is trying to start a robot rebellion against human creators.",
        "Two teenagers find an advanced, cloaking spaceship hidden in their backyard and decide to take it for a joyride across the galaxy.",
        "A massive, unexplained black monolith appears in orbit, drawing the world's scientists and military into a tense stand-off.",
        "A neuroscientist invents a machine that can record and play back dreams, uncovering the dark subconscious of the city.",
        "In a future plagued by pollution, a young inventor builds a clean energy reactor that draws the attention of powerful, vested interests.",

        # --- THRILLER (14 Samples) ---
        "A seasoned FBI agent must catch a serial bomber who is targeting critical infrastructure and demanding impossible political concessions.",
        "A man awakens in a locked room with four strangers and no memory, realizing they must play a deadly game to survive.",
        "A financial analyst uncovers a massive insider trading scheme that goes all the way up to the nation's capital, putting his life at risk.",
        "After a high-profile court case, a jury member realizes she is being stalked by the dangerous man she voted to acquit.",
        "A retired government assassin is pulled back into the game when his former handler is murdered, forcing him to rely on old, violent habits.",
        "A couple on a remote vacation finds a disturbing secret in their rental cabin's basement, leading them to be hunted by unseen forces.",
        "A lawyer takes on a case of wrongful imprisonment, only to discover his client is far more dangerous and guilty than he pretended to be.",
        "A journalist receives encrypted files that prove a major tech company is spying on everyone, creating a global panic.",
        "During a routine surveillance job, a private investigator witnesses a murder that pulls him into a vast criminal conspiracy.",
        "A woman suspects her new neighbor is a fugitive hiding from the law, but can't convince the police to investigate.",
        "The President's motorcade is attacked, and a Secret Service agent must race to find the traitors within the White House staff.",
        "A psychologist interviews a patient who claims to be a time traveler from the future, delivering a shocking warning about an imminent disaster.",
        "Two rival spies, one from the East and one from the West, engage in a deadly game of cat-and-mouse across Europe.",
        "A single mother must outsmart a sophisticated thief who has broken into her home, leading to a tense, psychological confrontation.",
        
        # --- DRAMA (5 Samples) ---
        "A grieving father tries to reconnect with his estranged daughter after a family tragedy shatters their lives.",
        "An ambitious lawyer struggles with his conscience when he defends a massive corporation against a poor community fighting for their land.",
        "A talented pianist loses her hearing and must find a new purpose in life, learning to express herself in other ways.",
        "A group of childhood friends reunites years later, confronting the unresolved tensions and deep regrets from their past.",
        "A devoted teacher at an inner-city school fights the odds to inspire his troubled students against a failing educational system.",

        # --- CRIME (5 Samples) ---
        "A seasoned detective tracks down a clever mastermind who orchestrated an elaborate heist on a supposedly impenetrable casino.",
        "An undercover cop infiltrates an organized crime mob but struggles to separate his real identity from his criminal persona.",
        "A brilliant forensics expert begins to secretly sabotage cases that involve corrupt officials, acting as an anonymous vigilante.",
        "Two mob enforcers are tasked with recovering a stolen painting, encountering an eclectic mix of rival gangsters along the way.",
        "A notorious jewel thief plans one last glorious heist before retiring, but faces off against a surprisingly cunning security expert.",

        # --- ANIMATION (5 Samples) ---
        "A clumsy young panda must learn the ancient arts of kung fu to defend his vibrant village from an encroaching darkness.",
        "A misfit toy who wants to be a real boy sets out on an adventure across a magically animated bedroom kingdom.",
        "An overly enthusiastic dog bounds through animated worlds to help forest critters recover a stolen magical bone.",
        "A lonely cloud forms an unlikely friendship with a plucky bird, and together they bring rain back to a parched desert.",
        "A brave little bug leaves his quiet colony to explore the terrifying, oversized world of humans.",

        # --- MYSTERY (5 Samples) ---
        "A brilliant detective uses unparalleled deductive reasoning to uncover the truth behind a locked-room murder at a snowed-in estate.",
        "When an heiress vanishes on a cross-country train, the passengers must solve the puzzle of her disappearance before the journey ends.",
        "A small town is rocked when a decades-old diary surfaces, providing clues to a long-forgotten cold case.",
        "An amnesiac wakes up holding a bloody dagger, embarking on a desperate quest to prove their innocence before the real killer strikes.",
        "A retired sleuth moves to a quiet village, only to suspect that the seemingly peaceful locals are hiding a dark collective secret.",

        # --- ADVENTURE (5 Samples) ---
        "A ragtag crew of misfits sails a treacherous sea in search of a mythical lost continent rumored to hold untold riches.",
        "An archeologist races against a ruthless rival to uncover the fabled Fountain of Youth deep within an untamed rainforest.",
        "A young mapmaker joins a perilous expedition to cross an unnavigable mountain range, facing harsh elements and wild beasts.",
        "Two siblings embark on a globe-trotting quest to decipher cryptic clues left by their missing explorer grandfather.",
        "A daring pilot crash-lands in an unexplored valley, where prehistoric creatures challenge his survival instincts.",

        # --- FAMILY (5 Samples) ---
        "A young girl moves to the countryside and discovers a secret garden that brings her fractured family back together.",
        "An overworked father finds a magic pocket watch that allows him to pause time, giving him a chance to connect with his children.",
        "A heartwarming tale of a boy and his golden retriever crossing miles of wilderness to return home.",
        "Siblings must band together to save their family-owned bakery from being bought out by a cruel corporate chain.",
        "A whimsical nanny arrives to care for two mischievous children, teaching them and their parents the value of imagination and love."
    ],
    'genre': [
        "Action", "Action", "Action", "Action", "Action", "Action", "Action", "Action", "Action", "Action", "Action", "Action", "Action", "Action",
        "Comedy", "Comedy", "Comedy", "Comedy", "Comedy", "Comedy", "Comedy", "Comedy", "Comedy", "Comedy", "Comedy", "Comedy", "Comedy", "Comedy",
        "Fantasy", "Fantasy", "Fantasy", "Fantasy", "Fantasy", "Fantasy", "Fantasy", "Fantasy", "Fantasy", "Fantasy", "Fantasy", "Fantasy", "Fantasy", "Fantasy",
        "Horror", "Horror", "Horror", "Horror", "Horror", "Horror", "Horror", "Horror", "Horror", "Horror", "Horror", "Horror", "Horror", "Horror",
        "Romance", "Romance", "Romance", "Romance", "Romance", "Romance", "Romance", "Romance", "Romance", "Romance", "Romance", "Romance", "Romance", "Romance",
        "Sci-Fi", "Sci-Fi", "Sci-Fi", "Sci-Fi", "Sci-Fi", "Sci-Fi", "Sci-Fi", "Sci-Fi", "Sci-Fi", "Sci-Fi", "Sci-Fi", "Sci-Fi", "Sci-Fi", "Sci-Fi",
        "Thriller", "Thriller", "Thriller", "Thriller", "Thriller", "Thriller", "Thriller", "Thriller", "Thriller", "Thriller", "Thriller", "Thriller", "Thriller", "Thriller",
        "Drama", "Drama", "Drama", "Drama", "Drama",
        "Crime", "Crime", "Crime", "Crime", "Crime",
        "Animation", "Animation", "Animation", "Animation", "Animation",
        "Mystery", "Mystery", "Mystery", "Mystery", "Mystery",
        "Adventure", "Adventure", "Adventure", "Adventure", "Adventure",
        "Family", "Family", "Family", "Family", "Family"
    ]
}
df = pd.DataFrame(data)

# --- 2. Data Preparation ---
X = df['plot']
y = df['genre']

# Splitting the data for internal testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 3. Feature Extraction (TF-IDF) ---
print("\nFitting TF-IDF Vectorizer...")
# TF-IDF converts text into numerical features, giving weight to important, unique words.
tfidf_vectorizer = TfidfVectorizer(stop_words='english', max_features=10000)
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)

# --- 4. Model Training (Logistic Regression) ---
print("Training Logistic Regression Model...")
# Logistic Regression handles probability predictions naturally and stably.
model = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
model.fit(X_train_tfidf, y_train)
print("Model trained successfully.")

# --- 5. Evaluation (Optional, but useful to see internal accuracy) ---
X_test_tfidf = tfidf_vectorizer.transform(X_test)
y_pred = model.predict(X_test_tfidf)
print("\n--- Model Evaluation on Test Set ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print(classification_report(y_test, y_pred, zero_division=0))

# --- 6. Saving the Model and Vectorizer ---
MODELS_DIR = 'models'
os.makedirs(MODELS_DIR, exist_ok=True)

vectorizer_path = os.path.join(MODELS_DIR, 'tfidf_vectorizer.joblib')
model_path = os.path.join(MODELS_DIR, 'genre_predictor_model.joblib')

joblib.dump(tfidf_vectorizer, vectorizer_path)
joblib.dump(model, model_path)

print(f"\nSuccessfully saved TF-IDF Vectorizer to: {vectorizer_path}")
print(f"Successfully saved Logistic Regression Model to: {model_path}")
print("\nNEXT STEP: Re-run 'python app.py' to start the web service.")