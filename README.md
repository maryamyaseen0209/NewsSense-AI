# NewsSense AI

**Comparative Analysis of Traditional, Neural, and Transformer-Based Techniques for Intelligent News Classification**

A complete NLP semester project: three classifiers (TF-IDF + linear SVM, fastText, fine-tuned BERT) trained and compared on AG News, plus a web application. The app classifies stories, sends uncertain ones to human review, stores the reviewers' labels, and retrains on them.

## Easiest way to run (Windows)

1. Put Kaggle's AG News `train.csv` and `test.csv` in the `artifacts\data` folder
   (from https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset; the script also tries to download them).
2. Double-click **`RUN_ME.bat`**.

The first run creates a Python environment, installs the libraries, trains the models (about 5 minutes) and opens
the website at http://localhost:8000. Every later run just starts the website. Keep the black window open while you
use the app; close it to stop. Needs Python 3.10, 3.11 or 3.12 (from python.org, with "Add python.exe to PATH" ticked).
On macOS or Linux, run `./run_me.sh` instead.

To start completely fresh, delete the `.venv` folder (reinstalls libraries) or `artifacts\results` (retrains).

**Only the best model runs on the website.** All three approaches are trained and compared, and the website deploys only
the one with the highest validation macro-F1 (normally BERT once you add it). The comparison stays on the Results page
as the evidence for that choice.

**Adding your BERT from Colab:** copy `models/bert/` and `results/bert.json`, `results/bert_val_scores.npy`,
`results/bert_test_scores.npy`, `results/bert_history.json` from `My Drive/NewsSense_AI/` into the same sub-folders of
`artifacts`, then double-click `RUN_ME.bat`. It installs PyTorch once, adds BERT to the comparison and deploys it if it
scores best. "Retrain" on the Routing and retraining page then fine-tunes BERT itself with the editors' labels
(about 1 to 3 minutes on a laptop).

## What is in this folder

| Path | What it is |
|---|---|
| `notebooks/NewsSense_AI.ipynb` | The research notebook for Google Colab: every experiment, plots, significance tests, feedback experiment, learning curves. Train **BERT** here (needs a GPU). |
| `newssense/` | The machine-learning code: cleaning, splits, the three models, calibration, evaluation, and story insights (`insights.py`). |
| `scripts/train.py` | Trains TF-IDF + SVM and fastText on your laptop (about 3–5 minutes) and writes all results. |
| `app/` | The web app: a FastAPI backend (`main.py`, SQLite database in `db.py`) and the interface (`static/`). |
| `artifacts/` | Created by training: data splits, models, results, and the app's database. |

## Quick start (Windows, macOS or Linux)

Needs Python 3.9 to 3.12.

```bash
# 1. Install
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m spacy download en_core_web_sm
#   Windows: if "fasttext" fails to install, run:  pip install fasttext-wheel

# 2. Get the data
#    Download train.csv and test.csv from
#    https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset
#    and put them in  artifacts/data/   (the script also tries to download them automatically)

# 3. Train (TF-IDF + SVM and fastText)
python scripts/train.py            # add --quick first if you only want to check the setup

# 4. Start the app
python -m uvicorn app.main:app --port 8000
```

Open **http://localhost:8000**. The interactive API documentation is at **http://localhost:8000/docs**.

## Adding BERT (trained in Colab)

Fine-tuning BERT needs a GPU, so do it in the notebook:

1. Open `notebooks/NewsSense_AI.ipynb` in Google Colab, choose **Runtime → Change runtime type → T4 GPU**, and run it. It saves everything to `My Drive/NewsSense_AI/`.
2. From that Drive folder, download and copy into this project's `artifacts/` folder, keeping the same sub-folders:
   - `models/bert/` (the whole folder)
   - `results/bert.json`, `results/bert_val_scores.npy`, `results/bert_test_scores.npy`, `results/bert_history.json`
3. Rebuild the comparison and restart the app:
   ```bash
   python scripts/train.py --finalize-only
   python -m uvicorn app.main:app --port 8000
   ```
   BERT inference also needs PyTorch on your laptop: `pip install torch transformers`.

This works because the notebook and `scripts/train.py` use the same cleaning code and the same random seed, so they make **exactly the same** train/validation/test split. `train.py` checks this and skips any model whose saved scores do not match.

You can also train BERT locally if you have an NVIDIA GPU: `python scripts/train.py --bert` (or `--bert-model distilbert-base-uncased` for a faster, smaller model; say so in the report).

## The app's pages

- **Classify**: paste a story. All models give calibrated probabilities (the four-colour bars), the model in charge decides whether to file it automatically or send it to review, and a word-importance view shows which words drove the decision. Wrong? File it under the right section with one click.
- **Story insights** (on the Classify page): named entities grouped as people, organisations, places and so on; the top TF-IDF keywords; and an extractive summary for texts of three or more sentences. News-agency names such as Reuters are shown separately as sources.
- **Live desk**: replays random stories from the AG News test set as an incoming feed, or classifies your own batch (paste lines or upload a CSV). Shows who and what appears most in the batch (named entities, coloured by the section they mostly appeared in). Tick "Show the true sections" to see whether auto-filed stories were right.
- **Review queue**: uncertain stories, least confident first. Keys 1 to 4 file the selected story, J and K move between stories. Every decision is stored as a verified label.
- **Routing & retraining**: choose the model in charge and move the review threshold. The coverage/accuracy numbers come from the validation set. Then retrain TF-IDF + SVM with the stored labels. The new version is used only if its validation macro-F1 is at least as good as the current one, and you can switch back to any earlier version.
- **Results**: every number from training. All models with 95% confidence intervals, accuracy against speed, per-section F1, confusion matrices, calibration, routing on the test set, McNemar significance tests, the SVM's most important words, and the literature shown separately.
- **About the project**: pipeline, models, dataset and ground rules. Edit the team names at the top of `app/static/app.js` (`PROJECT`).

## How story insights work (for the viva)

- **Named entity recognition (NER):** spaCy's pre-trained `en_core_web_sm` model labels spans of text as PERSON, ORG, GPE (countries and cities) and so on. It is a statistical model (word vectors + a neural network that predicts entity boundaries and types), trained on the OntoNotes corpus. It is small and fast (about 10 ms per story) but makes mistakes, for example labelling "an unbeaten century" as a date. That is a good limitation to mention.
- **Keywords:** the story is turned into a TF-IDF vector using the vocabulary and IDF values the SVM learned from the training set. The highest-weighted terms are the keywords. Word pairs made only of stop words or containing numbers are skipped, and agency names are removed.
- **Extractive summary:** each sentence gets score = (sum of the story's TF-IDF weights of its terms) ÷ √(number of terms). The first sentence is multiplied by 1.2 because news writing puts the key fact first ("lead bias"). The best sentence (or two, for stories longer than five sentences) is kept in its original order. Extractive means sentences are copied, not rewritten. AG News items are only one or two sentences long, so summaries appear for longer pasted articles.
- **Who and what is in these stories:** NER runs over every story in a replay or batch. Entities are counted, and each is coloured by the section it mostly appeared in.
- API: `POST /api/insights` returns all three for any text, without classifying or storing it.

## Methodology rules (things examiners check)

- Hyperparameters, temperatures and thresholds are chosen on the **validation** set; the official **test** set is only used for the final numbers.
- Training articles that also appear in the test set are removed (data leakage), as are duplicates and articles with conflicting labels. The test set itself is never changed.
- The models do **not** learn from a correction by itself. Corrections are stored in SQLite and only change the model when you retrain.
- The live desk replays **test** articles, so retrained models are judged on **validation** only, and their test scores are not reported.
- Literature results are reported by the original papers and are never mixed with ours.

## Useful commands

```bash
python scripts/train.py --quick           # 1-minute setup check on small subsets (never report these numbers)
python scripts/train.py --no-grid         # skip hyperparameter search
python scripts/train.py --finalize-only   # rebuild calibration, thresholds and metrics.json only
curl -X POST localhost:8000/api/reset     # clear stored articles and reviews before a demo (keeps models)
```

Set the environment variable `NEWSSENSE_HOME` to keep artifacts somewhere else (for example a copy of the notebook's Drive folder).

## Running the app inside Colab (no laptop setup)

In a Colab cell, after uploading this folder and training:

```python
!pip install -q fastapi uvicorn fasttext
import subprocess, time
subprocess.Popen(["python", "-m", "uvicorn", "app.main:app", "--port", "8000"], cwd="/content/NewsSense-AI")
time.sleep(8)
from google.colab.output import eval_js
print(eval_js("google.colab.kernel.proxyPort(8000)"))   # open this link
```

## Known issue we fixed (worth mentioning in the viva)

fastText 0.9.3 initialises its embedding matrix in 10 blocks, one per thread. With fewer than 10 threads part of the matrix stays at zero, and training crashed with "Encountered NaN" in our tests (Colab has 2 CPU cores). The code always uses at least 10 threads. It also calls fastText's C++ backend directly to avoid its `predict()` bug with NumPy 2.
