# IntelliRetain AI – MGT244 Final Lab Project

AI retention system for an online retailer with PKR 500,000 per month: it predicts purchase and churn,
segments customers, infers hidden engagement (HMM), learns an intervention policy (Q-learning),
allocates the monthly budget and shows everything in a Streamlit dashboard.

## 1. Setup (Python 3.11 or newer)

**Windows (Command Prompt)**
```
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```
**macOS / Linux**
```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```
Internet is only needed for this install. The finished app needs no internet or API.

## 2. Run (in this order, from this folder)

| Step | Command | What it does | Time |
|---|---|---|---|
| 1 | `python starter.py` | checks the 248,500 input rows | seconds |
| 2 | `python train_models.py` | features, audit tables, segments, 4 churn models, purchase model, global explanations | ~1-2 min |
| 3 | `python score_customers.py` | scores all 5,000 customers at month 22 with the SAVED models | seconds |
| 4 | `python train_agent.py` | Q-learning (3 seeds x 600,000 episodes), budget evaluation (20 paired runs) | ~1.5 min |
| 5 | `python -m streamlit run app.py` | opens the dashboard in your browser | – |

Saved models and results are already included, so you can go straight to step 5.
If you see a scikit-learn version error when loading models, run steps 2-4 again on your machine.
Stop Streamlit with Ctrl+C. Open `IntelliRetain_Project.ipynb` in VS Code / Jupyter (same environment) for the step-by-step demo.

## 3. Folder guide

| Path | Purpose |
|---|---|
| `starter.py`, `data/` | supplied simulator and data (**unchanged**) |
| `src/data_features.py` | loading, audit, leakage checks, monthly snapshots and targets |
| `src/hmm.py` | 3-state HMM: scaled forward, filtered probabilities, greedy and Viterbi |
| `src/segmentation.py` | standardize, PCA (90%), K-Means k = 2..6, segment profiles |
| `src/models.py` | nested forward validation, 4 churn models, purchase model, threshold |
| `src/explain.py` | permutation importance, partial dependence, SHAP, LIME |
| `src/agent.py` | Q-learning, budget allocation, policy evaluation |
| `train_models.py`, `score_customers.py`, `train_agent.py` | the three commands (training and scoring are separate) |
| `app.py` | Streamlit dashboard (8 sections) |
| `models/` | saved models, segment transforms, Q table |
| `outputs/` | all evaluation tables and figures (CSV / PNG) |
| `IntelliRetain_Project.ipynb` | notebook with outputs |
| `Technical_Report.docx`, `Executive_Slides.pptx` | report (includes contribution table and AI-use declaration) and slides |

## 4. Key design choices (for the viva)
* Snapshots t = 6..22; development 6-18, gap 19-20, locked test 21-22.
* Targets: `buy_next` = purchase in t+1; `churn` = no purchase in t+1 and t+2.
* Imputer and scaler live inside the model pipeline, so they are fitted on training rows only.
* Threshold = lowest cost of 2 x FP + 9 x FN on pooled forward-validation probabilities.
* Q-learning: alpha 0.002, gamma 0.95, epsilon 1.0 -> 0.05, 600,000 episodes, seeds 0/1/2, zero value after the last step.
* Budget rule: rank positive Q advantages over waiting per rupee, one action per customer, budget reset monthly.
* Dashboard cost changes adjust each advantage by the cost difference (the cost is paid immediately).
* All financial numbers are **simulated** (supplied simulator), not historical evidence.

## 5. Before you submit
Fill in names and registration numbers in the report (contribution table) and slides, and update the AI-use declaration if your use differs.
