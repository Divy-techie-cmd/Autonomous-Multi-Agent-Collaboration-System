<div align="center">

# 🤖 Multi-Agent Collaboration

### Predicting the success of simulated agent teams with machine learning

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data-150458?logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

---

## 📌 Overview

This project predicts whether a team of agents will complete a task successfully (`task_success`, a binary classification problem).

> ⚠️ **Note:** No live agents are run. The project generates **2,000 synthetic records**, so scores show how well models recover *simulated* patterns, not real-world performance.

## ✨ Features

- 🧪 **Synthetic data generator** that creates 2,000 agent-team records
- 🛠️ **Feature engineering** with two derived signals (below)
- 🏆 **Model comparison** across 4 algorithms, with the winner picked by 3-fold cross-validated ROC-AUC
- 📊 **Held-out test evaluation** with a saved leaderboard, results CSV, charts and the best model in `outputs/`
- 🖥️ **Streamlit dashboard** with a prediction form, analytics and CSV download

## 🧮 Data & Features

| Type | Feature | Description |
|------|---------|-------------|
| Input | `num_agents` | Number of agents in the team |
| Input | `task_complexity` | Difficulty of the task |
| Input | `messages` | Messages exchanged |
| Input | `agent_skill` | Average skill level of the agents |
| Engineered | `skill_per_complexity` | `agent_skill / task_complexity` |
| Engineered | `messages_per_agent` | `messages / num_agents` |
| **Target** | `task_success` | 1 = success, 0 = failure |

## 🤝 Models Compared

| Model | Family |
|-------|--------|
| Logistic Regression | Linear baseline |
| Random Forest | Bagging ensemble |
| Extra Trees | Randomized ensemble |
| Gradient Boosting | Boosting ensemble |

## 🔄 Workflow

```
Generate data → Engineer features → Cross-validate 4 models → Pick best by ROC-AUC → Test on held-out set → Save outputs → Dashboard
```

## 📁 Project Structure

```
Multi-Agent-Collaboration/
├── README.md
├── app.py               # Streamlit dashboard
├── main.py              # Training & evaluation pipeline
├── requirements.txt
├── LICENSE
├── .gitignore
├── outputs/             # Leaderboard, results CSV, charts, best model
│   └── .gitkeep
└── src/
    ├── __init__.py
    ├── generate_data.py # Synthetic data generation
    ├── data_loader.py   # Loading & feature engineering
    └── model.py         # Model training & selection
```

## 🚀 Quick Start

Requires **Python 3.10 or newer**.

```bash
# 1. Clone the repository
git clone https://github.com/Divya-techie-cmd/Multi-Agent-Collaboration.git
cd Multi-Agent-Collaboration

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate the dataset
python -m src.generate_data

# 5. Train and evaluate the models
python main.py

# 6. Launch the dashboard
streamlit run app.py
```

## 📤 Outputs

After running `main.py`, the `outputs/` folder contains:

- 🏅 Model leaderboard
- 📄 Results CSV
- 📈 Charts
- 💾 The best trained model (saved with joblib)

## 🧰 Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python |
| Data | pandas, NumPy |
| Machine Learning | scikit-learn, joblib |
| Visualization | Matplotlib |
| App | Streamlit |

## 🔭 Future Improvements

- Add hyperparameter tuning (GridSearchCV / Optuna)
- Add SHAP-based feature explanations
- Validate against real multi-agent experiment logs

## 👤 Author

**Divytosh Upadhyay**
[![GitHub](https://img.shields.io/badge/GitHub-Divya--techie--cmd-181717?logo=github)](https://github.com/Divya-techie-cmd)

---

<div align="center">

⭐ If you found this project useful, consider giving it a star!

</div>
