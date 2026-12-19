# SIP30054 — Intelligent AI Applications Web Portal
# AI Lifestyle & Emotion Intelligence Hub

A unified **Streamlit** multi-page web application for **SIP30054 (Building Intelligent Applications with AI Tools)** at Madhav Institute of Technology & Science (MITS), Gwalior. It provides a common landing hub with top navigation and 3D-styled cards that route to two dedicated project workspaces: **Student Lifestyle Project** and **Human Emotions Project**.

## Portal & UI Highlights

- **Landing Hub (`app.py`):** Introduces SIP30054, displays program metrics, and offers two primary buttons (`Open Student Lifestyle Project →` and `Open Human Emotions Project →`) plus top navigation.
- **Top Navigation & Sidebar-Free Layout:** Default Streamlit sidebar is hidden via `assets/style.css`; pages switch using `st.switch_page(...)` and top navigation buttons.
- **Black & Crimson 3D Theme:** Custom obsidian/crimson styling, hover-tilt 3D cards (equalized flex heights so action buttons stay aligned), hover tooltips (`help` and `title` attributes), and a compact camera snapshot box.
- **Student Lifestyle Page (`pages/Student_Lifestyle.py`):**
  - **Live Prediction:** Interactive sliders and dropdowns inferred from `student_lifestyle_cleaned.csv` with class probability output.
  - **Model Metrics & Features:** Feature importance table and Altair-safe bar chart (normalizes `Unnamed: 0` / colon headers), plus model evaluation and final results tables.
  - **Cleaned Dataset:** Row/column/missing-value summary and preview of `student_lifestyle_cleaned.csv`.
- **Human Emotions Page (`pages/Human_Emotion.py`):**
  - **Emotion Predictor:** Switch between `best_emotion_model.keras` and `final_emotion_model.keras`, toggle pixel normalization (`0–1` vs `0–255`), upload an image or use the compact camera input, and view per-class confidence scores.
  - **Training & Test Evaluation:** Displays `test_evaluation_results.csv`, `training_history.csv` (table + chart), and `emotion_label_mapping.csv`.
  - **Dataset & Hygiene Logs:** Summarizes and previews `cleaned_dataset.csv`, `train_dataset.csv`, `validation_dataset.csv`, `test_dataset.csv`, `duplicate_images.csv`, and `corrupted_images.csv`.

## Folder Structure

```text
Sip_project/
├── Human_Emotion_Project/
│   ├── Data/
│   │   ├── Angry/
│   │   ├── Fear/
│   │   ├── Happy/
│   │   ├── Sad/
│   │   └── Suprise/
│   ├── models/
│   │   ├── best_emotion_model.keras
│   │   ├── final_emotion_model.keras
│   │   └── emotion_classes.json
│   ├── outputs/
│   │   ├── cleaned_dataset.csv
│   │   ├── corrupted_images.csv
│   │   ├── duplicate_images.csv
│   │   ├── emotion_label_mapping.csv
│   │   ├── test_dataset.csv
│   │   ├── test_evaluation_results.csv
│   │   ├── training_history.csv
│   │   ├── train_dataset.csv
│   │   └── validation_dataset.csv
│   └── Human_Emotion.ipynb
├── SIP_Web_App/
│   ├── assets/
│   │   └── style.css
│   ├── pages/
│   │   ├── Human_Emotion.py
│   │   └── Student_Lifestyle.py
│   ├── app.py
│   ├── README.md
│   └── requirements.txt
└── Student_Lifestyle_Project/
    ├── models/
    │   └── best_depression_model.pkl
    ├── outputs/
    │   ├── feature_importance.csv
    │   ├── final_model_results.csv
    │   ├── model_evaluation_results.csv
    │   └── student_lifestyle_cleaned.csv
    ├── Dataset_csv.ipynb
    └── student_lifestyle.csv
