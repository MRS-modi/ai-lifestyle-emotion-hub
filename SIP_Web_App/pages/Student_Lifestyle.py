from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
import streamlit as st

st.set_page_config(
    page_title="Student Lifestyle Project | SIP30054",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

APP_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = Path(__file__).resolve().parents[2]
PROJ_DIR = ROOT_DIR / "Student_Lifestyle_Project"
MODEL_PATH = PROJ_DIR / "models" / "best_depression_model.pkl"
OUT_DIR = PROJ_DIR / "outputs"

css_file = APP_DIR / "assets" / "style.css"
if css_file.exists():
    st.markdown(f"<style>{css_file.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

nav1, nav2, nav3 = st.columns(3)
with nav1:
    if st.button("🏠 Hub Home", key="sl_nav_home", width='stretch', help="Back to the SIP30054 landing hub."):
        st.switch_page("app.py")
with nav2:
    if st.button("📊 Student Lifestyle", key="sl_nav_self", width='stretch', help="Current page: Student Lifestyle Project."):
        st.switch_page("pages/Student_Lifestyle.py")
with nav3:
    if st.button("🎭 Human Emotions", key="sl_nav_emo", width='stretch', help="Switch to the Human Emotions recognition page."):
        st.switch_page("pages/Human_Emotion.py")

st.markdown(
    """
    <div class="hero-3d" title="Student Lifestyle Project header">
        <div class="hero-3d-inner">
            <div class="sip-pill" title="Project domain">SIP30054 • STUDENT LIFESTYLE ML</div>
            <h1>Student Lifestyle &amp; Well-Being Analysis</h1>
            <p>
                Predict student depression/well-being patterns from lifestyle habits, inspect
                <span class="crimson-text">Feature Importance &amp; Model Metrics</span>, and browse
                <span class="crimson-text">student_lifestyle_cleaned.csv</span>.
            </p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading cleaned lifestyle dataset...")
def load_csv_safe(path: Path):
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df.columns = [
        "Feature" if c == "Unnamed: 0" else str(c).replace(":", "_")
        for c in df.columns
    ]
    return df


@st.cache_resource(show_spinner="Loading lifestyle model...")
def load_lifestyle_model(path: Path):
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception:
        return None


@st.cache_resource(show_spinner="Preparing prediction engine...")
def build_fallback_model(df: pd.DataFrame, target_col: str):
    ignore_cols = {target_col, "Student_ID", "id", "ID"}
    feature_cols = [c for c in df.columns if c not in ignore_cols]
    work_df = df[feature_cols + [target_col]].dropna().copy()
    if len(work_df) > 25000:
        work_df = work_df.sample(n=25000, random_state=42)

    X_raw = work_df[feature_cols]
    y = work_df[target_col]

    cat_cols = X_raw.select_dtypes(exclude=[np.number]).columns.tolist()
    X_encoded = pd.get_dummies(X_raw, columns=cat_cols, drop_first=False)

    X_train, _, y_train, _ = train_test_split(X_encoded, y, test_size=0.2, random_state=42)
    clf = GradientBoostingClassifier(random_state=42)
    clf.fit(X_train, y_train)
    return clf, feature_cols, list(X_encoded.columns)


RISK_LOW, RISK_HIGH = 0.10, 0.25


@st.cache_resource(show_spinner="Training prediction model (first time only, ~10 seconds)...")
def train_risk_model(_df: pd.DataFrame, input_cols: list, target: str):
    """Gradient Boosting pipeline on the cleaned data + honest metrics on a 20% test split.
    (The saved Decision Tree in best_depression_model.pkl memorised the training data:
    96% train accuracy but ROC-AUC 0.54 on test, and it outputs only 0%/100% probabilities.)"""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    X, y = _df[input_cols], _df[target]
    num = X.select_dtypes(include=[np.number]).columns.tolist()
    cat = [c for c in input_cols if c not in num]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pre = ColumnTransformer([("n", StandardScaler(), num), ("c", OneHotEncoder(handle_unknown="ignore"), cat)])
    model = make_pipeline(pre, HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=300, random_state=42)).fit(Xtr, ytr)
    prob = model.predict_proba(Xte)[:, 1]
    bands = pd.cut(prob, [0, RISK_LOW, RISK_HIGH, 1], labels=["Low", "Medium", "High"], include_lowest=True)
    table = (pd.DataFrame({"band": bands, "actual": yte.values}).groupby("band", observed=True)
             .agg(students=("actual", "size"), actual=("actual", "mean")).reset_index())
    table.columns = ["Risk band", "Test students", "Actual depression %"]
    table["Actual depression %"] = (table["Actual depression %"] * 100).round(1)
    return model, roc_auc_score(yte, prob), table

cleaned_df = load_csv_safe(OUT_DIR / "student_lifestyle_cleaned.csv")
feat_imp_df = load_csv_safe(OUT_DIR / "feature_importance.csv")
eval_df = load_csv_safe(OUT_DIR / "model_evaluation_results.csv")
final_res_df = load_csv_safe(OUT_DIR / "final_model_results.csv")

tab1, tab2, tab3 = st.tabs([
    "🔮 Live Prediction",
    "📈 Model Metrics & Features",
    "🗂️ Cleaned Dataset",
])

with tab1:
    if cleaned_df is None:
        st.warning("`student_lifestyle_cleaned.csv` not found.")
    else:
        TARGET = "Depression"
        input_cols = [c for c in cleaned_df.columns if c not in {TARGET, "Student_ID"}]
        risk_model, auc, band_table = train_risk_model(cleaned_df, input_cols, TARGET)
        base_rate = cleaned_df[TARGET].mean()
        st.caption(
            f"Engine: Gradient Boosting trained on `student_lifestyle_cleaned.csv` "
            f"(ROC-AUC {auc:.2f} on a 20% test split). It gives a risk probability, not a yes/no answer."
        )

        st.subheader("Configure Lifestyle Inputs")
        user_inputs = {}
        cols_grid = st.columns(2)
        for idx, col in enumerate(input_cols):
            series = cleaned_df[col].dropna()
            with cols_grid[idx % 2]:
                if pd.api.types.is_numeric_dtype(series):
                    min_val, max_val, med_val = float(series.min()), float(series.max()), float(series.median())
                    if pd.api.types.is_integer_dtype(series):
                        user_inputs[col] = st.slider(col, int(min_val), int(max_val), int(round(med_val)),
                                                     help=f"{col}: {int(min_val)} to {int(max_val)}")
                    else:
                        user_inputs[col] = st.slider(col, min_val, max_val, med_val,
                                                     step=max((max_val - min_val) / 100.0, 0.01),
                                                     help=f"{col}: {min_val:.2f} to {max_val:.2f}")
                else:
                    user_inputs[col] = st.selectbox(col, options=sorted(series.astype(str).unique().tolist()),
                                                    help=f"Select {col}")

        if st.button("Run Prediction", type="primary", help="Estimate depression risk for these inputs."):
            try:
                prob = float(risk_model.predict_proba(pd.DataFrame([user_inputs])[input_cols])[0, 1])
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
            else:
                level = "Low" if prob < RISK_LOW else "Medium" if prob < RISK_HIGH else "High"
                {"Low": st.success, "Medium": st.warning, "High": st.error}[level](
                    f"**Estimated depression risk: {prob * 100:.1f}% ({level})**")
                st.progress(min(prob, 1.0))
                st.caption(f"Dataset average is {base_rate * 100:.1f}%, so this is {prob / base_rate:.1f}x the average. "
                           "This is only an estimate from a synthetic dataset, not a medical diagnosis.")

with tab2:
    if cleaned_df is not None:
        _, auc2, bands2 = train_risk_model(cleaned_df, [c for c in cleaned_df.columns if c not in {"Depression", "Student_ID"}], "Depression")
        st.subheader("Model used in this app")
        st.write(f"Gradient Boosting, ROC-AUC **{auc2:.2f}**. Students the model put in each risk band, "
                 "and how many of them were actually depressed (test set):")
        st.dataframe(bands2, width='stretch', hide_index=True)
        st.info("Accuracy alone is misleading here: only ~10% of students are depressed, so saying 'No' for everyone "
                "already gives ~90% accuracy (Logistic Regression below has 0 recall). The dataset is synthetic with weak "
                "feature-target relationships, so no model reaches ROC-AUC above ~0.70.")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Feature Importance (Random Forest)")
        if feat_imp_df is not None:
            st.dataframe(feat_imp_df, width='stretch', hide_index=True)
            num_cols = feat_imp_df.select_dtypes(include=[np.number]).columns.tolist()
            str_cols = feat_imp_df.select_dtypes(exclude=[np.number]).columns.tolist()
            if str_cols and num_cols:
                chart_df = feat_imp_df[[str_cols[0], num_cols[0]]].head(15).copy()
                chart_df.columns = ["Feature", "Importance"]
                st.bar_chart(chart_df.set_index("Feature")["Importance"], color="#dc2626")
        else:
            st.info("`feature_importance.csv` not found.")

    with c2:
        st.subheader("Model Evaluation Results")
        if eval_df is not None:
            st.dataframe(eval_df, width='stretch', hide_index=True)
        else:
            st.info("`model_evaluation_results.csv` not found.")

        if final_res_df is not None and not (eval_df is not None and final_res_df.equals(eval_df)):
            st.subheader("Final Model Results")
            st.dataframe(final_res_df, width='stretch', hide_index=True)

with tab3:
    if cleaned_df is not None:
        r1, r2, r3 = st.columns(3)
        r1.metric("Rows", f"{cleaned_df.shape[0]:,}", help="Total cleaned rows.")
        r2.metric("Columns", f"{cleaned_df.shape[1]:,}", help="Total columns.")
        r3.metric("Missing Values", f"{int(cleaned_df.isna().sum().sum()):,}", help="Remaining missing cells.")
        st.dataframe(cleaned_df.head(200), width='stretch')
    else:
        st.info("`student_lifestyle_cleaned.csv` not found.")
