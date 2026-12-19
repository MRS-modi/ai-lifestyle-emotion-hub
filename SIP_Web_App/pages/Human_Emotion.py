import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

st.set_page_config(
    page_title="Human Emotions Project | SIP30054",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

APP_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = Path(__file__).resolve().parents[2]
PROJ_DIR = ROOT_DIR / "Human_Emotion_Project"
MODELS_DIR = PROJ_DIR / "models"
OUT_DIR = PROJ_DIR / "outputs"

DEFAULT_CLASSES = ["Angry", "Fear", "Happy", "Sad", "Suprise"]

css_file = APP_DIR / "assets" / "style.css"
if css_file.exists():
    st.markdown(f"<style>{css_file.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

nav1, nav2, nav3 = st.columns(3)
with nav1:
    if st.button("🏠 Hub Home", key="he_nav_home", width='stretch', help="Back to the SIP30054 landing hub."):
        st.switch_page("app.py")
with nav2:
    if st.button("📊 Student Lifestyle", key="he_nav_sl", width='stretch', help="Switch to the Student Lifestyle project page."):
        st.switch_page("pages/Student_Lifestyle.py")
with nav3:
    if st.button("🎭 Human Emotions", key="he_nav_self", width='stretch', help="Current page: Human Emotions Recognition."):
        st.switch_page("pages/Human_Emotion.py")

st.markdown(
    """
    <div class="hero-3d" title="Human Emotions Recognition workspace">
        <div class="hero-3d-inner">
            <div class="sip-pill" title="Deep learning vision project">SIP30054 • HUMAN EMOTIONS CNN</div>
            <h1>Human Emotions Recognition</h1>
            <p>
                Predict emotions (<span class="crimson-text">Angry, Fear, Happy, Sad, Suprise</span>) from an uploaded image
                or a compact camera snapshot, and inspect training curves &amp; dataset hygiene logs.
            </p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading Keras CNN model...")
def load_keras_model(model_path: Path):
    import tensorflow as tf
    return tf.keras.models.load_model(model_path)


@st.cache_data
def load_classes(models_dir: Path, out_dir: Path):
    mapping_csv = out_dir / "emotion_label_mapping.csv"
    if mapping_csv.exists():
        mdf = pd.read_csv(mapping_csv)
        if mdf.shape[1] >= 2:
            label_col = next(
                (c for c in mdf.columns if any(k in c.lower() for k in ["emotion", "label", "class"])),
                mdf.columns[0],
            )
            idx_col = next((c for c in mdf.columns if c != label_col and pd.api.types.is_integer_dtype(mdf[c])), None)
            if idx_col is not None:
                ordered = mdf.sort_values(idx_col)[label_col].astype(str).tolist()
                if ordered:
                    return ordered

    json_path = models_dir / "emotion_classes.json"
    if json_path.exists():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [str(x) for x in data]
        if isinstance(data, dict):
            keys = list(data.keys())
            if all(str(k).isdigit() for k in keys):
                return [str(data[str(i)]) for i in sorted(int(k) for k in keys)]
            vals = list(data.values())
            if all(isinstance(v, int) for v in vals):
                return [k for k, _ in sorted(data.items(), key=lambda kv: kv[1])]
            return [str(v) for v in vals]
    return DEFAULT_CLASSES


@st.cache_data(show_spinner="Loading CSV logs...")
def read_csv_optional(path: Path):
    if path.exists():
        return pd.read_csv(path)
    return None


model_choice = st.selectbox(
    "Saved Keras Model",
    options=["best_emotion_model.keras", "final_emotion_model.keras"],
    index=0,
    help="Best = checkpoint with the lowest validation loss. Final = model after the last epoch.",
)

class_names = load_classes(MODELS_DIR, OUT_DIR)
selected_model_path = MODELS_DIR / model_choice

tab1, tab2, tab3 = st.tabs([
    "📷 Emotion Predictor",
    "📉 Training & Test Evaluation",
    "🧹 Dataset & Hygiene Logs",
])

with tab1:
    if not selected_model_path.exists():
        st.error(f"Model not found at `{selected_model_path}`")
    else:
        try:
            model = load_keras_model(selected_model_path)
            input_shape = model.input_shape
            if isinstance(input_shape, list):
                input_shape = input_shape[0]
            _, h, w, channels = input_shape
            h, w, channels = h or 96, w or 96, channels or 3
        except Exception as exc:
            st.error(f"Failed to load Keras model: {exc}")
            model = None

        if model is not None:
            st.caption(
                f"Model: `{model_choice}` • Input: `{h}×{w}` (channels=`{channels}`) • "
                "Note: Test accuracy is ~53.4%, so lower-confidence scores (<60%) can be uncertain on unseen photos."
            )

            up_col, cam_col = st.columns([1.2, 1], gap="large")
            with up_col:
                uploaded_file = st.file_uploader(
                    "Upload Photo (JPG, JPEG, PNG)",
                    type=["jpg", "jpeg", "png"],
                    help="Upload an image file to predict emotion.",
                )
            with cam_col:
                camera_file = st.camera_input(
                    "Compact Camera Snapshot",
                    help="Allow browser camera permission to take a photo directly.",
                )

            source_file = uploaded_file or camera_file

            if source_file is not None:
                pil_img = Image.open(source_file)
                col_img, col_res = st.columns([1, 1.3], gap="large")

                with col_img:
                    st.image(pil_img, caption="Selected Image", width='stretch')

                img_resized = pil_img.convert("L" if channels == 1 else "RGB").resize((w, h))
                arr = np.asarray(img_resized, dtype=np.float32)
                if channels == 1 and arr.ndim == 2:
                    arr = np.expand_dims(arr, axis=-1)
                arr = arr / 255.0  # same scaling as training (rescale=1/255)
                batch = np.expand_dims(arr, axis=0)

                preds = model.predict(batch, verbose=0)[0]
                top_idx = int(np.argmax(preds))
                top_label = class_names[top_idx] if top_idx < len(class_names) else f"Class {top_idx}"
                top_conf = float(preds[top_idx]) * 100.0

                with col_res:
                    st.subheader("Prediction Result")
                    if top_conf < 60.0:
                        st.warning(f"**Top Guess:** {top_label} ({top_conf:.2f}% — low confidence; check all class scores below)")
                    else:
                        st.success(f"**Predicted Emotion:** {top_label} ({top_conf:.2f}%)")

                    labels_aligned = (
                        class_names[: len(preds)]
                        if len(class_names) >= len(preds)
                        else class_names + [f"Class {i}" for i in range(len(class_names), len(preds))]
                    )
                    prob_df = pd.DataFrame({
                        "Emotion": labels_aligned,
                        "Confidence": [round(float(p), 4) for p in preds],
                    }).sort_values("Confidence", ascending=False)
                    st.caption("This model knows only 5 emotions (no Neutral), so a neutral face is forced into one of them. "
                               "Angry and Fear are the weakest classes (recall 17% and 10% on the test set).")
                    st.bar_chart(prob_df.set_index("Emotion")["Confidence"], color="#dc2626")
                    st.dataframe(prob_df, width='stretch', hide_index=True)

with tab2:
    st.caption("Evaluates how the CNN performed on unseen test data and across training epochs.")
    test_eval_df = read_csv_optional(OUT_DIR / "test_evaluation_results.csv")
    history_df = read_csv_optional(OUT_DIR / "training_history.csv")
    mapping_df = read_csv_optional(OUT_DIR / "emotion_label_mapping.csv")

    st.subheader("Test Evaluation Results")
    if test_eval_df is not None:
        st.dataframe(test_eval_df, width='stretch', hide_index=True)
    else:
        st.info("`test_evaluation_results.csv` not found.")

    st.subheader("Training History")
    if history_df is not None:
        st.dataframe(history_df, width='stretch', hide_index=True)
        numeric_cols = history_df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            st.line_chart(history_df[numeric_cols])
    else:
        st.info("`training_history.csv` not found.")

    if mapping_df is not None:
        st.subheader("Emotion Label Mapping")
        st.dataframe(mapping_df, width='stretch', hide_index=True)

with tab3:
    st.caption("Shows dataset cleaning, train/validation/test splits, duplicates, and corrupted image logs.")
    hygiene_files = {
        "Cleaned Dataset": "cleaned_dataset.csv",
        "Train Split": "train_dataset.csv",
        "Validation Split": "validation_dataset.csv",
        "Test Split": "test_dataset.csv",
        "Duplicate Images": "duplicate_images.csv",
        "Corrupted Images": "corrupted_images.csv",
    }

    summary_rows = []
    loaded_tables = {}
    for label, fname in hygiene_files.items():
        df = read_csv_optional(OUT_DIR / fname)
        loaded_tables[label] = df
        summary_rows.append({
            "Artifact": label,
            "File": fname,
            "Rows": len(df) if df is not None else "Missing",
            "Columns": df.shape[1] if df is not None else "-",
        })

    st.dataframe(pd.DataFrame(summary_rows), width='stretch', hide_index=True)
    chosen_table = st.selectbox("Inspect CSV Table", options=list(hygiene_files.keys()), help="Choose a CSV file to preview its first 200 rows.")
    active_df = loaded_tables[chosen_table]
    if active_df is not None:
        st.dataframe(active_df.head(200), width='stretch')
    else:
        st.info(f"`{hygiene_files[chosen_table]}` not found.")
