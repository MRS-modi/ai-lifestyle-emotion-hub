from pathlib import Path
import streamlit as st

st.set_page_config(
    page_title="SIP30054 | Intelligent AI Applications Hub",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

APP_DIR = Path(__file__).resolve().parent
css_file = APP_DIR / "assets" / "style.css"
if css_file.exists():
    st.markdown(f"<style>{css_file.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

# Top Navigation Bar (Replaces Sidebar)
st.markdown(
    '<div class="top-nav-wrap" title="Top navigation bar for SIP30054">'
    '<span class="nav-brand" title="Course code and title">SIP30054 • AI TOOLS PORTAL</span>'
    '<span style="color:#a1a1aa; font-size:0.85rem;" title="Hover over any button or card to see what it does">Hover over any element for details</span>'
    "</div>",
    unsafe_allow_html=True,
)

nav1, nav2, nav3 = st.columns(3)
with nav1:
    if st.button("🏠 Hub Home", width='stretch', help="You are currently on the SIP30054 overview hub."):
        st.switch_page("app.py")
with nav2:
    if st.button("📊 Student Lifestyle", width='stretch', help="Go to Student Lifestyle prediction, metrics, and cleaned dataset."):
        st.switch_page("pages/Student_Lifestyle.py")
with nav3:
    if st.button("🎭 Human Emotions", width='stretch', help="Go to Human Emotions image/webcam predictor, evaluation, and dataset logs."):
        st.switch_page("pages/Human_Emotion.py")

# 3D Hero Section
st.markdown(
    """
    <div class="hero-3d" title="Overview of the SIP30054 program and two active projects">
        <div class="hero-3d-inner">
            <div class="sip-pill" title="SIP30054 Course Tag">SIP30054 • BUILDING INTELLIGENT APPLICATIONS WITH AI TOOLS</div>
            <h1>Intelligent AI Applications Hub</h1>
            <p>
                In <span class="crimson-text">SIP30054</span>, we are learning how to build intelligent applications with AI tools—covering
                data cleaning, model training &amp; evaluation, and interactive web deployment across two projects:
                <span class="crimson-text">Student Lifestyle</span> and <span class="crimson-text">Human Emotions</span>.
            </p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3 = st.columns(3)
m1.metric("Course", "SIP30054", help="Building Intelligent Applications with AI Tools.")
m2.metric("AI Models", "ML + CNN", help="Tabular classification (Gradient Boosting) for Student Lifestyle and Deep Learning CNN (.keras) for Emotions.")
m3.metric("Workspaces", "2 Projects", help="Two dedicated project pages accessible via the buttons below or top bar.")

st.markdown("### Choose Your Project")

col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown(
        """
        <div class="card-3d-box" title="Student Lifestyle Project: predicts student depression/well-being patterns from lifestyle habits">
            <div class="card-3d-surface">
                <h3>📊 Student Lifestyle Project</h3>
                <p>
                    Analyzes daily routines and lifestyle factors (study hours, sleep, stress, CGPA, social media, physical activity)
                    using a <span class="crimson-text">Gradient Boosting</span> model trained on the cleaned dataset.
                </p>
                <ul>
                    <li><strong>Live Prediction:</strong> Test custom student lifestyle values</li>
                    <li><strong>Model Metrics &amp; Features:</strong> View top features &amp; model scores</li>
                    <li><strong>Cleaned Dataset:</strong> Browse the preprocessed student records</li>
                </ul>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button(
        "Open Student Lifestyle Project →",
        key="hub_btn_lifestyle",
        type="primary",
        width='stretch',
        help="Opens the Student Lifestyle page with live prediction, feature importance, evaluation metrics, and cleaned dataset.",
    ):
        st.switch_page("pages/Student_Lifestyle.py")

with col2:
    st.markdown(
        """
        <div class="card-3d-box" title="Human Emotions Project: classifies Angry, Fear, Happy, Sad, and Suprise from photos or webcam">
            <div class="card-3d-surface">
                <h3>🎭 Human Emotions Project</h3>
                <p>
                    Recognizes facial emotions (<span class="crimson-text">Angry, Fear, Happy, Sad, Suprise</span>) from uploaded
                    photos or webcam snapshots using your trained <span class="crimson-text">.keras</span> CNN model.
                    <br>
                </p>
                <ul>
                    <li><strong>Emotion Predictor:</strong> Upload a photo or take a compact camera snapshot</li>
                    <li><strong>Training &amp; Test Metrics:</strong> Accuracy, loss curves &amp; test evaluation</li>
                    <li><strong>Dataset &amp; Hygiene Logs:</strong> Train/val/test splits, duplicates &amp; corrupt logs</li>
                </ul>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button(
        "Open Human Emotions Project →",
        key="hub_btn_emotion",
        type="primary",
        width='stretch',
        help="Opens the Human Emotions page with image upload/webcam prediction, training history, and dataset hygiene logs.",
    ):
        st.switch_page("pages/Human_Emotion.py")
