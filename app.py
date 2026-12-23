import pandas as pd
import streamlit as st

from src.evaluate import evaluate_model
from src.performance_page import TRIALS_PATH, show_performance_page
from src.predict_page import (
    DATA_PATH, INPUT_SCALER_PATH, MODEL_PATH, PARAMS_PATH, PREDICTIONS_PATH,
    PROJECT_FOLDER, TARGET_SCALER_PATH, load_dataset, show_predict_page
)

from src.viva_page import show_viva_page


# Group members and registration numbers
STUDENTS = {
    "Abdullah Abuzar": "2025-AI-224",
    "Muhammad Abdullah": "2025-AI-210",
    "Muhammed Hamza": "2025-AI-231",
    "Talha Irshad": "2025-AI-229"
}

PAGES = ["Home", "Bike Demand", "Model Performance", "Viva", "About"]


st.set_page_config(page_title="BikeWise", page_icon="🚲", layout="wide")

# session_state remembers the student and the page after every click
state = st.session_state

if "student" not in state:
    state.student = None
    state.page = "Home"


def open_page(page):
    state.page = page


def choose_student(name):
    state.student = name
    state.page = "Home"


def show_welcome():

    names = "".join(f"<span>{name}</span>" for name in STUDENTS)

    # Small floating dots: left %, top px, size px, color
    dots = [
        (4, 215, 6, "#FFB930"), (22, 190, 7, "#D9604F"), (35, 240, 9, "#FFB930"),
        (62, 285, 8, "#FFB930"), (72, 270, 11, "#D9604F"), (81, 90, 7, "#3C8F72"),
        (92, 135, 9, "#B98A2C"), (97, 430, 6, "#FFB930"), (8, 520, 8, "#B98A2C")
    ]
    dots_html = "".join(
        f'<div class="dot" style="left:{x}%;top:{y}px;width:{size}px;'
        f'height:{size}px;background:{color};animation-delay:-{y / 60:.1f}s"></div>'
        for x, y, size, color in dots
    )

    st.html(f'''
    <div class="welcome">
      {dots_html}
      <div class="logo">
        <div class="ring outer"></div><div class="ring inner"></div>
        <div class="center">BW</div>
      </div>
      <div class="chip">DEEP LEARNING PROJECT</div>
      <div class="welcome-to">Welcome to</div>
      <div class="big-name">Bike<span>Wise</span></div>
      <div class="tagline">AI-Based Bike Rental Demand Predictor</div>
      <div class="typing">&gt; initialising prediction engine...</div>
      <div class="names">{names}</div>
    </div>''')

    _, middle, _ = st.columns([1, 1.3, 1])

    with middle:
        name = st.selectbox(
            "Who is giving the viva today?", list(STUDENTS),
            index=None, placeholder="Choose your name"
        )
        st.button(
            "Start", type="primary", width="stretch",
            disabled=name is None, on_click=choose_student, args=[name]
        )


def show_top_bar():

    with st.container(key="nav"):

        columns = st.columns(
            [3.6, 0.9, 1.35, 1.8, 0.85, 0.9], vertical_alignment="center"
        )

        columns[0].html(
            '<div class="brand"><i></i><b>BikeWise</b>'
            "<small>Bike Demand Predictor</small></div>"
        )

        for column, page in zip(columns[1:], PAGES):
            column.button(
                page,
                type="primary" if page == state.page else "secondary",
                width="stretch", on_click=open_page, args=[page]
            )

    left, right = st.columns([3.2, 1], vertical_alignment="center")

    left.html(
        '<div class="viva"><i></i><em>VIVA IN PROGRESS</em>'
        f"<b>{state.student}</b><small>{STUDENTS[state.student]}</small></div>"
    )
    right.button(
        "Switch student", type="primary", width="stretch",
        on_click=choose_student, args=[None]
    )

    st.html('<div class="line"></div>')


def card(label, value, note):
    return (
        f'<div class="card"><em>{label}</em><b>{value}</b>'
        f"<span>{note}</span></div>"
    )


def show_home():

    st.html('''
    <div class="hero">
      <div class="chip">BY BYTEBUDDIES</div>
      <h1>Bike Demand Predictor</h1>
      <p>A deep learning project that predicts how many bikes will be rented
      in one hour from the time and the weather.</p>
    </div>''')

    predictions_df = pd.read_csv(PREDICTIONS_PATH)
    _, _, r2 = evaluate_model(
        predictions_df["Actual"], predictions_df["Predicted"]
    )

    st.html(
        '<div class="cards">'
        + card("DATASET", f"{len(load_dataset()):,}", "Hours of bike sharing in Washington DC")
        + card("TEST R²", f"{r2:.4f}", f"On {len(predictions_df):,} unseen hours")
        + card("TUNING", f"{len(pd.read_csv(TRIALS_PATH))} trials", "Optuna, tracked in MLflow")
        + card("MODEL", "PyTorch", "Neural network with one hidden layer")
        + "</div>"
    )


def show_about():

    st.subheader("What BikeWise does")
    st.write(
        "A bike sharing company needs to know how many bikes people will want. "
        "BikeWise learned this from two years of hourly rentals in Washington DC, "
        "2011 and 2012."
    )

    st.subheader("How it works")
    st.dataframe(
        pd.DataFrame({
            "Step": ["1", "2", "3", "4", "5"],
            "What happens": [
                "Download and check the data",
                "Split by time and scale the inputs",
                f"Try {len(pd.read_csv(TRIALS_PATH))} settings and compare them",
                "Train the final model and keep the best epoch",
                "Test it on hours it never saw"
            ],
            "File": [
                "src/main.py", "src/data_loader.py", "src/tune.py",
                "src/train.py", "src/test_evaluation.py"
            ]
        }),
        hide_index=True, width="stretch"
    )

    st.subheader("The data")
    st.write("Bike Sharing Dataset from the UCI Machine Learning Repository.")
    st.dataframe(load_dataset().head(8), hide_index=True, width="stretch")

    st.subheader("Group members")
    st.dataframe(
        pd.DataFrame({
            "Name": list(STUDENTS),
            "Registration number": list(STUDENTS.values())
        }),
        hide_index=True, width="stretch"
    )


def main():

    st.html(PROJECT_FOLDER / "public" / "style.css")

    # Check required files
    required_files = [
        DATA_PATH, MODEL_PATH, INPUT_SCALER_PATH, TARGET_SCALER_PATH,
        PARAMS_PATH, PREDICTIONS_PATH, TRIALS_PATH
    ]
    missing_files = [path.name for path in required_files if not path.exists()]

    if missing_files:
        st.error(
            f"Missing files: {', '.join(missing_files)}. "
            "Follow the steps in README.md to create them."
        )
        return

    if state.student is None:
        show_welcome()
        return

    show_top_bar()

    if state.page == "Home":
        show_home()
    elif state.page == "Bike Demand":
        show_predict_page()
    elif state.page == "Model Performance":
        show_performance_page()
    elif state.page == "Viva":
        show_viva_page()
    else:
        show_about()


if __name__ == "__main__":
    main()
