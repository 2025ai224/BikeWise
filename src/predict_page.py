import json
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.cockpit import dial, display, make_cockpit, set_sky
from src.predict import load_tuned_model, predict_demand
from src.scene import RENTALS_PER_BIKE, make_scene


# Project paths
PROJECT_FOLDER = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_FOLDER / "data" / "processed" / "bike_processed.csv"
MODEL_PATH = PROJECT_FOLDER / "models" / "tuned_model.pth"
INPUT_SCALER_PATH = PROJECT_FOLDER / "models" / "input_scaler.pkl"
TARGET_SCALER_PATH = PROJECT_FOLDER / "models" / "target_scaler.pkl"
PARAMS_PATH = PROJECT_FOLDER / "artifacts" / "optuna" / "best_params.json"
PREDICTIONS_PATH = PROJECT_FOLDER / "artifacts" / "test_predictions.csv"

BLUE = "#1F6FC4"
CORAL = "#E8562F"
DARK = "#10263B"

# Names shown on the page. The dataset stores them as numbers.
MONTHS = [
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December"
]
DAYS = [
    "Sunday", "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday"
]
WEATHER = {"Clear": 1, "Cloudy": 2, "Light rain or snow": 3}
SEASONS = {
    1: 1, 2: 1, 3: 1, 4: 2, 5: 2, 6: 2,
    7: 3, 8: 3, 9: 3, 10: 4, 11: 4, 12: 4
}


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model_assets(input_size):

    with open(PARAMS_PATH, "r") as file:
        best_params = json.load(file)

    model = load_tuned_model(
        input_size=input_size,
        hidden_size=best_params["hidden_size"]
    )

    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))

    input_scaler = joblib.load(INPUT_SCALER_PATH)
    target_scaler = joblib.load(TARGET_SCALER_PATH)

    return model, input_scaler, target_scaler


def hour_name(hour):
    """Change 17 into '5 pm'."""

    suffix = "am" if hour < 12 else "pm"
    return f"{hour % 12 or 12} {suffix}"


def predict_day(values, columns, model, input_scaler, target_scaler):
    """Predict the rentals for all 24 hours of the chosen day."""

    results = []

    for hour in range(24):

        values["hr"] = hour
        input_df = pd.DataFrame([values], columns=columns)

        # Same scaling as in training
        scaled = predict_demand(model, input_scaler.transform(input_df))

        # Back to the real number of bikes. It cannot be negative.
        bikes = target_scaler.inverse_transform([[scaled]])[0][0]
        results.append(max(0, round(float(bikes))))

    return results


def show_scene(place, hour, weather, bikes, day, month, average, readings):
    """Draw the street and the handlebar for one hour, and give the page the same sky."""

    if bikes >= average:
        compare = f"{bikes / average:.1f} times an average hour"
    else:
        compare = f"{bikes / average:.0%} of an average hour"

    when = f"{day} in {month}, {hour_name(hour)}"

    month_number = MONTHS.index(month) + 1

    # The needle starts where it was the last time
    old_bikes = st.session_state.get("needle", 0)
    st.session_state.needle = bikes

    cockpit = make_cockpit([
        dial("Humidity", readings["humidity"], 0, 100, readings["humidity"], "%"),
        dial("Temperature", readings["celsius"], -10, 40, readings["celsius"], "°C"),
        dial("Bikes this hour", bikes, 0, 1000, f"{bikes:,}", start=old_bikes, big=True),
        dial("Wind", readings["wind"], 0, 60, readings["wind"], "km/h", steps=6),
        display("Time", hour_name(hour), day)
    ])

    place.html(
        set_sky(hour, weather)
        + make_scene(hour, weather, bikes, month_number, when, compare)
        + cockpit
    )


def show_day_tab(day_bikes, hour):

    busiest = int(np.argmax(day_bikes))
    quietest = int(np.argmin(day_bikes))

    st.subheader(
        f"Busiest at {hour_name(busiest)}, quietest at {hour_name(quietest)}"
    )
    st.write(
        f"The model expects {sum(day_bikes):,} rentals over the whole day. "
        "The orange bar is the hour you picked."
    )

    chart_df = pd.DataFrame({
        "Hour of the day": range(24),
        "Bikes rented": day_bikes,
        "Bar": ["Picked hour" if h == hour else "Other hours" for h in range(24)]
    })

    st.bar_chart(
        chart_df,
        x="Hour of the day",
        y="Bikes rented",
        color="Bar",
        height=340
    )


def result_bar(name, bikes, note, color, longest):
    """Return one bar of the game result as HTML."""

    width = bikes / longest * 100

    return (
        f'<div class="result"><div class="name"><span>{name}</span>'
        f"<span>{bikes:,} bikes{note}</span></div>"
        f'<div class="track"><div class="bar" style="width:{width:.0f}%;background:{color}"></div></div></div>'
    )


def show_game_tab(bike_df):
    """The visitor and the model both guess a real hour from the test data."""

    if not PREDICTIONS_PATH.exists():
        st.info("The game needs test results. Run: python -m src.test_evaluation")
        return

    predictions_df = pd.read_csv(PREDICTIONS_PATH)

    # The test data is the last part of the dataset
    test_df = bike_df.tail(len(predictions_df)).reset_index(drop=True)

    # Streamlit runs the file again after every click,
    # so the question and the score are kept in session_state
    state = st.session_state

    if "record" not in state:
        state.record = random.randrange(len(test_df))
        state.checked = False
        state.you = 0
        state.model = 0

    row = test_df.iloc[state.record]
    actual = round(predictions_df["Actual"][state.record])
    predicted = max(0, round(predictions_df["Predicted"][state.record]))

    weather_names = {1: "clear", 2: "cloudy", 3: "rain or snow", 4: "a storm"}

    st.html(
        '<div class="question">'
        f"{DAYS[int(row['weekday'])]} in {MONTHS[int(row['mnth']) - 1]} 2012, "
        f"{hour_name(int(row['hr']))}. "
        f"It is {row['temp'] * 47 - 8:.0f} °C and "
        f"{weather_names[int(row['weathersit'])]}. "
        "How many bikes were rented in that hour?</div>"
    )

    guess = st.slider(
        "Your guess", 0, 1000, 200, step=5, disabled=state.checked
    )

    if not state.checked:

        if st.button("Check my guess", type="primary"):

            your_miss = abs(guess - actual)
            model_miss = abs(predicted - actual)

            state.checked = True
            state.winner = "nobody"

            if your_miss < model_miss:
                state.winner = "you"
                state.you += 1
            elif model_miss < your_miss:
                state.winner = "model"
                state.model += 1

            st.rerun()

    else:

        messages = {
            "you": "You beat the model!",
            "model": "The model was closer this time.",
            "nobody": "A tie. You think like a neural network."
        }
        st.subheader(messages[state.winner])

        longest = max(actual, guess, predicted, 1)

        st.html(
            result_bar("Real answer", actual, "", DARK, longest)
            + result_bar("You", guess, f", off by {abs(guess - actual)}", CORAL, longest)
            + result_bar("BikeWise", predicted, f", off by {abs(predicted - actual)}", BLUE, longest)
        )

        if st.button("Next question", type="primary"):
            state.record = random.randrange(len(test_df))
            state.checked = False
            st.rerun()

    st.write(f"Score: you {state.you}, model {state.model}")


def show_predict_page():

    bike_df = load_dataset()
    columns = [column for column in bike_df.columns if column != "cnt"]
    average = bike_df["cnt"].mean()

    model, input_scaler, target_scaler = load_model_assets(len(columns))

    # The street is drawn here, after the controls below are read
    scene = st.empty()

    # Controls
    hour_column, play_column = st.columns([5, 1], vertical_alignment="bottom")

    hour = hour_column.select_slider(
        "Hour", options=range(24), value=17, format_func=hour_name
    )
    play = play_column.button("Play the day", type="primary", width="stretch")

    col1, col2, col3 = st.columns(3)

    month = col1.selectbox("Month", MONTHS, index=5)
    day = col2.selectbox("Day", DAYS, index=3)
    weather_name = col3.selectbox("Weather", list(WEATHER))

    month_number = MONTHS.index(month) + 1
    weather = WEATHER[weather_name]

    # The slider starts at the usual temperature of the chosen month.
    # Dataset scale: 0 is -8 °C and 1 is 39 °C
    usual = bike_df.loc[bike_df["mnth"] == month_number, "temp"].median()

    col4, col5, col6 = st.columns(3)

    celsius = col4.slider(
        "Temperature (°C)", -7, 39, round(usual * 47 - 8), key=f"temp_{month}"
    )
    humidity = col5.slider("Humidity (%)", 0, 100, 60)
    wind = col6.slider("Wind (km/h)", 0, 57, 13)

    temp = (celsius + 8) / 47

    # "Feels like" temperature: average of hours with a similar temperature
    similar = bike_df[(bike_df["temp"] - temp).abs() < 0.03]

    weekday = DAYS.index(day)

    values = {
        "season": SEASONS[month_number],
        "yr": 1,                                   # 2012, the newest year
        "mnth": month_number,
        "hr": hour,
        "holiday": 0,
        "weekday": weekday,
        "workingday": 1 if 1 <= weekday <= 5 else 0,
        "weathersit": weather,
        "temp": temp,
        "atemp": similar["atemp"].mean(),
        "hum": humidity / 100,
        "windspeed": wind / 67
    }

    day_bikes = predict_day(
        values, columns, model, input_scaler, target_scaler
    )

    readings = {"celsius": celsius, "humidity": humidity, "wind": wind}

    # Play all 24 hours, then go back to the chosen hour
    if play:
        for h in range(24):
            show_scene(scene, h, weather, day_bikes[h], day, month, average, readings)
            time.sleep(0.45)

    show_scene(scene, hour, weather, day_bikes[hour], day, month, average, readings)

    st.caption(
        f"The street gets one more bike for every {RENTALS_PER_BIKE} rentals. "
        "Predictions use 2012 demand on a normal day, not a holiday."
    )

    day_tab, game_tab = st.tabs(["This day, hour by hour", "Beat the model"])

    with day_tab:
        show_day_tab(day_bikes, hour)

    with game_tab:
        show_game_tab(bike_df)
