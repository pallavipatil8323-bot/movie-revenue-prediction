
import os
import ast
from pathlib import Path

import pandas as pd
import requests
import streamlit as st


# ==========================================
# 1. PATH AND API CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "tmdb dataset.csv"

API_URL = os.getenv(
    "PREDICTION_API_URL",
    "http://127.0.0.1:8000/predict"
)


# ==========================================
# 2. STREAMLIT PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Movie Box Office Revenue Predictor",
    page_icon="🎬",
    layout="centered"
)


# ==========================================
# 3. LANGUAGE CODE TO FULL NAME
# ==========================================

LANGUAGE_NAMES = {
    "ar": "Arabic",
    "bn": "Bengali",
    "ca": "Catalan",
    "cn": "Chinese",
    "cs": "Czech",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "et": "Estonian",
    "eu": "Basque",
    "fa": "Persian",
    "fi": "Finnish",
    "fr": "French",
    "ga": "Irish",
    "gl": "Galician",
    "he": "Hebrew",
    "hi": "Hindi",
    "ho": "Hiri Motu",
    "hr": "Croatian",
    "hu": "Hungarian",
    "hy": "Armenian",
    "id": "Indonesian",
    "is": "Icelandic",
    "it": "Italian",
    "ja": "Japanese",
    "km": "Khmer",
    "kn": "Kannada",
    "ko": "Korean",
    "la": "Latin",
    "lt": "Lithuanian",
    "lv": "Latvian",
    "ml": "Malayalam",
    "mn": "Mongolian",
    "mr": "Marathi",
    "ms": "Malay",
    "nl": "Dutch",
    "no": "Norwegian",
    "pa": "Punjabi",
    "pl": "Polish",
    "pt": "Portuguese",
    "ru": "Russian",
    "sh": "Serbo-Croatian",
    "si": "Sinhala",
    "sk": "Slovak",
    "sl": "Slovenian",
    "sr": "Serbian",
    "sv": "Swedish",
    "ta": "Tamil",
    "te": "Telugu",
    "th": "Thai",
    "tl": "Tagalog",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "ur": "Urdu",
    "vi": "Vietnamese",
    "xx": "Unknown / Not specified",
    "zh": "Chinese",
    "zu": "Zulu"
}


def language_label(code):
    return LANGUAGE_NAMES.get(
        code,
        f"Other ({code})"
    )


# ==========================================
# 4. LOAD DATASET DROPDOWN VALUES
# ==========================================

@st.cache_data
def load_dropdown_values():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "tmdb dataset.csv is missing. "
            "Keep it in the same folder as streamlit_app.py."
        )

    frame = pd.read_csv(DATA_PATH)

    required_columns = [
        "genres",
        "original_language",
        "production_countries",
        "release_date"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in frame.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing dataset columns: {missing_columns}"
        )

    def first_list_value(value):

        try:
            if pd.isna(value):
                return "Unknown"
        except (TypeError, ValueError):
            pass

        try:
            parsed = (
                ast.literal_eval(value)
                if isinstance(value, str)
                else []
            )

            if isinstance(parsed, list) and parsed:
                first_item = parsed[0]

                if isinstance(first_item, dict):
                    return str(
                        first_item.get("name", "Unknown")
                    )

                return str(first_item)

        except (ValueError, SyntaxError, TypeError):
            pass

        return "Unknown"

    genres = sorted(
        set(frame["genres"].apply(first_list_value))
    )

    languages = sorted(
        set(
            frame["original_language"]
            .fillna("xx")
            .astype(str)
            .str.strip()
        )
    )

    countries = sorted(
        set(
            frame["production_countries"]
            .apply(first_list_value)
        )
    )

    years = pd.to_datetime(
        frame["release_date"],
        errors="coerce"
    ).dt.year.dropna().astype(int)

    if years.empty:
        raise ValueError(
            "No valid release years found in the dataset."
        )

    return (
        genres,
        languages,
        countries,
        int(years.min()),
        int(years.max())
    )


# ==========================================
# 5. CUSTOM CSS DESIGN
# ==========================================

st.markdown(
    """
    <style>

    .main {
        max-width: 950px;
        padding-top: 2rem;
    }

    .hero {
        padding: 2rem;
        border-radius: 20px;
        background: linear-gradient(
            120deg,
            #101827,
            #253d64,
            #365b8c
        );
        color: white;
        margin-bottom: 1.5rem;
        text-align: center;
    }

    .hero h1 {
        color: white;
        font-size: 2rem;
        margin-bottom: 10px;
    }

    .hero p {
        color: #dbeafe;
        font-size: 1rem;
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        width: 100%;
        border-radius: 12px;
        height: 3rem;
        font-weight: bold;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================
# 6. HEADER SECTION
# ==========================================

# ==========================================
# HEADER SECTION
# ==========================================

st.markdown(
    """
    <div class="hero">
        <h1>🎬 Movie Box Office Revenue Predictor</h1>
        <p>
            Predict the estimated box-office revenue
            of a movie using Machine Learning.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.write(
    "Enter the movie details below to estimate "
    "its expected box-office revenue."
)


# ==========================================
# 7. LOAD DROPDOWN DATA
# ==========================================

try:

    (
        genres,
        languages,
        countries,
        min_year,
        max_year
    ) = load_dropdown_values()

except Exception as exc:

    st.error(f"Dataset loading error: {exc}")
    st.stop()


# ==========================================
# 8. MOVIE INPUT FORM
# ==========================================

with st.form("movie_prediction_form"):

    st.subheader("🎥 Movie Details")

    left, right = st.columns(2)

    with left:

        budget = st.number_input(
            "Production Budget (USD)",
            min_value=0.0,
            value=20000000.0,
            step=1000000.0,
            help="Estimated amount spent to produce the movie."
        )

        runtime = st.number_input(
            "Runtime (Minutes)",
            min_value=1.0,
            max_value=500.0,
            value=110.0,
            step=1.0
        )

        genre = st.selectbox(
            "Primary Genre",
            genres
        )

    with right:

        original_language = st.selectbox(
            "Original Language",
            languages,
            format_func=language_label
        )

        production_country = st.selectbox(
            "Production Country",
            countries
        )

        release_year = st.selectbox(
            "Release Year",
            list(
                range(
                    max_year,
                    min_year - 1,
                    -1
                )
            )
        )

    submitted = st.form_submit_button(
        "🚀 Predict Box-Office Revenue",
        type="primary"
    )


# ==========================================
# 9. PREDICTION SECTION
# ==========================================

if submitted:

    payload = {

        "budget": float(budget),

        "runtime": float(runtime),

        "genre": genre,

        # Send original language code to the ML model.
        "original_language": original_language,

        "production_country": production_country,

        "release_year": int(release_year)

    }

    st.write("### Prediction Result")

    with st.spinner("🤖 Machine Learning model is predicting..."):

        try:

            response = requests.post(
                API_URL,
                json=payload,
                timeout=60
            )

            response.raise_for_status()

            result = response.json()

            revenue = float(
                result["predicted_revenue"]
            )

            st.success(
                "🎉 Prediction completed successfully!"
            )

            st.metric(
                label="Estimated Box-Office Revenue",
                value=f"${revenue:,.2f}"
            )

            st.info(
                "This prediction is an estimated value "
                "generated by the Machine Learning model. "
                "Actual movie revenue may differ."
            )

        except requests.exceptions.ConnectionError:

            st.error(
                "Cannot connect to the prediction API. "
                "Please start your FastAPI server or "
                "check the API URL."
            )

        except requests.exceptions.Timeout:

            st.error(
                "The prediction API took too long to respond. "
                "Please try again."
            )

        except requests.exceptions.HTTPError:

            st.error(
                f"API Error: {response.text}"
            )

        except (KeyError, ValueError, TypeError) as exc:

            st.error(
                f"Unexpected API response: {exc}"
            )

        except requests.exceptions.RequestException as exc:

            st.error(
                f"Request failed: {exc}"
            )


# ==========================================
# 10. API CONFIGURATION
# ==========================================

with st.expander("⚙️ API Configuration"):

    st.write("Current API Endpoint:")

    st.code(API_URL)

    st.caption(
        "For deployment, set PREDICTION_API_URL "
        "to your Render backend URL ending with /predict."
    )


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray;">

        🎬 Movie Box Office Revenue Predictor

        <br>

        Powered by Machine Learning

    </div>
    """,
    unsafe_allow_html=True
)
