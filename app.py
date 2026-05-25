import importlib.util
import pandas as pd
import plotly.express as px
import streamlit as st

from recommendation import (
    calculate_bmi,
    calculate_daily_calories,
    calculate_health_score,
    calculate_macro_targets,
    classify_bmi,
    generate_weekly_meal_plan,
    load_and_preprocess_data,
    recommend_daily_meals,
    recommend_meals_by_calorie,
    recommend_workouts,
    split_calories,
)

try:
    from nlp_utils import extract_user_details, _NLP_AVAILABLE as NLP_AVAILABLE
except BaseException:
    NLP_AVAILABLE = False

    def extract_user_details(text: str) -> dict:
        result = {
            "age": None,
            "weight": None,
            "height": None,
            "goal": None,
            "diet_preference": None,
            "_spacy_tokens": [],
            "_spacy_entities": [],
            "_noun_chunks": [],
        }
        text_lower = text.lower()

        age_match = pd.Series([text_lower]).str.extract(r"(\d+)\s*(?:years?\s*old|yo|yrs?)", expand=False)
        if age_match.iloc[0] and str(age_match.iloc[0]).isdigit():
            result["age"] = int(age_match.iloc[0])

        weight_match = pd.Series([text_lower]).str.extract(r"(\d+(?:\.\d+)?)\s*kg", expand=False)
        if weight_match.iloc[0]:
            result["weight"] = float(weight_match.iloc[0])

        height_match = pd.Series([text_lower]).str.extract(r"(\d+(?:\.\d+)?)\s*cm", expand=False)
        if height_match.iloc[0]:
            result["height"] = float(height_match.iloc[0])

        goal_map = {
            "lose weight": "Weight Loss",
            "weight loss": "Weight Loss",
            "gain muscle": "Muscle Gain",
            "muscle gain": "Muscle Gain",
            "maintain": "Maintain",
        }
        for phrase, value in goal_map.items():
            if phrase in text_lower:
                result["goal"] = value
                break

        diet_map = {
            "vegan": "Vegetarian",
            "vegetarian": "Vegetarian",
            "non-veg": "Non-Vegetarian",
            "non veg": "Non-Vegetarian",
        }
        for phrase, value in diet_map.items():
            if phrase in text_lower:
                result["diet_preference"] = value
                break

        return result


FOOD_DATA_PATH = "data/Daily Food & Nutrition Dataset/daily_food_nutrition_dataset.csv"
EXERCISE_DATA_PATH = "data/Fitness Exercise/program_summary.csv"
GYM_DATA_PATH = "data/Meal Plan/GYM.csv"
MATPLOTLIB_AVAILABLE = importlib.util.find_spec("matplotlib") is not None


@st.cache_data(show_spinner=False)
def get_dataframes():
    return load_and_preprocess_data(FOOD_DATA_PATH, EXERCISE_DATA_PATH, GYM_DATA_PATH)


def apply_global_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --bg: #05060b;
            --bg-soft: #071227;
            --card: rgba(255, 255, 255, 0.09);
            --text: #ffffff;
            --muted: #bcd7ff;
            --accent: #00f0ff;
            --accent-2: #1e90ff;
            --border: rgba(255, 255, 255, 0.16);
            --shadow: 0 8px 36px rgba(0, 191, 255, 0.38);
            --radius: 14px;
        }

        [data-testid="stAppViewContainer"] {
            background: radial-gradient(circle at top, var(--bg-soft) 0%, var(--bg) 55%);
            color: var(--text);
        }

        header[data-testid="stHeader"] {
            background: transparent !important;
        }

        /* Remove any glow/shadow from header toolbar buttons (Deploy, etc.)
           Keep sidebar toggle buttons styled (excluded below). */
        header[data-testid="stHeader"] button:not([data-testid="stExpandSidebarButton"]):not([data-testid="stSidebarCollapseButton"]):not([data-testid="collapsedControl"]):not([data-testid="stSidebarCollapsedControl"]),
        header[data-testid="stHeader"] [data-testid="stToolbar"] button:not([data-testid="stExpandSidebarButton"]):not([data-testid="stSidebarCollapseButton"]):not([data-testid="collapsedControl"]):not([data-testid="stSidebarCollapsedControl"]) {
            box-shadow: none !important;
            background: transparent !important;
            border: 1px solid transparent !important;
            filter: none !important;
        }

        header[data-testid="stHeader"] button:not([data-testid="stExpandSidebarButton"]):not([data-testid="stSidebarCollapseButton"]):not([data-testid="collapsedControl"]):not([data-testid="stSidebarCollapsedControl"]):hover,
        header[data-testid="stHeader"] [data-testid="stToolbar"] button:not([data-testid="stExpandSidebarButton"]):not([data-testid="stSidebarCollapseButton"]):not([data-testid="collapsedControl"]):not([data-testid="stSidebarCollapsedControl"]):hover {
            box-shadow: none !important;
            filter: none !important;
        }

        [data-testid="stToolbar"],
        [data-testid="stDecoration"] {
            visibility: hidden !important;
            height: 0 !important;
        }

        /* Sidebar sizing: reserve space only when expanded (prevents blank left gutter when collapsed) */
        section[data-testid="stSidebar"] {
            transition: width 0.25s ease, min-width 0.25s ease !important;
        }

        section[data-testid="stSidebar"][aria-expanded="true"] {
            width: 360px !important;
            min-width: 360px !important;
        }

        section[data-testid="stSidebar"][aria-expanded="false"] {
            width: 0 !important;
            min-width: 0 !important;
        }

        /* Main layout: centered, responsive content column independent of sidebar state */
        div[data-testid="stAppViewContainer"] .main {
            width: 100% !important;
            flex: 1 1 auto !important;
            display: flex !important;
            justify-content: center !important;
            transition: padding 0.25s ease, margin 0.25s ease, width 0.25s ease !important;
        }

        /* Sidebar background (single source of truth; see sidebar section below) */

        .main .block-container {
            width: 100% !important;
            max-width: clamp(920px, 78vw, 1220px) !important;
            padding-left: clamp(1rem, 3.5vw, 4rem) !important;
            padding-right: clamp(1rem, 3.5vw, 4rem) !important;
            margin: 0 auto !important;
            padding-top: 1.4rem;
            padding-bottom: 1.2rem;
            transition: max-width 0.25s ease, padding 0.25s ease !important;
        }

        @keyframes neonPulse {
            0%, 100% {
                box-shadow: 0 0 8px rgba(0,229,255,0.45), 0 0 18px rgba(0,229,255,0.35), inset 0 0 8px rgba(0,229,255,0.18);
            }
            50% {
                box-shadow: 0 0 14px rgba(0,229,255,0.7), 0 0 28px rgba(0,229,255,0.5), inset 0 0 12px rgba(0,229,255,0.28);
            }
        }

        @keyframes fadeInUp {
            from {
                opacity: 0;
                transform: translateY(8px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        .fade-in {
            animation: fadeInUp 0.55s ease both;
        }

        .main-title {
            font-size: 2.6rem;
            font-weight: 900;
            color: var(--text);
            text-align: center;
            margin: 0 0 0.35rem 0;
            letter-spacing: 0.01em;
            text-shadow: 0 0 18px rgba(0, 240, 255, 0.40);
        }

        .sub-title {
            font-size: 1.08rem;
            color: var(--muted);
            text-align: center;
            margin: 0 0 1rem 0;
            font-weight: 600;
        }

        .card {
            background: linear-gradient(180deg, rgba(255,255,255,0.03), rgba(255,255,255,0.02));
            border: 1px solid var(--border);
            border-radius: var(--radius);
            box-shadow: var(--shadow);
            backdrop-filter: blur(8px);
            -webkit-backdrop-filter: blur(8px);
            padding: 1.25rem 1.4rem;
            margin-bottom: 1.15rem;
            transition: transform 0.22s ease, box-shadow 0.22s ease;
            animation: fadeInUp 0.45s ease both;
        }

        .card:hover {
            transform: translateY(-4px) scale(1.03);
            box-shadow: 0 18px 46px rgba(0, 240, 255, 0.42), 0 0 30px rgba(30,144,255,0.20);
        }

        .glow-card {
            box-shadow: 0 0 20px rgba(0, 191, 255, 0.30);
        }

        .card-title {
            font-size: 0.95rem;
            color: var(--muted);
            margin-bottom: 0.25rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }

        .card-value {
            font-size: 2.4rem;
            color: var(--text);
            font-weight: 900;
            margin-bottom: 0.2rem;
            text-shadow: 0 2px 20px rgba(30,144,255,0.45);
        }

        .card-sub {
            font-size: 0.95rem;
            color: var(--muted);
        }

        .metric-green {
            border-left: 8px solid var(--accent);
        }

        .metric-blue {
            border-left: 8px solid var(--accent-2);
        }

        .section-title {
            font-size: 1.2rem;
            font-weight: 800;
            color: var(--text);
            margin-top: 0.15rem;
            margin-bottom: 0.6rem;
            animation: fadeInUp 0.42s ease both;
            text-shadow: 0 0 8px rgba(0,240,255,0.12);
        }

        .neon-divider {
            width: 100%;
            height: 2px;
            margin: 0.85rem 0 1.1rem 0;
            background: linear-gradient(90deg, transparent, rgba(0, 240, 255, 0.95), transparent);
            box-shadow: 0 0 18px rgba(0, 240, 255, 0.55);
        }

        /* ── 1. Sidebar container (theme only — do not touch transform/display) ── */
        section[data-testid="stSidebar"] > div:first-child {
            background: linear-gradient(180deg, rgba(15, 23, 42, 0.95) 0%, rgba(3, 7, 18, 0.98) 100%) !important;
            border-right: 1px solid rgba(0, 217, 255, 0.12) !important;
        }

        [data-testid="stHeader"] {
            overflow: visible !important;
        }

        /* ── 3. Sidebar layout: fixed top zone + scroll ONLY in user content ── */
        [data-testid="stSidebarContent"] {
            display: flex !important;
            flex-direction: column !important;
            overflow: hidden !important;
            padding-top: 95px !important;
            box-sizing: border-box !important;
            height: 100% !important;
            max-height: 100vh !important;
            background: transparent !important;
        }

        /* Non-scrolling header slot — toggle lives here but is viewport-fixed */
        [data-testid="stSidebarHeader"] {
            position: absolute !important;
            top: 0 !important;
            left: 0 !important;
            width: 0 !important;
            height: 0 !important;
            min-height: 0 !important;
            padding: 0 !important;
            margin: 0 !important;
            overflow: visible !important;
            border: none !important;
            background: transparent !important;
            pointer-events: auto !important;
            flex: 0 0 0 !important;
        }

        [data-testid="stSidebarNav"] {
            flex: 0 0 auto !important;
            overflow: visible !important;
            background: transparent !important;
        }

        /* Only this area scrolls — content never enters the 95px top reserve */
        [data-testid="stSidebarUserContent"] {
            flex: 1 1 auto !important;
            min-height: 0 !important;
            overflow-y: auto !important;
            overflow-x: hidden !important;
            -webkit-overflow-scrolling: touch !important;
            padding: 0.6rem 0.9rem 1rem 0.9rem !important;
            box-sizing: border-box !important;
            background: transparent !important;
        }

        /* Remove the fixed top backdrop strip that made the top area look like a separate panel */
        section[data-testid="stSidebar"][aria-expanded="true"]::before {
            content: none !important;
            display: none !important;
        }

        /* ── 4. Sidebar visibility ── */
        [data-testid="stSidebarUserContent"],
        [data-testid="stSidebarNav"],
        section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
            opacity: 1 !important;
            visibility: visible !important;
        }

        /* ── 2. ONE floating neon toggle — identical expanded/collapsed (48px fixed) ── */
        :root {
            --toggle-glow: #00d9ff;
            --toggle-bg: rgba(10, 25, 47, 0.95);
            --toggle-border: rgba(0, 217, 255, 0.5);
            --toggle-radius: 12px;
        }

        [data-testid="collapsedControl"],
        [data-testid="stSidebarCollapsedControl"],
        [data-testid="stSidebarCollapseButton"],
        [data-testid="stExpandSidebarButton"],
        button[aria-label="Open sidebar"],
        button[aria-label="Close sidebar"] {
            position: fixed !important;
            top: 18px !important;
            left: 18px !important;
            z-index: 999999 !important;
            box-sizing: border-box !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            flex: 0 0 48px !important;
            width: 48px !important;
            height: 48px !important;
            min-width: 48px !important;
            max-width: 48px !important;
            min-height: 48px !important;
            max-height: 48px !important;
            margin: 0 !important;
            padding: 0 !important;
            opacity: 1 !important;
            visibility: visible !important;
            pointer-events: auto !important;
            overflow: visible !important;
            transform: none !important;
            background: var(--toggle-bg) !important;
            backdrop-filter: blur(10px) !important;
            -webkit-backdrop-filter: blur(10px) !important;
            border: 1px solid var(--toggle-border) !important;
            border-radius: var(--toggle-radius) !important;
            box-shadow:
                0 0 12px rgba(0, 217, 255, 0.28),
                0 0 22px rgba(0, 217, 255, 0.16),
                inset 0 0 10px rgba(0, 217, 255, 0.10) !important;
            transition: box-shadow 0.22s ease, border-color 0.22s ease, background 0.22s ease, transform 0.22s ease, filter 0.22s ease !important;
        }

        [data-testid="stSidebarCollapseButton"],
        [data-testid="stExpandSidebarButton"] {
            pointer-events: auto !important;
        }

        /* Reset Streamlit header toggle — kill default sizing/padding */
        [data-testid="collapsedControl"] button,
        [data-testid="stSidebarCollapsedControl"] button,
        [data-testid="stSidebarCollapseButton"] button,
        [data-testid="stExpandSidebarButton"] button,
        button[aria-label="Open sidebar"],
        button[aria-label="Close sidebar"],
        [data-testid="collapsedControl"] button[kind="header"],
        [data-testid="stSidebarCollapsedControl"] button[kind="header"],
        [data-testid="stSidebarCollapseButton"] button[kind="header"],
        [data-testid="stExpandSidebarButton"] button[kind="header"],
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button[kind="header"] {
            box-sizing: border-box !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            width: 48px !important;
            height: 48px !important;
            min-width: 48px !important;
            max-width: 48px !important;
            min-height: 48px !important;
            max-height: 48px !important;
            margin: 0 !important;
            padding: 0 !important;
            background: transparent !important;
            background-color: transparent !important;
            border: none !important;
            border-radius: 0 !important;
            box-shadow: none !important;
            outline: none !important;
            cursor: pointer !important;
            opacity: 1 !important;
            visibility: visible !important;
            overflow: visible !important;
            line-height: 0 !important;
            font-size: 22px !important;
            transform: none !important;
            flex: 0 0 48px !important;
            color: var(--toggle-glow) !important;
        }

        [data-testid="collapsedControl"] button::before,
        [data-testid="stSidebarCollapsedControl"] button::before,
        [data-testid="stSidebarCollapseButton"] button::before,
        [data-testid="stExpandSidebarButton"] button::before,
        [data-testid="collapsedControl"] button::after,
        [data-testid="stSidebarCollapsedControl"] button::after,
        [data-testid="stSidebarCollapseButton"] button::after,
        [data-testid="stExpandSidebarButton"] button::after {
            content: none !important;
            display: none !important;
        }

        [data-testid="collapsedControl"] button > span,
        [data-testid="stSidebarCollapsedControl"] button > span,
        [data-testid="stSidebarCollapseButton"] button > span,
        [data-testid="stExpandSidebarButton"] button > span,
        button[aria-label="Open sidebar"] > span,
        button[aria-label="Close sidebar"] > span {
            box-sizing: border-box !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            width: 48px !important;
            height: 48px !important;
            min-width: 48px !important;
            max-width: 48px !important;
            min-height: 48px !important;
            max-height: 48px !important;
            margin: 0 !important;
            padding: 0 !important;
            line-height: 0 !important;
            font-size: 22px !important;
            opacity: 1 !important;
            visibility: visible !important;
            overflow: visible !important;
            color: var(--toggle-glow) !important;
        }

        [data-testid="collapsedControl"] button,
        [data-testid="stSidebarCollapsedControl"] button,
        [data-testid="stSidebarCollapseButton"] button,
        [data-testid="stExpandSidebarButton"] button {
            pointer-events: auto !important;
        }

        /* Bright cyan arrow icon (force visibility in both open/closed states) */
        [data-testid="collapsedControl"] svg,
        [data-testid="stSidebarCollapsedControl"] svg,
        [data-testid="stSidebarCollapseButton"] svg,
        [data-testid="stExpandSidebarButton"] svg,
        button[aria-label="Open sidebar"] svg,
        button[aria-label="Close sidebar"] svg {
            display: block !important;
            position: relative !important;
            flex-shrink: 0 !important;
            width: 22px !important;
            height: 22px !important;
            min-width: 22px !important;
            max-width: 22px !important;
            min-height: 22px !important;
            max-height: 22px !important;
            margin: auto !important;
            padding: 0 !important;
            font-size: 22px !important;
            opacity: 1 !important;
            visibility: visible !important;
            overflow: visible !important;
            color: var(--toggle-glow) !important;
            fill: none !important;
            stroke: currentColor !important;
            pointer-events: none !important;
            filter: drop-shadow(0 0 6px rgba(0, 217, 255, 0.55)) drop-shadow(0 0 12px rgba(0, 217, 255, 0.25)) !important;
            transition: opacity 0.22s ease, filter 0.22s ease, transform 0.22s ease !important;
        }

        /* Force SVG internals (Streamlit can set dark fills/strokes on collapsed control) */
        [data-testid="collapsedControl"] svg *,
        [data-testid="stSidebarCollapsedControl"] svg *,
        [data-testid="stSidebarCollapseButton"] svg *,
        [data-testid="stExpandSidebarButton"] svg *,
        button[aria-label="Open sidebar"] svg *,
        button[aria-label="Close sidebar"] svg * {
            stroke: currentColor !important;
            fill: none !important;
            opacity: 1 !important;
            stroke-width: 2.4 !important;
            stroke-linecap: round !important;
            stroke-linejoin: round !important;
        }

        /* If the icon uses a filled path, keep it cyan too */
        [data-testid="collapsedControl"] svg path:not([fill="none"]),
        [data-testid="stSidebarCollapsedControl"] svg path:not([fill="none"]),
        [data-testid="stSidebarCollapseButton"] svg path:not([fill="none"]),
        [data-testid="stExpandSidebarButton"] svg path:not([fill="none"]),
        button[aria-label="Open sidebar"] svg path:not([fill="none"]),
        button[aria-label="Close sidebar"] svg path:not([fill="none"]) {
            fill: currentColor !important;
        }

        /* Chevron direction based on sidebar state (toggle can render outside sidebar subtree) */
        html:has(section[data-testid="stSidebar"][aria-expanded="true"]) [data-testid="stSidebarCollapsedControl"] svg,
        html:has(section[data-testid="stSidebar"][aria-expanded="true"]) [data-testid="stSidebarCollapseButton"] svg {
            transform: scaleX(-1) !important; /* collapse */
        }

        html:has(section[data-testid="stSidebar"][aria-expanded="false"]) [data-testid="stSidebarCollapsedControl"] svg,
        html:has(section[data-testid="stSidebar"][aria-expanded="false"]) [data-testid="collapsedControl"] svg,
        html:has(section[data-testid="stSidebar"][aria-expanded="false"]) [data-testid="stExpandSidebarButton"] svg {
            transform: none !important; /* expand */
        }

        /* Keep Streamlit's placeholder path transparent (prevents the “cyan square” icon) */
        [data-testid="collapsedControl"] svg path[fill="none"],
        [data-testid="stSidebarCollapsedControl"] svg path[fill="none"],
        [data-testid="stSidebarCollapseButton"] svg path[fill="none"],
        [data-testid="stExpandSidebarButton"] svg path[fill="none"],
        button[aria-label="Open sidebar"] svg path[fill="none"],
        button[aria-label="Close sidebar"] svg path[fill="none"] {
            fill: none !important;
        }

        [data-testid="collapsedControl"]:hover,
        [data-testid="stSidebarCollapsedControl"]:hover,
        [data-testid="stSidebarCollapseButton"]:hover,
        [data-testid="stExpandSidebarButton"]:hover,
        button[aria-label="Open sidebar"]:hover,
        button[aria-label="Close sidebar"]:hover,
        [data-testid="collapsedControl"]:focus-within,
        [data-testid="stSidebarCollapsedControl"]:focus-within,
        [data-testid="stSidebarCollapseButton"]:focus-within,
        [data-testid="stExpandSidebarButton"]:focus-within {
            transform: translateY(-1px) !important;
            border-color: var(--toggle-glow) !important;
            background: rgba(10, 25, 47, 0.98) !important;
            box-shadow:
                0 0 16px rgba(0, 217, 255, 0.36),
                0 0 28px rgba(0, 217, 255, 0.20),
                inset 0 0 14px rgba(0, 217, 255, 0.14) !important;
        }

        [data-testid="collapsedControl"]:hover svg,
        [data-testid="stSidebarCollapsedControl"]:hover svg,
        [data-testid="stSidebarCollapseButton"]:hover svg,
        [data-testid="stExpandSidebarButton"]:hover svg,
        button[aria-label="Open sidebar"]:hover svg,
        button[aria-label="Close sidebar"]:hover svg {
            opacity: 1 !important;
            filter: drop-shadow(0 0 8px rgba(0, 217, 255, 0.70)) drop-shadow(0 0 16px rgba(0, 217, 255, 0.32)) !important;
        }

        /* Keyboard accessibility: visible focus ring without harsh glow */
        [data-testid="collapsedControl"] button:focus-visible,
        [data-testid="stSidebarCollapsedControl"] button:focus-visible,
        [data-testid="stSidebarCollapseButton"] button:focus-visible,
        [data-testid="stExpandSidebarButton"] button:focus-visible,
        button[aria-label="Open sidebar"]:focus-visible,
        button[aria-label="Close sidebar"]:focus-visible {
            outline: 2px solid rgba(0, 217, 255, 0.40) !important;
            outline-offset: 2px !important;
        }

        /* ── Streamlit "Material icon" sidebar toggles (no SVG) ── */
        button[kind="headerNoPadding"][data-testid="stExpandSidebarButton"],
        section[data-testid="stSidebar"] button[kind="headerNoPadding"][data-testid="stBaseButton-headerNoPadding"] {
            background: var(--toggle-bg) !important;
            border: 1px solid var(--toggle-border) !important;
            border-radius: var(--toggle-radius) !important;
            box-shadow:
                0 0 12px rgba(0, 217, 255, 0.28),
                0 0 22px rgba(0, 217, 255, 0.16),
                inset 0 0 10px rgba(0, 217, 255, 0.10) !important;
        }

        button[kind="headerNoPadding"][data-testid="stExpandSidebarButton"] [data-testid="stIconMaterial"],
        section[data-testid="stSidebar"] button[kind="headerNoPadding"][data-testid="stBaseButton-headerNoPadding"] [data-testid="stIconMaterial"] {
            color: var(--toggle-glow) !important;
            opacity: 1 !important;
            text-shadow:
                0 0 10px rgba(0, 217, 255, 0.55),
                0 0 18px rgba(0, 217, 255, 0.28) !important;
        }

        button[kind="headerNoPadding"][data-testid="stExpandSidebarButton"]:hover,
        section[data-testid="stSidebar"] button[kind="headerNoPadding"][data-testid="stBaseButton-headerNoPadding"]:hover,
        button[kind="headerNoPadding"][data-testid="stExpandSidebarButton"]:focus-within,
        section[data-testid="stSidebar"] button[kind="headerNoPadding"][data-testid="stBaseButton-headerNoPadding"]:focus-within {
            transform: translateY(-1px) !important;
            border-color: var(--toggle-glow) !important;
            background: rgba(10, 25, 47, 0.98) !important;
            box-shadow:
                0 0 16px rgba(0, 217, 255, 0.36),
                0 0 28px rgba(0, 217, 255, 0.20),
                inset 0 0 14px rgba(0, 217, 255, 0.14) !important;
        }

        button[kind="headerNoPadding"][data-testid="stExpandSidebarButton"]:hover [data-testid="stIconMaterial"],
        section[data-testid="stSidebar"] button[kind="headerNoPadding"][data-testid="stBaseButton-headerNoPadding"]:hover [data-testid="stIconMaterial"] {
            text-shadow:
                0 0 12px rgba(0, 217, 255, 0.72),
                0 0 22px rgba(0, 217, 255, 0.34) !important;
        }

        /* Show only the relevant toggle for the current sidebar state */
        html:has(section[data-testid="stSidebar"][aria-expanded="true"]) button[kind="headerNoPadding"][data-testid="stExpandSidebarButton"] {
            display: none !important;
        }

        html:has(section[data-testid="stSidebar"][aria-expanded="false"]) section[data-testid="stSidebar"] button[kind="headerNoPadding"][data-testid="stBaseButton-headerNoPadding"] {
            display: none !important;
        }

        [data-testid="stExpandSidebarButton"]:hover svg {
            transform: none !important;
        }

        [data-testid="stSidebar"] * {
            color: var(--text);
        }

        [data-testid="stSidebar"] .stCaption {
            color: var(--muted) !important;
        }

        .sidebar-title {
            font-size: 0.92rem;
            font-weight: 700;
            color: var(--text);
            margin-top: 0 !important;
            margin-bottom: 0.48rem !important;
            letter-spacing: 0.02em;
            text-transform: uppercase;
        }

        .detected-card {
            margin-top: 0.35rem;
            padding: 0.55rem 0.7rem;
            border-radius: 10px;
            border: 1px solid rgba(0, 191, 255, 0.22);
            background: rgba(8, 26, 48, 0.92);
            box-shadow: 0 0 10px rgba(0, 191, 255, 0.16);
        }

        .detected-row {
            display: flex;
            justify-content: space-between;
            gap: 0.8rem;
            padding: 0.18rem 0;
            border-bottom: 1px solid rgba(255, 255, 255, 0.05);
            font-size: 0.95rem;
        }

        .detected-row:last-child {
            border-bottom: none;
        }

        .detected-label {
            color: #9fb3cb;
            font-weight: 600;
        }

        .detected-value {
            color: #eaf2ff;
            font-weight: 700;
            text-align: right;
        }

        /* ── SIDEBAR INPUT FIELD UNIFIED STYLING ── */
        /* Text inputs and textareas */
        [data-testid="stSidebar"] [data-baseweb="input"] {
            background: transparent !important;
            border: none !important;
            padding: 0 !important;
        }

        [data-testid="stSidebar"] [data-baseweb="input"] input {
            background: rgba(8, 26, 48, 0.92) !important;
            color: #eaf2ff !important;
            -webkit-text-fill-color: #eaf2ff !important;
            border: 1px solid rgba(0, 191, 255, 0.22) !important;
            border-radius: 10px !important;
            height: 44px !important;
            padding: 0.55rem 0.75rem !important;
            box-shadow: 0 0 6px rgba(0,229,255,0.08) !important;
            font-size: 14px !important;
        }

        [data-testid="stSidebar"] [data-baseweb="input"] input::placeholder {
            color: #9fb3cb !important;
            -webkit-text-fill-color: #9fb3cb !important;
            opacity: 1 !important;
        }

        [data-testid="stSidebar"] [data-baseweb="input"] input:focus {
            border-color: rgba(0, 191, 255, 0.42) !important;
            box-shadow: 0 0 10px rgba(0, 191, 255, 0.16) !important;
        }

        /* Textareas */
        [data-testid="stSidebar"] [data-baseweb="textarea"] {
            background: transparent !important;
            border: none !important;
            padding: 0 !important;
        }

        [data-testid="stSidebar"] [data-baseweb="textarea"] textarea {
            background: rgba(8, 26, 48, 0.92) !important;
            color: #eaf2ff !important;
            -webkit-text-fill-color: #eaf2ff !important;
            border: 1px solid rgba(0, 191, 255, 0.22) !important;
            border-radius: 10px !important;
            padding: 0.55rem 0.75rem !important;
            box-shadow: 0 0 6px rgba(0,229,255,0.08) !important;
            font-size: 14px !important;
            min-height: 90px !important;
            width: 100% !important;
            box-sizing: border-box !important;
        }

        [data-testid="stSidebar"] [data-baseweb="textarea"] textarea::placeholder {
            color: #9fb3cb !important;
            -webkit-text-fill-color: #9fb3cb !important;
            opacity: 1 !important;
        }

        [data-testid="stSidebar"] [data-baseweb="textarea"] textarea:focus {
            border-color: rgba(0, 191, 255, 0.42) !important;
            box-shadow: 0 0 10px rgba(0, 191, 255, 0.16) !important;
        }

        /* ── SELECTBOX UNIFIED STYLING (No internal dividers, clean layout) ── */
        [data-testid="stSidebar"] [data-baseweb="select"] {
            background: transparent !important;
            border: none !important;
            padding: 0 !important;
        }

        [data-testid="stSidebar"] [data-baseweb="select"] > div {
            background: transparent !important;
            border: none !important;
            padding: 0 !important;
        }

        /* Selectbox container and combobox styling */
        [data-testid="stSidebar"] [data-baseweb="select"] [role="combobox"] {
            background: rgba(8, 26, 48, 0.92) !important;
            color: #eaf2ff !important;
            border: 1px solid rgba(0, 191, 255, 0.22) !important;
            border-radius: 10px !important;
            height: 44px !important;
            padding: 0.55rem 0.75rem !important;
            box-shadow: 0 0 6px rgba(0,229,255,0.08) !important;
            display: flex !important;
            align-items: center !important;
            font-size: 14px !important;
        }

        [data-testid="stSidebar"] [data-baseweb="select"] [role="combobox"]:focus {
            border-color: rgba(0, 191, 255, 0.42) !important;
            box-shadow: 0 0 10px rgba(0, 191, 255, 0.16) !important;
        }

        /* Hide any internal dividers/separators in selectbox */
        [data-testid="stSidebar"] [data-baseweb="select"] [role="combobox"] > div {
            flex: 1 !important;
            display: flex !important;
            align-items: center !important;
            border: none !important;
            background: transparent !important;
        }

        [data-testid="stSidebar"] [data-baseweb="select"] [role="combobox"] svg {
            fill: #9fb3cb !important;
            stroke: #9fb3cb !important;
            color: #9fb3cb !important;
            width: 18px !important;
            height: 18px !important;
            flex-shrink: 0 !important;
        }

        /* Selectbox text content */
        [data-testid="stSidebar"] [data-baseweb="select"] [role="combobox"] span {
            color: #eaf2ff !important;
            -webkit-text-fill-color: #eaf2ff !important;
            background: transparent !important;
            border: none !important;
            padding: 0 !important;
        }

        /* ── NUMBER INPUT STYLING ── */
        [data-testid="stSidebar"] [data-testid="stNumberInput"] {
            background: transparent !important;
            border: none !important;
            padding: 0 !important;
        }

        [data-testid="stSidebar"] [data-baseweb="input"] input[type="number"] {
            background: rgba(8, 26, 48, 0.92) !important;
            color: #eaf2ff !important;
            border: 1px solid rgba(0, 191, 255, 0.22) !important;
            border-radius: 10px !important;
            height: 44px !important;
            padding: 0.55rem 0.75rem !important;
            box-shadow: 0 0 6px rgba(0,229,255,0.08) !important;
        }

        /* Number input spinner buttons */
        [data-testid="stSidebar"] [data-testid="stNumberInput"] button {
            background: rgba(8, 26, 48, 0.92) !important;
            border: 1px solid rgba(0, 191, 255, 0.16) !important;
            border-radius: 6px !important;
            color: #9fb3cb !important;
            min-width: 32px !important;
            height: 20px !important;
            padding: 0 6px !important;
            font-size: 12px !important;
            box-shadow: none !important;
            margin: 2px !important;
        }

        [data-testid="stSidebar"] [data-testid="stNumberInput"] button:hover {
            background: rgba(8, 26, 48, 0.98) !important;
            border-color: rgba(0, 191, 255, 0.32) !important;
            color: #eaf2ff !important;
            box-shadow: 0 0 6px rgba(0, 191, 255, 0.08) !important;
        }

        /* ── RADIO GROUP STYLING ── */
        [data-testid="stSidebar"] [role="radiogroup"] {
            background: transparent !important;
            margin-top: 0.4rem !important;
            margin-bottom: 0 !important;
            gap: 0.3rem !important;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label {
            background: transparent !important;
            border: none !important;
            padding: 0.35rem 0 !important;
            margin: 0 !important;
            cursor: pointer !important;
        }

        [data-testid="stSidebar"] [role="radiogroup"] [role="radio"] {
            background: transparent !important;
            border: none !important;
        }

        [data-testid="stSidebar"] [role="radiogroup"] [aria-checked="true"] {
            color: #eaf2ff !important;
        }

        /* ── SIDEBAR SECTIONS UNIFORM STYLING ── */
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"],
        [data-testid="stSidebar"] .stContainer {
            background: transparent !important;
            margin-bottom: 0.8rem !important;
            padding: 0 !important;
            border: none !important;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.55rem;
            border-bottom: 1px solid var(--border);
            padding-bottom: 0.25rem;
        }

        .stTabs [data-baseweb="tab"] {
            background: rgba(255, 255, 255, 0.04);
            border-radius: 12px;
            color: #9fbfdc;
            padding: 0.48rem 0.92rem;
            transition: all 0.18s ease;
        }

        .stTabs [aria-selected="true"] {
            color: var(--text) !important;
            background: linear-gradient(180deg, rgba(30,144,255,0.14), rgba(0,240,255,0.12)) !important;
            border: 1px solid rgba(0, 240, 255, 0.36);
            box-shadow: 0 10px 30px rgba(0, 240, 255, 0.28);
        }

        .stTabs [data-baseweb="tab"]:hover {
            color: var(--text) !important;
            transform: scale(1.02);
        }

        [data-testid="stDataFrameResizable"] {
            border: 1px solid rgba(255,255,255,0.06);
            border-radius: 12px;
            box-shadow: 0 10px 36px rgba(0,240,255,0.12);
            overflow: hidden;
        }

        [data-testid="stDataFrameResizable"] th {
            background: rgba(59, 130, 246, 0.18) !important;
            color: var(--text) !important;
            border-bottom: 1px solid var(--border) !important;
        }

        [data-testid="stDataFrameResizable"] td {
            color: #e8f0fb !important;
            border-bottom: 1px solid rgba(255, 255, 255, 0.04) !important;
        }

        [data-testid="stDataFrameResizable"] tr:nth-child(even) td {
            background: rgba(255, 255, 255, 0.02) !important;
        }

        [data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 0.5rem 0.7rem;
        }

        [data-testid="stMetricLabel"],
        [data-testid="stMetricDelta"] {
            color: var(--muted) !important;
        }

        [data-testid="stMetricValue"] {
            color: var(--text) !important;
            text-shadow: 0 0 8px rgba(0, 191, 255, 0.24);
        }

        [data-testid="stAlert"] {
            background: rgba(255, 255, 255, 0.04) !important;
            border: 1px solid var(--border) !important;
            color: var(--text) !important;
        }

        .stButton button,
        .stDownloadButton button {
            background: linear-gradient(180deg, rgba(30,144,255,0.36), rgba(0,240,255,0.18));
            border: 1px solid rgba(0,240,255,0.48);
            color: var(--text);
            border-radius: 12px;
            padding: 0.5rem 0.75rem;
            transition: transform 0.18s ease, box-shadow 0.18s ease;
        }

        .stButton button:hover,
        .stDownloadButton button:hover {
            transform: translateY(-3px) scale(1.03);
            box-shadow: 0 18px 48px rgba(0,240,255,0.36);
        }

        /* Sidebar: ensure action buttons fill the sidebar width and keep their labels visible */
        [data-testid="stSidebar"] .stButton {
            width: 100% !important;
            margin: 0.8rem 0 0 0 !important;
            padding: 0 !important;
            display: flex !important;
            justify-content: center !important;
        }

        /* Full-width, single-line Generate / primary buttons inside sidebar */
        [data-testid="stSidebar"] .stButton > button {
            width: 100% !important;
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
            height: 44px !important;
            border-radius: 10px !important;
            font-size: 14px !important;
            font-weight: 600 !important;
            padding: 0.55rem 0.75rem !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            gap: 6px !important;
            background: linear-gradient(180deg, rgba(30,144,255,0.18), rgba(0,240,255,0.08)) !important;
            border: 1px solid rgba(0,240,255,0.36) !important;
            box-shadow: 0 0 6px rgba(0,229,255,0.08) !important;
            color: var(--text) !important;
            text-align: center !important;
            line-height: 1.2 !important;
            box-sizing: border-box !important;
            transition: all 0.18s ease !important;
        }

        [data-testid="stSidebar"] .stButton > button:hover {
            background: linear-gradient(180deg, rgba(30,144,255,0.26), rgba(0,240,255,0.14)) !important;
            border-color: rgba(0,240,255,0.48) !important;
            box-shadow: 0 0 10px rgba(0, 191, 255, 0.16) !important;
            transform: translateY(-2px) !important;
        }

        /* Remove any decorative pseudo-elements */
        [data-testid="stSidebar"] .stButton > button::after,
        [data-testid="stSidebar"] .stButton > button::before {
            content: none !important;
            display: none !important;
        }

        /* Ensure inner spans are visible */
        [data-testid="stSidebar"] .stButton > button > span {
            position: relative !important;
            width: auto !important;
            height: auto !important;
            overflow: visible !important;
            white-space: nowrap !important;
            color: inherit !important;
        }

        /* Strengthen header z-index slightly below toggle to avoid overlap */
        [data-testid="stHeader"] {
            z-index: 1800 !important;
        }

        /* ── Sidebar: uniform control system (fix selectbox inner blue blocks, align all widgets) ── */
        [data-testid="stSidebar"] {
            --sb-control-bg: rgba(8, 26, 48, 0.92);
            --sb-control-border: rgba(0, 191, 255, 0.22);
            --sb-control-border-focus: rgba(0, 191, 255, 0.42);
            --sb-control-radius: 10px;
            --sb-control-h: 44px;
            --sb-control-pad-x: 0.75rem;
            --sb-control-font: 14px;
            --sb-text: #eaf2ff;
            --sb-muted: #9fb3cb;
        }

        /* Labels: consistent sizing/spacing */
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
            margin-bottom: 0.35rem !important;
        }

        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] > label,
        [data-testid="stSidebar"] label {
            color: var(--sb-muted) !important;
            font-weight: 650 !important;
            font-size: 0.85rem !important;
            letter-spacing: 0.01em !important;
        }

        /* Widget vertical rhythm */
        [data-testid="stSidebar"] .stRadio,
        [data-testid="stSidebar"] .stSelectbox,
        [data-testid="stSidebar"] .stNumberInput,
        [data-testid="stSidebar"] .stTextInput,
        [data-testid="stSidebar"] .stTextArea {
            width: 100% !important;
            margin-bottom: 0.8rem !important;
        }

        /* Base input wrappers: remove extra inner backgrounds/borders */
        [data-testid="stSidebar"] [data-baseweb="input"],
        [data-testid="stSidebar"] [data-baseweb="textarea"],
        [data-testid="stSidebar"] [data-baseweb="select"] {
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            padding: 0 !important;
        }

        /* Text + number inputs */
        [data-testid="stSidebar"] [data-baseweb="input"] input {
            background: var(--sb-control-bg) !important;
            color: var(--sb-text) !important;
            -webkit-text-fill-color: var(--sb-text) !important;
            border: 1px solid var(--sb-control-border) !important;
            border-radius: var(--sb-control-radius) !important;
            height: var(--sb-control-h) !important;
            min-height: var(--sb-control-h) !important;
            padding: 0 0.75rem !important;
            box-shadow: 0 0 6px rgba(0,229,255,0.08) !important;
            font-size: var(--sb-control-font) !important;
            line-height: 1 !important;
            box-sizing: border-box !important;
            outline: none !important;
        }

        [data-testid="stSidebar"] [data-baseweb="input"] input::placeholder {
            color: var(--sb-muted) !important;
            -webkit-text-fill-color: var(--sb-muted) !important;
            opacity: 1 !important;
        }

        [data-testid="stSidebar"] [data-baseweb="input"] input:focus {
            border-color: var(--sb-control-border-focus) !important;
            box-shadow: 0 0 10px rgba(0, 191, 255, 0.16) !important;
        }

        /* Textareas */
        [data-testid="stSidebar"] [data-baseweb="textarea"] textarea {
            background: var(--sb-control-bg) !important;
            color: var(--sb-text) !important;
            -webkit-text-fill-color: var(--sb-text) !important;
            border: 1px solid var(--sb-control-border) !important;
            border-radius: var(--sb-control-radius) !important;
            padding: 0.55rem 0.75rem !important;
            box-shadow: 0 0 6px rgba(0,229,255,0.08) !important;
            font-size: var(--sb-control-font) !important;
            width: 100% !important;
            box-sizing: border-box !important;
            outline: none !important;
        }

        [data-testid="stSidebar"] [data-baseweb="textarea"] textarea:focus {
            border-color: var(--sb-control-border-focus) !important;
            box-shadow: 0 0 10px rgba(0, 191, 255, 0.16) !important;
        }

        /* Selectbox: Streamlit renders a tiny <input role="combobox"> next to the selected value.
           Style the wrapper as the field and make that combobox input an invisible overlay. */
        [data-testid="stSidebar"] [data-baseweb="select"] > div:has(input[role="combobox"]) {
            position: relative !important;
            background: rgba(15, 23, 42, 0.95) !important;
            border: 1px solid #00d9ff !important;
            border-radius: 12px !important;
            height: var(--sb-control-h) !important;
            min-height: var(--sb-control-h) !important;
            padding-left: var(--sb-control-pad-x) !important;
            padding-right: 0.6rem !important;
            box-shadow: 0 0 6px rgba(0,229,255,0.08) !important;
            display: flex !important;
            align-items: center !important;
            justify-content: space-between !important;
            gap: 0.6rem !important;
            box-sizing: border-box !important;
            outline: none !important;
            cursor: pointer !important;
            user-select: none !important;
            -webkit-user-select: none !important;
        }

        /* Invisible interactive layer (prevents the small inner blue pill) */
        [data-testid="stSidebar"] [data-baseweb="select"] input[role="combobox"] {
            position: absolute !important;
            inset: 0 !important;
            width: 100% !important;
            height: 100% !important;
            opacity: 0 !important;
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            outline: none !important;
            padding: 0 !important;
            margin: 0 !important;
            color: transparent !important;
            -webkit-text-fill-color: transparent !important;
            caret-color: transparent !important;
        }

        /* Left/value region: takes remaining width so chevron stays far right */
        [data-testid="stSidebar"] [data-baseweb="select"] > div:has(input[role="combobox"]) > div:first-child {
            display: flex !important;
            align-items: center !important;
            min-width: 0 !important;
            flex: 1 1 auto !important;
            background: transparent !important;
            position: relative !important;
            z-index: 2 !important;
        }

        /* Right/icon region: fixed, pinned to right */
        [data-testid="stSidebar"] [data-baseweb="select"] > div:has(input[role="combobox"]) > div:last-child {
            flex: 0 0 auto !important;
            margin-left: auto !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            background: transparent !important;
            position: relative !important;
            z-index: 2 !important;
            pointer-events: none !important;
        }

        /* Value text: keep left aligned with clean spacing */
        [data-testid="stSidebar"] [data-baseweb="select"] div[value] {
            color: #ffffff !important;
            font-weight: 600 !important;
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
            user-select: none !important;
            -webkit-user-select: none !important;
        }

        /* Force inner BaseWeb elements transparent (prevents nested highlight blocks) */
        [data-testid="stSidebar"] [data-baseweb="select"] > div:has(input[role="combobox"]) div,
        [data-testid="stSidebar"] [data-baseweb="select"] > div:has(input[role="combobox"]) span {
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
        }

        [data-testid="stSidebar"] [data-baseweb="select"] > div:has(input[role="combobox"]) *::before,
        [data-testid="stSidebar"] [data-baseweb="select"] > div:has(input[role="combobox"]) *::after {
            background: transparent !important;
            box-shadow: none !important;
            border: none !important;
        }

        [data-testid="stSidebar"] [data-baseweb="select"] > div:has(input[role="combobox"]) span {
            color: var(--sb-text) !important;
            -webkit-text-fill-color: var(--sb-text) !important;
            font-size: var(--sb-control-font) !important;
            line-height: 1.1 !important;
        }

        [data-testid="stSidebar"] [data-baseweb="select"] > div:has(input[role="combobox"]):focus-within {
            border-color: #00f0ff !important;
            box-shadow: 0 0 10px rgba(0, 240, 255, 0.20) !important;
        }

        [data-testid="stSidebar"] [data-baseweb="select"] > div:has(input[role="combobox"]) svg {
            fill: #ffffff !important;
            stroke: #ffffff !important;
            color: #ffffff !important;
            width: 18px !important;
            height: 18px !important;
            flex-shrink: 0 !important;
            opacity: 0.9 !important;
        }

        /* NumberInput: make it look like a single unified control (like selectbox) */
        [data-testid="stSidebar"] [data-testid="stNumberInput"],
        [data-testid="stSidebar"] [data-testid="stNumberInputContainer"] {
            width: 100% !important;
        }

        [data-testid="stSidebar"] [data-testid="stNumberInputContainer"] {
            position: relative !important;
            background: var(--sb-control-bg) !important;
            border: 1px solid var(--sb-control-border) !important;
            border-radius: var(--sb-control-radius) !important;
            height: var(--sb-control-h) !important;
            min-height: var(--sb-control-h) !important;
            box-shadow: 0 0 6px rgba(0,229,255,0.08) !important;
            display: flex !important;
            align-items: stretch !important;
            overflow: hidden !important;
            box-sizing: border-box !important;
        }

        /* BaseWeb wrappers inside NumberInput sometimes paint a light background; force transparent */
        [data-testid="stSidebar"] [data-testid="stNumberInputContainer"] [data-baseweb="input"],
        [data-testid="stSidebar"] [data-testid="stNumberInputContainer"] [data-baseweb="base-input"] {
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            height: 100% !important;
            min-height: 100% !important;
        }

        /* Actual numeric field */
        [data-testid="stSidebar"] [data-testid="stNumberInputContainer"] input[data-testid="stNumberInputField"],
        [data-testid="stSidebar"] [data-testid="stNumberInputContainer"] input[type="number"] {
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            outline: none !important;
            height: 100% !important;
            min-height: 100% !important;
            padding: 0 var(--sb-control-pad-x) !important;
            margin: 0 !important;
            color: var(--sb-text) !important;
            -webkit-text-fill-color: var(--sb-text) !important;
            font-size: var(--sb-control-font) !important;
            box-sizing: border-box !important;
        }

        /* Button strip on the right: embedded +/- segments */
        [data-testid="stSidebar"] [data-testid="stNumberInputContainer"] button[data-testid^="stNumberInputStep"] {
            background: transparent !important;
            border: none !important;
            border-left: 1px solid rgba(0, 191, 255, 0.18) !important;
            color: var(--sb-muted) !important;
            height: 100% !important;
            min-height: 100% !important;
            width: 48px !important;
            min-width: 48px !important;
            padding: 0 !important;
            margin: 0 !important;
            border-radius: 0 !important;
            box-shadow: none !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            line-height: 0 !important;
        }

        [data-testid="stSidebar"] [data-testid="stNumberInputContainer"] button[data-testid^="stNumberInputStep"]:hover {
            background: rgba(0, 240, 255, 0.06) !important;
            color: var(--sb-text) !important;
        }

        [data-testid="stSidebar"] [data-testid="stNumberInputContainer"]:focus-within {
            border-color: var(--sb-control-border-focus) !important;
            box-shadow: 0 0 10px rgba(0, 191, 255, 0.16) !important;
        }

        /* Radio: consistent spacing and alignment */
        [data-testid="stSidebar"] .stRadio [role="radiogroup"] {
            gap: 0.45rem !important;
        }

        [data-testid="stSidebar"] .stRadio label {
            color: var(--sb-text) !important;
            font-weight: 600 !important;
            font-size: 0.95rem !important;
        }

        /* Section gaps: clearer separation between sidebar sections */
        .block-gap {
            margin-top: 1.05rem;
            margin-bottom: 0.35rem;
        }

        .footer {
            margin-top: 1.8rem;
            text-align: center;
            font-size: 0.95rem;
            color: var(--muted);
            padding: 1rem 0;
            border-top: 1px solid var(--border);
            text-shadow: 0 0 8px rgba(0, 191, 255, 0.15);
        }

        /* .block-gap overridden above for sidebar rhythm */

        @media (max-width: 900px) {
            .main-title {
                font-size: 1.9rem;
            }
            .sub-title {
                font-size: 1.0rem;
            }
            .card-value {
                font-size: 1.8rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_divider() -> None:
    st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)


def render_card(title: str, value: str, subtitle: str, card_class: str = "metric-blue") -> None:
    st.markdown(
        f"""
        <div class="card glow-card {card_class}">
            <div class="card-title">{title}</div>
            <div class="card-value">{value}</div>
            <div class="card-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_recommendation_table(df: pd.DataFrame, highlight_first: bool = True):
    def _alt_rows(row: pd.Series) -> list[str]:
        shade = "background-color: rgba(255, 255, 255, 0.03);" if row.name % 2 == 0 else ""
        return [shade for _ in row]

    def _highlight(row: pd.Series) -> list[str]:
        if not highlight_first:
            return ["" for _ in row]
        color = "rgba(0, 191, 255, 0.22)" if row.name == 0 else ""
        return [f"background-color: {color}" if color else "" for _ in row]

    format_map = {}
    gradient_cols = []
    for col in df.columns:
        if "Calories" in col or "Burned" in col or "Gap" in col:
            format_map[col] = "{:.1f}"
            gradient_cols.append(col)
        if "Protein" in col or "Carbs" in col or "Fat" in col:
            format_map[col] = "{:.1f}"
            gradient_cols.append(col)

    styler = (
        df.style
        .apply(_alt_rows, axis=1)
        .apply(_highlight, axis=1)
        .format(format_map)
        .set_table_styles(
            [
                {"selector": "th", "props": "background-color: rgba(59,130,246,0.18); color: #e5edf8; border-bottom: 1px solid rgba(255,255,255,0.10);"},
                {"selector": "td", "props": "color: #e5edf8; border-bottom: 1px solid rgba(255,255,255,0.05);"},
                {"selector": "", "props": "background-color: rgba(255,255,255,0.02);"},
            ]
        )
    )

    # pandas executes Styler functions lazily during rendering, so guard upfront.
    if gradient_cols and MATPLOTLIB_AVAILABLE:
        styler = styler.background_gradient(subset=gradient_cols, cmap="Blues")
    return styler


def summarise_selected_meals(meals: dict) -> tuple[pd.DataFrame, float, dict]:
    rows = []
    total_calories = 0.0
    total_protein = 0.0
    total_carbs = 0.0
    total_fat = 0.0

    for meal_name in ["Breakfast", "Lunch", "Dinner"]:
        meal_df = meals.get(meal_name, pd.DataFrame())
        if meal_df.empty:
            continue

        best = meal_df.iloc[0]
        calories = float(best.get("calories", 0) or 0)
        protein = float(best.get("protein", 0) or 0)
        carbs = float(best.get("carbs", 0) or 0)
        fat = float(best.get("fat", 0) or 0)

        total_calories += calories
        total_protein += protein
        total_carbs += carbs
        total_fat += fat

        rows.append(
            {
                "Meal": meal_name,
                "Food Item": best.get("food_item", "N/A"),
                "Calories": calories,
                "Protein": protein,
                "Carbs": carbs,
                "Fat": fat,
            }
        )

    summary = pd.DataFrame(rows)
    actual_macros = {
        "protein": round(total_protein, 1),
        "carbs": round(total_carbs, 1),
        "fat": round(total_fat, 1),
    }
    return summary, round(total_calories, 1), actual_macros


def calculate_workout_burn_target(goal: str, daily_calories: int) -> int:
    if goal == "Weight Loss":
        return int(daily_calories * 0.22)
    if goal == "Muscle Gain":
        return int(daily_calories * 0.14)
    return int(daily_calories * 0.18)


def sidebar_inputs() -> tuple[bool, dict]:
    with st.sidebar:
        st.markdown('<div class="sidebar-title">Input Mode</div>', unsafe_allow_html=True)
        input_mode = st.radio("Select input mode", ["Manual Form", "Natural Language (NLP)"])
        st.markdown('<div class="block-gap"></div>', unsafe_allow_html=True)

        extracted = st.session_state.get("nlp_extracted", {})
        if input_mode == "Natural Language (NLP)":
            st.markdown('<div class="sidebar-title">Natural Language Input</div>', unsafe_allow_html=True)
            if NLP_AVAILABLE:
                st.caption("spaCy status: Available and active.")
            else:
                st.caption("spaCy status: Not available. Using regex fallback mode.")

            nlp_text = st.text_area(
                "Describe your profile",
                placeholder="Example: I am 27 years old, 72 kg, 174 cm, vegetarian, and want muscle gain.",
                height=130,
                key="nlp_text",
            )
            if st.button("Analyze Input", width="stretch"):
                if nlp_text.strip():
                    st.session_state["nlp_extracted"] = extract_user_details(nlp_text)
                    extracted = st.session_state.get("nlp_extracted", {})

            if extracted:
                preview = {
                    "Age": extracted.get("age"),
                    "Weight": extracted.get("weight"),
                    "Height": extracted.get("height"),
                    "Goal": extracted.get("goal"),
                    "Diet": extracted.get("diet_preference"),
                }
                st.caption("Detected values from text")
                detected_items = {k: v for k, v in preview.items() if v is not None}
                if detected_items:
                    rows = "".join(
                        [
                            f'<div class="detected-row"><span class="detected-label">{k}</span><span class="detected-value">{v}</span></div>'
                            for k, v in detected_items.items()
                        ]
                    )
                    st.markdown(f'<div class="detected-card">{rows}</div>', unsafe_allow_html=True)

        st.markdown('<div class="block-gap"></div>', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-title">Personal Details</div>', unsafe_allow_html=True)

        gender = st.selectbox("Gender", ["Male", "Female"])
        age = st.number_input(
            "Age (years)",
            min_value=10,
            max_value=100,
            value=int(extracted.get("age") if extracted.get("age") else 25),
            step=1,
        )
        weight = st.number_input(
            "Weight (kg)",
            min_value=20.0,
            max_value=300.0,
            value=float(extracted.get("weight") if extracted.get("weight") else 70.0),
            step=0.5,
        )
        height = st.number_input(
            "Height (cm)",
            min_value=120.0,
            max_value=230.0,
            value=float(extracted.get("height") if extracted.get("height") else 170.0),
            step=0.5,
        )

        st.markdown('<div class="block-gap"></div>', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-title">Fitness Preferences</div>', unsafe_allow_html=True)

        goal_options = ["Weight Loss", "Muscle Gain", "Maintain"]
        default_goal = extracted.get("goal") if extracted.get("goal") in goal_options else "Maintain"
        goal = st.selectbox("Fitness Goal", goal_options, index=goal_options.index(default_goal))

        activity = st.selectbox(
            "Activity Level",
            ["Sedentary", "Lightly Active", "Moderately Active", "Very Active", "Extra Active"],
            index=2,
        )

        diet_options = ["Non-Vegetarian", "Vegetarian"]
        default_diet = extracted.get("diet_preference") if extracted.get("diet_preference") in diet_options else "Non-Vegetarian"
        diet_pref = st.selectbox("Diet Preference", diet_options, index=diet_options.index(default_diet))

        st.markdown('<div class="block-gap"></div>', unsafe_allow_html=True)
        generate = st.button("Generate Recommendations", width="stretch")

    values = {
        "gender": gender,
        "age": int(age),
        "weight": float(weight),
        "height": float(height),
        "goal": goal,
        "activity": activity,
        "diet_pref": diet_pref,
        "input_mode": input_mode,
    }
    return generate, values


def main() -> None:
    st.set_page_config(
        page_title="Diet and Workout Recommendation System",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    apply_global_css()

    st.markdown('<div class="main-title fade-in">Diet and Workout Recommendation System</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title fade-in">AI-Powered Diet & Workout Intelligence System</div>',
        unsafe_allow_html=True,
    )
    render_divider()

    food_df, exercise_df, gym_df = get_dataframes()
    generate, user_values = sidebar_inputs()

    if not generate:
        with st.container():
            st.markdown('<div class="card fade-in">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">How to use this application</div>', unsafe_allow_html=True)
            st.write(
                "Provide your profile details in the sidebar, then generate recommendations to receive "
                "meal plans, ranked workouts, nutrition analytics, weekly plan export, and health analysis."
            )
            st.markdown('</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="footer">Developed as an AI-based Diet and Workout Recommendation System</div>',
            unsafe_allow_html=True,
        )
        return

    bmi = calculate_bmi(user_values["weight"], user_values["height"])
    bmi_category = classify_bmi(bmi)
    daily_calories = calculate_daily_calories(
        age=user_values["age"],
        weight_kg=user_values["weight"],
        height_cm=user_values["height"],
        gender=user_values["gender"],
        goal=user_values["goal"],
        activity_level=user_values["activity"],
    )

    calorie_split = split_calories(daily_calories)
    macro_targets = calculate_macro_targets(daily_calories, user_values["goal"])

    meals = recommend_daily_meals(
        food_df=food_df,
        calorie_split=calorie_split,
        diet_preference=user_values["diet_pref"],
        macro_targets=macro_targets,
        top_n=5,
    )

    meal_summary_df, total_calories_from_meals, actual_macros = summarise_selected_meals(meals)

    workout_burn_target = calculate_workout_burn_target(user_values["goal"], daily_calories)
    workout_df = recommend_workouts(
        exercise_df=exercise_df,
        goal=user_values["goal"],
        calorie_burn_target=workout_burn_target,
        top_n=8,
    )

    weekly_meal_plan_df = generate_weekly_meal_plan(
        food_df=food_df,
        calorie_split=calorie_split,
        diet_preference=user_values["diet_pref"],
        macro_targets=macro_targets,
    )

    health_score = calculate_health_score(
        bmi=bmi,
        calorie_target=daily_calories,
        total_calories=total_calories_from_meals,
        macro_targets=macro_targets,
        actual_macros=actual_macros,
    )

    with st.container():
        col_bmi, col_calorie = st.columns(2)
        with col_bmi:
            render_card(
                title="BMI",
                value=f"{bmi}",
                subtitle=f"Category: {bmi_category}",
                card_class="metric-green",
            )
        with col_calorie:
            render_card(
                title="Daily Calorie Target",
                value=f"{daily_calories} kcal",
                subtitle=f"Goal: {user_values['goal']}",
                card_class="metric-blue",
            )

    render_divider()

    with st.container():
        st.markdown('<div class="section-title">Macro Targets</div>', unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        with m1:
            render_card(
                title="Protein Target",
                value=f"{macro_targets['protein_g']} g",
                subtitle=f"{macro_targets['protein_pct']} percent of calories",
                card_class="metric-green",
            )
        with m2:
            render_card(
                title="Carbs Target",
                value=f"{macro_targets['carbs_g']} g",
                subtitle=f"{macro_targets['carbs_pct']} percent of calories",
                card_class="metric-blue",
            )
        with m3:
            render_card(
                title="Fat Target",
                value=f"{macro_targets['fat_g']} g",
                subtitle=f"{macro_targets['fat_pct']} percent of calories",
                card_class="metric-blue",
            )

    render_divider()

    tabs = st.tabs(
        [
            "Meal Plan",
            "Workout Plan",
            "Nutrition Summary",
            "Calorie Target",
            "Macro Intelligence",
            "Charts",
            "Health Analysis",
        ]
    )

    with tabs[0]:
        with st.container():
            st.markdown('<div class="section-title">Meal Recommendations</div>', unsafe_allow_html=True)
            for meal_name in ["Breakfast", "Lunch", "Dinner"]:
                st.markdown(f"#### {meal_name}")
                meal_df = meals.get(meal_name, pd.DataFrame())
                if meal_df.empty:
                    st.warning(f"No recommendations found for {meal_name}.")
                    continue

                display_df = meal_df.rename(
                    columns={
                        "food_item": "Food Item",
                        "category": "Category",
                        "calories": "Calories",
                        "protein": "Protein",
                        "carbs": "Carbs",
                        "fat": "Fat",
                        "calorie_gap": "Calorie Gap",
                        "macro_score": "Macro Score",
                    }
                )
                st.dataframe(style_recommendation_table(display_df, highlight_first=True), width="stretch")

    with tabs[1]:
        with st.container():
            st.markdown('<div class="section-title">Workout Recommendations</div>', unsafe_allow_html=True)
            st.caption(f"Calorie burn alignment target: {workout_burn_target} kcal per workout")
            if workout_df.empty:
                st.warning("No workout recommendations available for the current input.")
            else:
                st.dataframe(style_recommendation_table(workout_df, highlight_first=True), width="stretch")

            if "exercise_schedule" in gym_df.columns and "bmi_category" in gym_df.columns:
                schedule_rows = gym_df[gym_df["bmi_category"].str.lower() == bmi_category.lower()]
                if not schedule_rows.empty:
                    st.info(f"Recommended schedule from BMI mapping: {schedule_rows.iloc[0].get('exercise_schedule', 'N/A')}")

    with tabs[2]:
        with st.container():
            st.markdown('<div class="section-title">Nutrition Summary</div>', unsafe_allow_html=True)
            if meal_summary_df.empty:
                st.warning("No meal summary could be generated.")
            else:
                st.dataframe(style_recommendation_table(meal_summary_df, highlight_first=False), width="stretch")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Calories", f"{total_calories_from_meals:.1f}")
            c2.metric("Total Protein", f"{actual_macros['protein']:.1f} g")
            c3.metric("Total Carbs", f"{actual_macros['carbs']:.1f} g")
            c4.metric("Total Fat", f"{actual_macros['fat']:.1f} g")

    with tabs[3]:
        with st.container():
            st.markdown('<div class="section-title">Calorie Target Planning</div>', unsafe_allow_html=True)
            split_df = pd.DataFrame(
                {
                    "Meal": ["Breakfast", "Lunch", "Dinner"],
                    "Target Calories": [
                        calorie_split["Breakfast"],
                        calorie_split["Lunch"],
                        calorie_split["Dinner"],
                    ],
                }
            )
            st.dataframe(style_recommendation_table(split_df, highlight_first=False), width="stretch")

            st.markdown("#### Calorie-Matched Alternatives")
            for meal_name in ["Breakfast", "Lunch", "Dinner"]:
                alternatives = recommend_meals_by_calorie(
                    food_df,
                    calorie_target=calorie_split[meal_name],
                    meal_type=meal_name,
                    diet_preference=user_values["diet_pref"],
                    top_n=3,
                    macro_targets=None,
                )
                if alternatives.empty:
                    st.warning(f"No calorie-matched alternatives available for {meal_name}.")
                    continue

                alt_display = alternatives.rename(
                    columns={
                        "food_item": "Food Item",
                        "category": "Category",
                        "calories": "Calories",
                        "protein": "Protein",
                        "carbs": "Carbs",
                        "fat": "Fat",
                        "calorie_gap": "Calorie Gap",
                    }
                )
                st.markdown(meal_name)
                st.dataframe(style_recommendation_table(alt_display, highlight_first=True), width="stretch")

    with tabs[4]:
        with st.container():
            st.markdown('<div class="section-title">Macro Intelligence</div>', unsafe_allow_html=True)
            compare_df = pd.DataFrame(
                {
                    "Macro": ["Protein", "Carbs", "Fat"],
                    "Target": [
                        macro_targets["protein_g"],
                        macro_targets["carbs_g"],
                        macro_targets["fat_g"],
                    ],
                    "Actual": [
                        actual_macros["protein"],
                        actual_macros["carbs"],
                        actual_macros["fat"],
                    ],
                }
            )
            compare_df["Difference"] = (compare_df["Actual"] - compare_df["Target"]).round(1)
            st.dataframe(style_recommendation_table(compare_df, highlight_first=False), width="stretch")

            macro_chart_df = compare_df.melt(id_vars="Macro", value_vars=["Target", "Actual"], var_name="Type", value_name="Grams")
            chart = px.bar(
                macro_chart_df,
                x="Macro",
                y="Grams",
                color="Type",
                barmode="group",
                color_discrete_sequence=["#3b82f6", "#00bfff"],
                title="Target vs Actual Macros",
            )
            chart.update_layout(
                height=340,
                margin=dict(t=40, b=20, l=20, r=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e5edf8"),
            )
            st.plotly_chart(chart, width="stretch")

    with tabs[5]:
        with st.container():
            st.markdown('<div class="section-title">Charts</div>', unsafe_allow_html=True)
            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                pie_df = pd.DataFrame(
                    {
                        "Macro": ["Protein", "Carbs", "Fat"],
                        "Grams": [actual_macros["protein"], actual_macros["carbs"], actual_macros["fat"]],
                    }
                )
                pie = px.pie(
                    pie_df,
                    names="Macro",
                    values="Grams",
                    hole=0.35,
                    title="Macro Distribution from Selected Meals",
                    color_discrete_sequence=["#00bfff", "#3b82f6", "#94a3b8"],
                )
                pie.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#e5edf8"),
                )
                st.plotly_chart(pie, width="stretch")

            with chart_col2:
                if workout_df.empty:
                    st.info("Workout chart is not available because no workout rows were returned.")
                else:
                    workout_chart = px.bar(
                        workout_df,
                        x="Estimated Calories Burned",
                        y="Workout Name",
                        orientation="h",
                        color="Calorie Alignment Gap",
                        color_continuous_scale="Blues",
                        title="Workout Ranking by Calorie Alignment",
                    )
                    workout_chart.update_layout(
                        height=500,
                        margin=dict(t=40, b=20, l=20, r=20),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#e5edf8"),
                    )
                    st.plotly_chart(workout_chart, width="stretch")

    with tabs[6]:
        with st.container():
            st.markdown('<div class="section-title">Health Analysis</div>', unsafe_allow_html=True)

            score_col1, score_col2 = st.columns([1, 2])
            with score_col1:
                render_card(
                    title="Health Score",
                    value=f"{health_score['health_score']}/10",
                    subtitle=f"Status: {health_score['status']}",
                    card_class="metric-green" if health_score["status"] == "Good" else "metric-blue",
                )

            with score_col2:
                score_breakdown = pd.DataFrame(
                    {
                        "Component": ["BMI Score", "Calorie Score", "Macro Score"],
                        "Score": [
                            health_score["bmi_score"],
                            health_score["calorie_score"],
                            health_score["macro_score"],
                        ],
                    }
                )
                st.dataframe(style_recommendation_table(score_breakdown, highlight_first=False), width="stretch")
                st.caption(
                    f"Calorie difference: {health_score['calorie_diff_pct']} percent. "
                    f"Average macro difference: {health_score['avg_macro_diff_pct']} percent."
                )

            st.markdown("#### Weekly Meal Plan")
            st.dataframe(style_recommendation_table(weekly_meal_plan_df, highlight_first=False), width="stretch")

            csv_data = weekly_meal_plan_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Weekly Meal Plan CSV",
                data=csv_data,
                file_name="weekly_meal_plan.csv",
                mime="text/csv",
            )

    st.markdown(
        '<div class="footer">Developed as an AI-based Diet and Workout Recommendation System</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
