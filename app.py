"""Streamlit entry point for the Review Authenticity Engine."""

import streamlit as st

from fraudscope.config import MODEL_URL, NOTEBOOK_URL, REPO_URL
from fraudscope.ui import method_tab, product_tab, rings_tab, score_tab
from fraudscope.ui.style import CSS

st.set_page_config(page_title="Review Authenticity Engine", layout="wide", initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)

st.markdown(
    f"""
    <div class="app-header">
      <div class="app-kicker">Fake review detection, research demo</div>
      <h1>Review Authenticity Engine</h1>
      <p>Scores individual product reviews with a calibrated DistilBERT v2 classifier, and detects coordinated
      reviewer groups using a behaviour graph (with optional text-embedding similarity on graph edges).
      Historical v1 research benchmarks are preserved in Method and results.</p>
      <div class="app-links">
        <a href="{REPO_URL}" target="_blank">Source code</a>
        <a href="{MODEL_URL}" target="_blank">Model on Hugging Face</a>
        <a href="{NOTEBOOK_URL}" target="_blank">Training notebook</a>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

score, product, rings, method = st.tabs(
    ["Score a review", "Product analysis", "Coordinated clusters", "Method and results"]
)
with score:
    score_tab.render()
with product:
    product_tab.render()
with rings:
    rings_tab.render()
with method:
    method_tab.render()
