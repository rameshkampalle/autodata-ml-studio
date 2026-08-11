import streamlit as st

def apply_custom_styles():
    st.markdown("""
    <style>
        .main-header {
            font-size: 2.2rem;
            font-weight: 700;
            color: #1E88E5;
            margin-bottom: 0px;
        }
        .sub-header {
            font-size: 1rem;
            color: #555555;
            margin-bottom: 20px;
        }
    </style>
    """, unsafe_allow_html=True)
