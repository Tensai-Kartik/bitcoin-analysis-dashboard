import html
import streamlit as st


def card(title, value, subtitle=None):
    """Render a responsive dark-themed KPI card without text truncation."""
    safe_title = html.escape(str(title))
    safe_value = html.escape(str(value))
    sub_html = (
        f'<div class="kpi-sub">{html.escape(str(subtitle))}</div>'
        if subtitle
        else ""
    )
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{safe_title}</div>
            <div class="kpi-value">{safe_value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
