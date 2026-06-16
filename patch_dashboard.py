import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
import io

DASHBOARD_LAYOUT_FILE = "dashboard_layout.json"

def load_dashboard_layout():
    if os.path.exists(DASHBOARD_LAYOUT_FILE):
        try:
            with open(DASHBOARD_LAYOUT_FILE, "r") as f:
                return json.load(f)
        except:
            return []
    return []

def save_dashboard_layout(layout):
    with open(DASHBOARD_LAYOUT_FILE, "w") as f:
        json.dump(layout, f, indent=2)

def generate_chart(df, config):
    ctype = config.get("type", "Candlestick")
    title = config.get("title", f"{ctype} Chart")
    
    if ctype == "Candlestick":
        fig = go.Figure(data=[go.Candlestick(
            x=df['DATE'], open=df['OPEN'], high=df['HIGH'], low=df['LOW'], close=df['CLOSE']
        )])
        fig.update_layout(title=title, template="simple_white", margin=dict(l=0, r=0, b=0, t=30))
        return fig
    
    elif ctype == "Line chart":
        y_col = config.get("y", "CLOSE")
        fig = px.line(df, x="DATE", y=y_col, title=title, template="simple_white")
        fig.update_layout(margin=dict(l=0, r=0, b=0, t=30))
        return fig
        
    elif ctype == "Bar chart":
        y_col = config.get("y", "VOLUME")
        fig = px.bar(df, x="DATE", y=y_col, title=title, template="simple_white")
        fig.update_layout(margin=dict(l=0, r=0, b=0, t=30))
        return fig
        
    elif ctype == "Distribution (Seaborn)":
        fig, ax = plt.subplots(figsize=(6, 4))
        y_col = config.get("y", "CLOSE")
        sns.histplot(df[y_col].dropna(), kde=True, ax=ax, color='black')
        ax.set_title(title)
        return fig
        
    elif ctype == "Correlation Heatmap (Seaborn)":
        fig, ax = plt.subplots(figsize=(6, 4))
        cols = ["OPEN", "HIGH", "LOW", "CLOSE", "VOLUME"]
        sns.heatmap(df[cols].corr(), annot=True, cmap="Greys", ax=ax)
        ax.set_title(title)
        return fig

    # Fallback
    fig = px.line(df, x="DATE", y="CLOSE", title=title, template="simple_white")
    return fig

def render_chart_builder():
    st.sidebar.subheader("CHART BUILDER")
    with st.sidebar.expander("Add New Chart", expanded=True):
        ctype = st.selectbox("Chart Type", [
            "Candlestick", "Line chart", "Bar chart", "Distribution (Seaborn)", "Correlation Heatmap (Seaborn)"
        ])
        title = st.text_input("Chart Title", f"Custom {ctype}")
        y_col = st.selectbox("Y-Axis Column", ["CLOSE", "OPEN", "HIGH", "LOW", "VOLUME"])
        
        if st.button("Add Chart to Dashboard"):
            chart_id = f"chart_{len(st.session_state['dashboard_charts'])}"
            st.session_state["dashboard_charts"].append({
                "id": chart_id,
                "type": ctype,
                "title": title,
                "y": y_col
            })
            st.rerun()

def apply_template(template_name):
    if template_name == "Price Action Dashboard":
        st.session_state["dashboard_charts"] = [
            {"id": "c1", "type": "Candlestick", "title": "Price Action"},
            {"id": "c2", "type": "Bar chart", "title": "Volume Analysis", "y": "VOLUME"}
        ]
    elif template_name == "Statistical Analysis Dashboard":
        st.session_state["dashboard_charts"] = [
            {"id": "c1", "type": "Distribution (Seaborn)", "title": "Price Distribution", "y": "CLOSE"},
            {"id": "c2", "type": "Correlation Heatmap (Seaborn)", "title": "Feature Correlation"}
        ]

def page_dynamic_dashboard():
    st.header("Dynamic Technical Dashboard")
    
    if "df" not in st.session_state or st.session_state["df"] is None:
        st.warning("Please load data in the Data Ingestion page first.")
        return
        
    df = st.session_state["df"]
    
    if "dashboard_charts" not in st.session_state:
        st.session_state["dashboard_charts"] = load_dashboard_layout()
        
    render_chart_builder()
    
    # Controls
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        cols_count = st.radio("Grid Columns", [1, 2, 3], index=1, horizontal=True)
    with col2:
        if st.button("Save Layout"):
            save_dashboard_layout(st.session_state["dashboard_charts"])
            st.success("Layout saved!")
    with col3:
        if st.button("Clear All"):
            st.session_state["dashboard_charts"] = []
            st.rerun()
    with col4:
        template = st.selectbox("Load Template", ["Custom", "Price Action Dashboard", "Statistical Analysis Dashboard"])
        if template != "Custom" and st.button("Apply Template"):
            apply_template(template)
            st.rerun()
            
    st.markdown("---")
    
    # Render Grid
    if not st.session_state["dashboard_charts"]:
        st.info("Your dashboard is empty. Add charts from the sidebar Chart Builder!")
        return
        
    grid_cols = st.columns(cols_count)
    for i, chart_config in enumerate(st.session_state["dashboard_charts"]):
        col = grid_cols[i % cols_count]
        with col:
            st.write(f"**{chart_config['title']}**")
            fig = generate_chart(df, chart_config)
            
            if isinstance(fig, go.Figure):
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.pyplot(fig, use_container_width=True)
                
            if st.button(f"Remove##{chart_config['id']}", key=f"rm_{chart_config['id']}"):
                st.session_state["dashboard_charts"] = [c for c in st.session_state["dashboard_charts"] if c["id"] != chart_config["id"]]
                st.rerun()
