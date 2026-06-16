import streamlit as st
import pandas as pd
import numpy as np
import os
import io

def page_data_overview():
    """Render the Data Upload and Overview page."""
    st.header("Data Ingestion & Overview")
    
    if "datasets" not in st.session_state:
        st.session_state["datasets"] = {}
        
    if "df" in st.session_state and st.session_state["df"] is not None:
        if "default_stock" not in st.session_state["datasets"]:
            st.session_state["datasets"]["default_stock"] = st.session_state["df"]
            
    # Data Loading Section
    st.subheader("Load Data")
    tab1, tab2, tab3, tab4 = st.tabs(["Upload File", "Enter File Path", "Download from URL", "Download from Stock API"])
    
    new_df = None
    stock_name = None
    
    with tab1:
        st.markdown("**Upload CSV, Excel, JSON, Parquet, HDF5, Feather, Pickle, or TXT file.**")
        uploaded_files = st.file_uploader(
            "Upload stock data", 
            accept_multiple_files=True,
            type=["csv", "xlsx", "xls", "json", "parquet", "hdf", "h5", "feather", "pkl", "pickle", "txt"]
        )
        if uploaded_files:
            for uf in uploaded_files:
                if st.button(f"Load {uf.name}"):
                    try:
                        loaded = load_data_from_any_source(file=uf)
                        if loaded is not None:
                            st.session_state["datasets"][uf.name.split('.')[0]] = loaded
                            st.success(f"Successfully loaded {uf.name}!")
                    except Exception as e:
                        st.error(f"Error loading {uf.name}: {e}")
                        
    with tab2:
        local_path = st.text_input("Enter local file path")
        path_name = st.text_input("Assign a name for this stock (e.g. AAPL)", key="path_name")
        if st.button("Load from Path"):
            if os.path.exists(local_path):
                try:
                    loaded = load_data_from_any_source(filepath=local_path)
                    if loaded is not None:
                        name = path_name if path_name else os.path.basename(local_path).split('.')[0]
                        st.session_state["datasets"][name] = loaded
                        st.success(f"Successfully loaded {name} from path!")
                except Exception as e:
                    st.error(f"Error loading from path: {e}")
            else:
                st.error("File not found! Check the path and try again.")
                
    with tab3:
        url_input = st.text_input("Enter URL (HTTP/HTTPS) to data file")
        url_name = st.text_input("Assign a name for this stock", key="url_name")
        if st.button("Load from URL"):
            if url_input:
                try:
                    loaded = load_data_from_any_source(url=url_input)
                    if loaded is not None:
                        name = url_name if url_name else "URL_Data"
                        st.session_state["datasets"][name] = loaded
                        st.success(f"Successfully loaded {name} from URL!")
                except Exception as e:
                    st.error(f"Error loading from URL: {e}")
                    
    with tab4:
        col1, col2 = st.columns(2)
        with col1:
            api_source = st.selectbox("API Source", ["Yahoo Finance", "Alpha Vantage", "Kite Connect"])
            api_symbol = st.text_input("Stock Symbol (e.g. AAPL, RELIANCE.NS)")
        with col2:
            start_d = st.date_input("Start Date", pd.to_datetime("2023-01-01"))
            end_d = st.date_input("End Date", pd.to_datetime("today"))
            interval_sel = st.selectbox("Interval", ["1m", "5m", "15m", "30m", "1h", "1d", "1wk", "1mo"], index=5)
            
        api_key_input = ""
        if api_source in ["Alpha Vantage", "Kite Connect"]:
            api_key_input = st.text_input("API Key (Required)", type="password")
            
        if st.button("Download from API"):
            if not api_symbol:
                st.error("Please enter a stock symbol")
            else:
                try:
                    source_key = 'yfinance' if api_source == 'Yahoo Finance' else ('alpha_vantage' if api_source == 'Alpha Vantage' else 'kite')
                    loaded = load_data_from_any_source(
                        symbol=api_symbol,
                        source=source_key,
                        start_date=start_d.strftime("%Y-%m-%d"),
                        end_date=end_d.strftime("%Y-%m-%d"),
                        interval=interval_sel,
                        api_key=api_key_input
                    )
                    if loaded is not None:
                        st.session_state["datasets"][api_symbol] = loaded
                        st.success(f"Successfully loaded {api_symbol} from {api_source}!")
                except Exception as e:
                    st.error(f"Error loading from API: {e}")
                    if api_source == 'Kite Connect':
                        st.info("Note: Kite Connect requires a valid session token flow which is complex for a generic loader without a web app callback setup.")

    st.markdown("---")
    
    if not st.session_state["datasets"]:
        st.info("Please load at least one dataset to begin analysis.")
        return
        
    st.subheader("Data Cleaning & Inspection")
    selected_ds = st.selectbox("Select Active Stock to Inspect", list(st.session_state["datasets"].keys()))
    df = st.session_state["datasets"][selected_ds]
    
    # Store legacy df for backward compatibility temporarily
    st.session_state["df"] = df
    
    col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
    col_stat1.metric("Start Date", str(df["DATE"].min().date()))
    col_stat2.metric("End Date", str(df["DATE"].max().date()))
    col_stat3.metric("Total Rows", f"{len(df):,}")
    col_stat4.metric("Columns", f"{len(df.columns)}")
    
    st.write("**Data Preview (First 10 Rows)**")
    st.dataframe(df.head(10), use_container_width=True)
    
    with st.expander("Data Types & Missing Values"):
        info_df = pd.DataFrame({
            "Data Type": df.dtypes,
            "Missing Values": df.isnull().sum(),
            "% Missing": (df.isnull().sum() / len(df) * 100).round(2)
        })
        st.dataframe(info_df, use_container_width=True)
        
    with st.expander("Data Cleaning Options"):
        clean_ffill = st.checkbox("Fill missing values with forward fill")
        clean_drop_dup = st.checkbox("Remove duplicate dates")
        clean_sort = st.checkbox("Sort by date ascending", value=True)
        
        if st.button("Apply cleaning operations"):
            cleaned = df.copy()
            if clean_drop_dup:
                cleaned = cleaned.drop_duplicates(subset=["DATE"])
            if clean_sort:
                cleaned = cleaned.sort_values("DATE")
            if clean_ffill:
                cleaned = cleaned.ffill()
            st.session_state["datasets"][selected_ds] = cleaned
            st.session_state["df"] = cleaned
            st.success("Cleaning operations applied!")
            st.rerun()
            
    with st.expander("Export Data"):
        export_fmt = st.selectbox("Export Format", ["CSV", "Excel", "Parquet", "JSON"])
        
        @st.cache_data
        def convert_df(df_to_export, fmt):
            if fmt == "CSV":
                return df_to_export.to_csv(index=False).encode('utf-8')
            elif fmt == "Excel":
                output = io.BytesIO()
                with pd.ExcelWriter(output, engine='openpyxl') as writer:
                    df_to_export.to_excel(writer, index=False)
                return output.getvalue()
            elif fmt == "Parquet":
                output = io.BytesIO()
                df_to_export.to_parquet(output, index=False)
                return output.getvalue()
            elif fmt == "JSON":
                return df_to_export.to_json(orient="records").encode('utf-8')
                
        export_data = convert_df(df, export_fmt)
        mime_types = {
            "CSV": "text/csv",
            "Excel": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "Parquet": "application/octet-stream",
            "JSON": "application/json"
        }
        exts = {"CSV": ".csv", "Excel": ".xlsx", "Parquet": ".parquet", "JSON": ".json"}
        
        st.download_button(
            label=f"Download as {export_fmt}",
            data=export_data,
            file_name=f"{selected_ds}_cleaned{exts[export_fmt]}",
            mime=mime_types[export_fmt]
        )

