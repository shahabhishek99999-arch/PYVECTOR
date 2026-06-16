def page_strategy_editor():
    """Render the Strategy Editor and Backtesting page."""
    st.header("Strategy Editor and Backtest")

    if "df" not in st.session_state:
        st.warning("No data loaded. Please upload a CSV file on the Data Upload page.")
        return

    df = st.session_state["df"].copy()

    try:
        from streamlit_ace import st_ace
        ace_available = True
    except ImportError:
        ace_available = False

    strategy_name = st.text_input("Strategy Name", value="My Strategy")

    st.subheader("Strategy Code")
    st.caption(
        "The variable `df` is available with columns: DATE, OPEN, HIGH, LOW, CLOSE, VOLUME. "
        "Your code must define `buy_signals` and `sell_signals` as NumPy boolean arrays."
        "\nFor Parameter Optimization, use placeholders like `{param1}` in your code."
    )

    if ace_available:
        code = st_ace(
            value=st.session_state.get("strategy_code", DEFAULT_STRATEGY_CODE),
            language="python",
            theme="monokai",
            height=350,
            key="strategy_editor",
            auto_update=True,
            font_size=14,
        )
    else:
        code = st.text_area(
            "Strategy Code",
            value=st.session_state.get("strategy_code", DEFAULT_STRATEGY_CODE),
            height=350,
            key="strategy_editor_textarea",
        )

    st.session_state["strategy_code"] = code

    col_save, col_run, _ = st.columns([1, 1, 4])

    with col_save:
        if st.button("Save Strategy"):
            if not strategy_name.strip():
                st.error("Please enter a strategy name.")
            elif not code.strip():
                st.error("Strategy code cannot be empty.")
            else:
                save_strategy(strategy_name.strip(), code)
                st.success(f"Strategy '{strategy_name}' saved.")

    with col_run:
        run_backtest = st.button("Run Backtest")

    st.markdown("---")
    st.subheader("Parameter Optimization")
    st.caption("Use placeholders like `{param1}` in your code. Example: `short_ma = df['CLOSE'].rolling(window={param1}).mean()`")
    
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.write("Parameter 1 ({param1})")
        p1_min = st.number_input("Min##1", value=10)
        p1_max = st.number_input("Max##1", value=50)
        p1_step = st.number_input("Step##1", value=10)
    with col_p2:
        st.write("Parameter 2 ({param2})")
        p2_min = st.number_input("Min##2", value=50)
        p2_max = st.number_input("Max##2", value=200)
        p2_step = st.number_input("Step##2", value=50)
        
    run_opt = st.button("Run Grid Search Optimization")

    if run_backtest:
        # If running normal backtest, we must clean up {param} tags if they exist.
        # Fallback to standard values if they left placeholders.
        clean_code = code.replace("{param1}", str(p1_min)).replace("{param2}", str(p2_min))
        _run_backtest(df, clean_code)
        
    if run_opt:
        _run_optimization(df, code, p1_min, p1_max, p1_step, p2_min, p2_max, p2_step)

def _run_optimization(df, code, p1_min, p1_max, p1_step, p2_min, p2_max, p2_step):
    try:
        import vectorbt as vbt
    except ImportError:
        st.error("VectorBT is not installed.")
        return
        
    st.write("Running Grid Search...")
    results = []
    
    p1_range = list(range(int(p1_min), int(p1_max) + 1, int(p1_step)))
    p2_range = list(range(int(p2_min), int(p2_max) + 1, int(p2_step)))
    
    progress_bar = st.progress(0)
    total_iters = len(p1_range) * len(p2_range)
    current_iter = 0
    
    for p1 in p1_range:
        for p2 in p2_range:
            try:
                iter_code = code.replace("{param1}", str(p1)).replace("{param2}", str(p2))
                local_vars = {"df": df.copy(), "np": np, "pd": pd}
                exec(iter_code, {}, local_vars)
                
                buy_signals = np.asarray(local_vars.get("buy_signals"), dtype=bool)
                sell_signals = np.asarray(local_vars.get("sell_signals"), dtype=bool)
                
                portfolio = vbt.Portfolio.from_signals(
                    close=df["CLOSE"].values,
                    entries=buy_signals,
                    exits=sell_signals,
                    freq="1D",
                    init_cash=100_000,
                )
                
                ret = portfolio.total_return() * 100
                results.append({"param1": p1, "param2": p2, "return": ret})
            except Exception:
                pass
                
            current_iter += 1
            progress_bar.progress(current_iter / total_iters)
            
    if results:
        res_df = pd.DataFrame(results)
        pivot = res_df.pivot(index="param1", columns="param2", values="return")
        
        st.subheader("Optimization Heatmap (Total Return %)")
        fig = px.imshow(pivot, text_auto=".1f", color_continuous_scale="RdYlGn", 
                        labels=dict(x="Param 2", y="Param 1", color="Return (%)"),
                        template="simple_white")
        st.plotly_chart(fig, use_container_width=True)
        
        best = res_df.loc[res_df['return'].idxmax()]
        st.success(f"Best Parameters: Param1 = {best['param1']}, Param2 = {best['param2']} (Return: {best['return']:.2f}%)")
    else:
        st.error("Optimization failed. Ensure your code uses {param1} and {param2} and runs without errors.")
