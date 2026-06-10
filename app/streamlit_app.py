import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

# Page configuration
st.set_page_config(
    page_title="Cash Flow Forecasting System",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .positive-flow {
        color: #00C851;
        font-weight: bold;
    }
    .negative-flow {
        color: #ff4444;
        font-weight: bold;
    }
    .warning-box {
        background-color: #fff3cd;
        border-left: 5px solid #ffc107;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 5px;
    }
    .success-box {
        background-color: #d4edda;
        border-left: 5px solid #28a745;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'models' not in st.session_state:
    st.session_state.models = {}
if 'predictions' not in st.session_state:
    st.session_state.predictions = None

# Header
st.markdown('<div class="main-header">💰 Cash Flow Forecasting System</div>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/cash-flow.png", width=100)
    st.title("⚙️ Configuration")

    # Data upload section
    st.subheader("📁 Data Upload")
    uploaded_file = st.file_uploader(
        "Upload Cash Flow Data",
        type=['csv', 'txt', 'xlsx'],
        help="Upload your cash flow data file (CSV, TXT, or Excel)"
    )

    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.csv') or uploaded_file.name.endswith('.txt'):
                df = pd.read_csv(uploaded_file, sep='\t')
            else:
                df = pd.read_excel(uploaded_file)

            # Clean column names
            df.columns = df.columns.str.strip()

            # Convert date
            df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y', errors='coerce')
            df = df.sort_values('Date')

            st.session_state.data = df
            st.success(f"✅ Loaded {len(df)} records")
        except Exception as e:
            st.error(f"Error loading file: {str(e)}")

    st.markdown("---")

    # Forecast settings
    st.subheader("🔮 Forecast Settings")
    forecast_horizon = st.selectbox(
        "Forecast Horizon",
        ["1 Month", "3 Months", "6 Months", "12 Months"],
        index=1
    )

    horizon_map = {
        "1 Month": 1,
        "3 Months": 3,
        "6 Months": 6,
        "12 Months": 12
    }
    forecast_periods = horizon_map[forecast_horizon]

    model_type = st.selectbox(
        "ML Model",
        ["XGBoost", "Random Forest", "Gradient Boosting", "Ensemble"],
        help="Select the machine learning model for forecasting"
    )

    confidence_level = st.slider(
        "Confidence Interval",
        min_value=80,
        max_value=99,
        value=95,
        step=1,
        help="Confidence level for prediction intervals"
    )

    st.markdown("---")

    # Risk thresholds
    st.subheader("⚠️ Risk Thresholds")
    overdraft_threshold = st.number_input(
        "Overdraft Alert ($)",
        min_value=-10000000,
        max_value=0,
        value=-500000,
        step=100000,
        help="Alert threshold for negative cash flow"
    )

    liquidity_target = st.number_input(
        "Liquidity Target ($)",
        min_value=0,
        max_value=10000000,
        value=1000000,
        step=100000,
        help="Target cash reserve amount"
    )

# Main content area
if st.session_state.data is not None:
    df = st.session_state.data

    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Dashboard",
        "🔮 Forecasting",
        "⚠️ Risk Analysis",
        "🎯 Scenario Planning"
    ])

    with tab1:
        st.header("Historical Cash Flow Dashboard")

        # Company selector
        companies = df['ticker'].unique()
        selected_company = st.selectbox("Select Company", companies)

        company_data = df[df['ticker'] == selected_company].copy()

        # Key metrics
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            latest_net = company_data['net cash flow-net cash flow'].iloc[-1]
            st.metric(
                "Latest Net Cash Flow",
                f"${latest_net:,.0f}",
                delta=f"{company_data['net cash flow growth'].iloc[-1]:.1f}%"
            )

        with col2:
            avg_operating = company_data['operating cash flow-net operating cash flow'].mean()
            st.metric(
                "Avg Operating Cash Flow",
                f"${avg_operating:,.0f}"
            )

        with col3:
            avg_investment = company_data['investment cash flow-net investment cash flow'].mean()
            st.metric(
                "Avg Investment Cash Flow",
                f"${avg_investment:,.0f}"
            )

        with col4:
            avg_financing = company_data['Cash flow from financing-net cash flow'].mean()
            st.metric(
                "Avg Financing Cash Flow",
                f"${avg_financing:,.0f}"
            )

        st.markdown("---")

        # Time series chart
        col1, col2 = st.columns([2, 1])

        with col1:
            st.subheader("Cash Flow Trends")

            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=company_data['Date'],
                y=company_data['net cash flow-net cash flow'],
                mode='lines+markers',
                name='Net Cash Flow',
                line=dict(color='#1f77b4', width=3),
                marker=dict(size=8)
            ))

            fig.add_trace(go.Scatter(
                x=company_data['Date'],
                y=company_data['operating cash flow-net operating cash flow'],
                mode='lines',
                name='Operating CF',
                line=dict(color='#2ca02c', width=2, dash='dot')
            ))

            fig.add_trace(go.Scatter(
                x=company_data['Date'],
                y=company_data['investment cash flow-net investment cash flow'],
                mode='lines',
                name='Investment CF',
                line=dict(color='#ff7f0e', width=2, dash='dot')
            ))

            fig.add_trace(go.Scatter(
                x=company_data['Date'],
                y=company_data['Cash flow from financing-net cash flow'],
                mode='lines',
                name='Financing CF',
                line=dict(color='#d62728', width=2, dash='dot')
            ))

            fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)

            fig.update_layout(
                height=400,
                hovermode='x unified',
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=0, r=0, t=30, b=0)
            )

            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Cash Flow Composition")

            latest_data = company_data.iloc[-1]
            values = [
                abs(latest_data['operating cash flow-net operating cash flow']),
                abs(latest_data['investment cash flow-net investment cash flow']),
                abs(latest_data['Cash flow from financing-net cash flow'])
            ]

            fig_pie = go.Figure(data=[go.Pie(
                labels=['Operating', 'Investment', 'Financing'],
                values=values,
                hole=0.4,
                marker=dict(colors=['#2ca02c', '#ff7f0e', '#d62728'])
            )])

            fig_pie.update_layout(
                height=400,
                margin=dict(l=0, r=0, t=30, b=0),
                showlegend=True
            )

            st.plotly_chart(fig_pie, use_container_width=True)

        # Statistics table
        st.subheader("Summary Statistics")

        stats_df = pd.DataFrame({
            'Metric': ['Net Cash Flow', 'Operating CF', 'Investment CF', 'Financing CF'],
            'Mean': [
                company_data['net cash flow-net cash flow'].mean(),
                company_data['operating cash flow-net operating cash flow'].mean(),
                company_data['investment cash flow-net investment cash flow'].mean(),
                company_data['Cash flow from financing-net cash flow'].mean()
            ],
            'Std Dev': [
                company_data['net cash flow-net cash flow'].std(),
                company_data['operating cash flow-net operating cash flow'].std(),
                company_data['investment cash flow-net investment cash flow'].std(),
                company_data['Cash flow from financing-net cash flow'].std()
            ],
            'Min': [
                company_data['net cash flow-net cash flow'].min(),
                company_data['operating cash flow-net operating cash flow'].min(),
                company_data['investment cash flow-net investment cash flow'].min(),
                company_data['Cash flow from financing-net cash flow'].min()
            ],
            'Max': [
                company_data['net cash flow-net cash flow'].max(),
                company_data['operating cash flow-net operating cash flow'].max(),
                company_data['investment cash flow-net investment cash flow'].max(),
                company_data['Cash flow from financing-net cash flow'].max()
            ]
        })

        # Format currency
        for col in ['Mean', 'Std Dev', 'Min', 'Max']:
            stats_df[col] = stats_df[col].apply(lambda x: f"${x:,.0f}")

        st.dataframe(stats_df, use_container_width=True, hide_index=True)

    with tab2:
        from components.forecasting_dashboard import render_forecasting_dashboard

        render_forecasting_dashboard(df, selected_company, forecast_periods, model_type, confidence_level)

    with tab3:
        from components.risk_analysis import render_risk_analysis

        render_risk_analysis(df, selected_company, overdraft_threshold, liquidity_target)

    with tab4:
        from components.scenario_analysis import render_scenario_analysis

        render_scenario_analysis(df, selected_company, forecast_periods)

else:
    # Welcome screen
    st.info("👈 Please upload your cash flow data file to get started")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 📊 Features")
        st.markdown("""
        - Multi-horizon forecasting
        - Component-wise predictions
        - Risk assessment
        - Interactive visualizations
        """)

    with col2:
        st.markdown("### 🎯 Benefits")
        st.markdown("""
        - Optimize liquidity
        - Reduce overdraft risk
        - Strategic planning
        - Data-driven decisions
        """)

    with col3:
        st.markdown("### 🚀 Quick Start")
        st.markdown("""
        1. Upload your data file
        2. Select company & settings
        3. View forecasts & insights
        4. Export reports
        """)

    st.markdown("---")
    st.markdown("### 📋 Data Format Requirements")
    st.code("""
Date	ticker	net cash flow-net cash flow	operating cash flow-net operating cash flow	...
14-05-2022	sh688235	-330656000	-1961086000	...
13-05-2022	sh688981	-15868735000	10413790000	...
    """, language="text")