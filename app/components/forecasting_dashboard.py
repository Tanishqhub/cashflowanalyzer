import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings

warnings.filterwarnings('ignore')

try:
    import xgboost as xgb

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


def create_features(df):
    """Create time-based features for ML models"""
    df = df.copy()
    df['month'] = df['Date'].dt.month
    df['quarter'] = df['Date'].dt.quarter
    df['year'] = df['Date'].dt.year
    df['day_of_year'] = df['Date'].dt.dayofyear

    # Lag features
    for lag in [1, 2, 3]:
        df[f'net_cashflow_lag_{lag}'] = df['net cash flow-net cash flow'].shift(lag)
        df[f'operating_cashflow_lag_{lag}'] = df['operating cash flow-net operating cash flow'].shift(lag)

    # Rolling features
    for window in [2, 3]:
        df[f'net_cashflow_rolling_mean_{window}'] = df['net cash flow-net cash flow'].rolling(window).mean()
        df[f'net_cashflow_rolling_std_{window}'] = df['net cash flow-net cash flow'].rolling(window).std()

    return df


def train_forecast_model(data, model_type='XGBoost'):
    """Train ML model for forecasting"""
    df = create_features(data)
    df = df.dropna()

    if len(df) < 5:
        return None, None, None

    feature_cols = [col for col in df.columns if col not in [
        'Date', 'ticker', 'net cash flow-net cash flow',
        'operating cash flow-net operating cash flow',
        'investment cash flow-net investment cash flow',
        'Cash flow from financing-net cash flow',
        'net cash flow growth', 'operating cash flow-cash flow ratio',
        'investment cash flow-cash flow ratio', 'Cash flow from financing-cash flow ratio'
    ]]

    X = df[feature_cols]
    y = df['net cash flow-net cash flow']

    if len(X) < 5:
        return None, None, None

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    if model_type == 'XGBoost' and XGBOOST_AVAILABLE:
        model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
    elif model_type == 'Random Forest':
        model = RandomForestRegressor(n_estimators=100, random_state=42)
    elif model_type == 'Gradient Boosting':
        model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
    else:
        model = RandomForestRegressor(n_estimators=100, random_state=42)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        'MAE': mean_absolute_error(y_test, predictions),
        'RMSE': np.sqrt(mean_squared_error(y_test, predictions)),
        'R2': r2_score(y_test, predictions)
    }

    return model, feature_cols, metrics


def generate_forecast(model, data, feature_cols, periods=3):
    """Generate future forecasts"""
    df = create_features(data)
    df = df.dropna()

    if len(df) == 0:
        return None

    last_date = df['Date'].max()
    last_row = df.iloc[-1]

    forecasts = []

    for i in range(1, periods + 1):
        future_date = last_date + pd.DateOffset(months=i)

        future_features = {
            'month': future_date.month,
            'quarter': future_date.quarter,
            'year': future_date.year,
            'day_of_year': future_date.dayofyear
        }

        for lag in [1, 2, 3]:
            if f'net_cashflow_lag_{lag}' in feature_cols:
                if lag == 1:
                    future_features[f'net_cashflow_lag_{lag}'] = forecasts[-1]['net_cashflow'] if forecasts else \
                    last_row['net cash flow-net cash flow']
                elif lag == 2:
                    future_features[f'net_cashflow_lag_{lag}'] = forecasts[-2]['net_cashflow'] if len(
                        forecasts) >= 2 else last_row[f'net_cashflow_lag_1']
                elif lag == 3:
                    future_features[f'net_cashflow_lag_{lag}'] = forecasts[-3]['net_cashflow'] if len(
                        forecasts) >= 3 else last_row[f'net_cashflow_lag_2']

            if f'operating_cashflow_lag_{lag}' in feature_cols:
                future_features[f'operating_cashflow_lag_{lag}'] = last_row[f'operating_cashflow_lag_{lag}']

        for window in [2, 3]:
            if f'net_cashflow_rolling_mean_{window}' in feature_cols:
                future_features[f'net_cashflow_rolling_mean_{window}'] = last_row[f'net_cashflow_rolling_mean_{window}']
            if f'net_cashflow_rolling_std_{window}' in feature_cols:
                future_features[f'net_cashflow_rolling_std_{window}'] = last_row[f'net_cashflow_rolling_std_{window}']

        X_future = pd.DataFrame([future_features])
        X_future = X_future[feature_cols]

        prediction = model.predict(X_future)[0]

        forecasts.append({
            'date': future_date,
            'net_cashflow': prediction,
            'lower_bound': prediction * 0.85,
            'upper_bound': prediction * 1.15
        })

    return pd.DataFrame(forecasts)


def render_forecasting_dashboard(df, selected_company, forecast_periods, model_type, confidence_level):
    """Render the forecasting dashboard component"""
    st.header("🔮 Cash Flow Forecasting")

    company_data = df[df['ticker'] == selected_company].copy()

    if len(company_data) < 5:
        st.warning("⚠️ Insufficient data for forecasting. Need at least 5 data points.")
        return

    # Train model button
    col1, col2, col3 = st.columns([1, 1, 2])

    with col1:
        if st.button("🚀 Generate Forecast", type="primary"):
            with st.spinner("Training model and generating forecasts..."):
                model, feature_cols, metrics = train_forecast_model(company_data, model_type)

                if model is None:
                    st.error("Failed to train model. Please check your data.")
                    return

                forecast_df = generate_forecast(model, company_data, feature_cols, forecast_periods)

                st.session_state.forecast_model = model
                st.session_state.forecast_features = feature_cols
                st.session_state.forecast_results = forecast_df
                st.session_state.forecast_metrics = metrics
                st.success("✅ Forecast generated successfully!")

    with col2:
        export_format = st.selectbox("Export Format", ["CSV", "Excel", "JSON"])

    with col3:
        if 'forecast_results' in st.session_state:
            if st.button("📥 Export Forecast"):
                forecast_data = st.session_state.forecast_results
                if export_format == "CSV":
                    csv = forecast_data.to_csv(index=False)
                    st.download_button(
                        "Download CSV",
                        csv,
                        "forecast.csv",
                        "text/csv"
                    )

    st.markdown("---")

    # Display forecast results if available
    if 'forecast_results' in st.session_state and st.session_state.forecast_results is not None:
        forecast_df = st.session_state.forecast_results
        metrics = st.session_state.forecast_metrics

        # Model performance metrics
        st.subheader("📈 Model Performance")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Mean Absolute Error",
                f"${metrics['MAE']:,.0f}",
                help="Average absolute difference between predictions and actual values"
            )

        with col2:
            st.metric(
                "Root Mean Squared Error",
                f"${metrics['RMSE']:,.0f}",
                help="Standard deviation of prediction errors"
            )

        with col3:
            st.metric(
                "R² Score",
                f"{metrics['R2']:.3f}",
                help="Proportion of variance explained by the model"
            )

        st.markdown("---")

        # Forecast visualization
        st.subheader("📊 Forecast Visualization")

        fig = go.Figure()

        # Historical data
        fig.add_trace(go.Scatter(
            x=company_data['Date'],
            y=company_data['net cash flow-net cash flow'],
            mode='lines+markers',
            name='Historical',
            line=dict(color='#1f77b4', width=3),
            marker=dict(size=8)
        ))

        # Forecast
        fig.add_trace(go.Scatter(
            x=forecast_df['date'],
            y=forecast_df['net_cashflow'],
            mode='lines+markers',
            name='Forecast',
            line=dict(color='#ff7f0e', width=3, dash='dash'),
            marker=dict(size=10, symbol='diamond')
        ))

        # Confidence interval
        fig.add_trace(go.Scatter(
            x=forecast_df['date'],
            y=forecast_df['upper_bound'],
            mode='lines',
            name=f'{confidence_level}% Upper Bound',
            line=dict(width=0),
            showlegend=False
        ))

        fig.add_trace(go.Scatter(
            x=forecast_df['date'],
            y=forecast_df['lower_bound'],
            mode='lines',
            name=f'{confidence_level}% Confidence Interval',
            line=dict(width=0),
            fillcolor='rgba(255, 127, 14, 0.2)',
            fill='tonexty'
        ))

        fig.add_hline(y=0, line_dash="dash", line_color="red", opacity=0.5)

        fig.update_layout(
            height=500,
            hovermode='x unified',
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis_title="Date",
            yaxis_title="Net Cash Flow ($)",
            margin=dict(l=0, r=0, t=30, b=0)
        )

        st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")

        # Forecast table
        st.subheader("📋 Detailed Forecast")

        forecast_display = forecast_df.copy()
        forecast_display['date'] = forecast_display['date'].dt.strftime('%Y-%m-%d')
        forecast_display.columns = ['Date', 'Predicted Cash Flow', 'Lower Bound', 'Upper Bound']

        for col in ['Predicted Cash Flow', 'Lower Bound', 'Upper Bound']:
            forecast_display[col] = forecast_display[col].apply(lambda x: f"${x:,.0f}")

        st.dataframe(forecast_display, use_container_width=True, hide_index=True)

        # Key insights
        st.subheader("💡 Key Insights")

        negative_months = forecast_df[forecast_df['net_cashflow'] < 0]

        if len(negative_months) > 0:
            st.markdown(f"""
            <div class="warning-box">
                <strong>⚠️ Overdraft Risk Detected</strong><br>
                Negative cash flow predicted for <strong>{len(negative_months)} month(s)</strong>:
                <ul>
                    {''.join([f"<li>{row['date'].strftime('%B %Y')}: ${row['net_cashflow']:,.0f}</li>" for _, row in negative_months.iterrows()])}
                </ul>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="success-box">
                <strong>✅ Positive Outlook</strong><br>
                All forecasted periods show positive cash flow.
            </div>
            """, unsafe_allow_html=True)

        avg_forecast = forecast_df['net_cashflow'].mean()
        st.info(f"📊 **Average Forecasted Cash Flow:** ${avg_forecast:,.0f}")

    else:
        st.info("👆 Click 'Generate Forecast' to see predictions")

        # Show sample visualization with historical data only
        st.subheader("📊 Historical Cash Flow")

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=company_data['Date'],
            y=company_data['net cash flow-net cash flow'],
            mode='lines+markers',
            name='Historical',
            line=dict(color='#1f77b4', width=3),
            marker=dict(size=8)
        ))

        fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)

        fig.update_layout(
            height=400,
            hovermode='x unified',
            xaxis_title="Date",
            yaxis_title="Net Cash Flow ($)",
            margin=dict(l=0, r=0, t=30, b=0)
        )

        st.plotly_chart(fig, use_container_width=True)