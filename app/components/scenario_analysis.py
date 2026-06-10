import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta


def generate_scenario(base_data, scenario_type, forecast_periods):
    """Generate different scenario forecasts"""
    last_value = base_data['net cash flow-net cash flow'].iloc[-1]
    mean_value = base_data['net cash flow-net cash flow'].mean()
    std_value = base_data['net cash flow-net cash flow'].std()

    dates = [base_data['Date'].max() + pd.DateOffset(months=i) for i in range(1, forecast_periods + 1)]

    if scenario_type == 'Base Case':
        # Use historical average with slight growth
        values = [mean_value * (1 + 0.02 * i) for i in range(forecast_periods)]

    elif scenario_type == 'Optimistic':
        # 20% improvement with upward trend
        values = [mean_value * 1.2 * (1 + 0.05 * i) for i in range(forecast_periods)]

    elif scenario_type == 'Pessimistic':
        # 20% decline with downward trend
        values = [mean_value * 0.8 * (1 - 0.03 * i) for i in range(forecast_periods)]

    elif scenario_type == 'High Volatility':
        # Random fluctuations with higher standard deviation
        values = [mean_value + np.random.normal(0, std_value * 1.5) for _ in range(forecast_periods)]

    elif scenario_type == 'Recovery':
        # Gradual improvement from negative to positive
        start_value = min(last_value, mean_value * 0.5)
        values = [start_value + (mean_value - start_value) * (i / forecast_periods) for i in range(forecast_periods)]

    elif scenario_type == 'Stress Test':
        # Worst case scenario - sustained negative
        values = [mean_value * 0.5 * (1 - 0.1 * i) for i in range(forecast_periods)]

    return pd.DataFrame({
        'date': dates,
        'value': values
    })


def render_scenario_analysis(df, selected_company, forecast_periods):
    """Render the scenario analysis component"""
    st.header("🎯 Scenario Planning & What-If Analysis")

    company_data = df[df['ticker'] == selected_company].copy()

    if len(company_data) < 3:
        st.warning("⚠️ Insufficient data for scenario analysis. Need at least 3 data points.")
        return

    # Scenario Selection
    st.subheader("📋 Select Scenarios to Compare")

    col1, col2, col3 = st.columns(3)

    with col1:
        scenario1 = st.selectbox(
            "Scenario 1",
            ['Base Case', 'Optimistic', 'Pessimistic', 'High Volatility', 'Recovery', 'Stress Test'],
            index=0
        )

    with col2:
        scenario2 = st.selectbox(
            "Scenario 2",
            ['Base Case', 'Optimistic', 'Pessimistic', 'High Volatility', 'Recovery', 'Stress Test'],
            index=1
        )

    with col3:
        scenario3 = st.selectbox(
            "Scenario 3",
            ['Base Case', 'Optimistic', 'Pessimistic', 'High Volatility', 'Recovery', 'Stress Test'],
            index=2
        )

    st.markdown("---")

    # Custom Scenario Builder
    with st.expander("🛠️ Custom Scenario Builder"):
        st.markdown("### Build Your Own Scenario")

        col1, col2 = st.columns(2)

        with col1:
            custom_growth_rate = st.slider(
                "Monthly Growth Rate (%)",
                min_value=-20.0,
                max_value=20.0,
                value=0.0,
                step=0.5,
                help="Expected monthly growth/decline in cash flow"
            )

            operating_cf_change = st.slider(
                "Operating CF Adjustment (%)",
                min_value=-50.0,
                max_value=50.0,
                value=0.0,
                step=5.0,
                help="Expected change in operating cash flow"
            )

        with col2:
            investment_cf_change = st.slider(
                "Investment CF Adjustment (%)",
                min_value=-50.0,
                max_value=50.0,
                value=0.0,
                step=5.0,
                help="Expected change in investment cash flow"
            )

            financing_cf_change = st.slider(
                "Financing CF Adjustment (%)",
                min_value=-50.0,
                max_value=50.0,
                value=0.0,
                step=5.0,
                help="Expected change in financing cash flow"
            )

        if st.button("📊 Generate Custom Scenario"):
            st.session_state.custom_scenario_params = {
                'growth_rate': custom_growth_rate,
                'operating': operating_cf_change,
                'investment': investment_cf_change,
                'financing': financing_cf_change
            }
            st.success("✅ Custom scenario generated!")

    st.markdown("---")

    # Generate scenarios
    scenario_data = {}
    scenario_data[scenario1] = generate_scenario(company_data, scenario1, forecast_periods)
    scenario_data[scenario2] = generate_scenario(company_data, scenario2, forecast_periods)
    scenario_data[scenario3] = generate_scenario(company_data, scenario3, forecast_periods)

    # Scenario Comparison Chart
    st.subheader("📊 Scenario Comparison")

    fig = go.Figure()

    # Historical data
    fig.add_trace(go.Scatter(
        x=company_data['Date'],
        y=company_data['net cash flow-net cash flow'],
        mode='lines+markers',
        name='Historical',
        line=dict(color='#1f77b4', width=3),
        marker=dict(size=6)
    ))

    # Scenario lines
    colors = ['#ff7f0e', '#2ca02c', '#d62728']
    dash_styles = ['dash', 'dot', 'dashdot']

    for idx, (scenario_name, scenario_df) in enumerate(scenario_data.items()):
        fig.add_trace(go.Scatter(
            x=scenario_df['date'],
            y=scenario_df['value'],
            mode='lines+markers',
            name=scenario_name,
            line=dict(color=colors[idx], width=2, dash=dash_styles[idx]),
            marker=dict(size=8, symbol='diamond')
        ))

    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)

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

    # Scenario Statistics
    st.subheader("📈 Scenario Statistics")

    stats_data = []

    for scenario_name, scenario_df in scenario_data.items():
        stats_data.append({
            'Scenario': scenario_name,
            'Average CF': scenario_df['value'].mean(),
            'Min CF': scenario_df['value'].min(),
            'Max CF': scenario_df['value'].max(),
            'Std Dev': scenario_df['value'].std(),
            'Final Period CF': scenario_df['value'].iloc[-1],
            'Negative Periods': (scenario_df['value'] < 0).sum()
        })

    stats_df = pd.DataFrame(stats_data)

    # Format currency columns
    for col in ['Average CF', 'Min CF', 'Max CF', 'Std Dev', 'Final Period CF']:
        stats_df[col] = stats_df[col].apply(lambda x: f"${x:,.0f}")

    st.dataframe(stats_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # Probability Analysis
    st.subheader("🎲 Probability Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Scenario Likelihood Assessment")

        # Create probability distribution
        scenario_probs = pd.DataFrame({
            'Scenario': list(scenario_data.keys()),
            'Assigned Probability': [40, 35, 25]  # Default probabilities
        })

        st.markdown("**Adjust scenario probabilities:**")

        probs = []
        for scenario_name in scenario_data.keys():
            prob = st.slider(
                f"{scenario_name} Probability (%)",
                min_value=0,
                max_value=100,
                value=scenario_probs[scenario_probs['Scenario'] == scenario_name]['Assigned Probability'].values[0],
                step=5,
                key=f"prob_{scenario_name}"
            )
            probs.append(prob)

        total_prob = sum(probs)
        if total_prob != 100:
            st.warning(f"⚠️ Total probability is {total_prob}%. Should equal 100%.")
        else:
            st.success("✅ Probabilities sum to 100%")

    with col2:
        st.markdown("### Expected Value Calculation")

        # Calculate expected value
        expected_values = []
        for idx, (scenario_name, scenario_df) in enumerate(scenario_data.items()):
            ev = scenario_df['value'].mean() * (probs[idx] / 100)
            expected_values.append(ev)

        total_expected = sum(expected_values)

        st.metric(
            "Weighted Expected Cash Flow",
            f"${total_expected:,.0f}",
            help="Probability-weighted average across all scenarios"
        )

        # Show breakdown
        ev_breakdown = pd.DataFrame({
            'Scenario': list(scenario_data.keys()),
            'Probability': [f"{p}%" for p in probs],
            'Avg CF': [scenario_data[s]['value'].mean() for s in scenario_data.keys()],
            'Contribution': expected_values
        })

        for col in ['Avg CF', 'Contribution']:
            ev_breakdown[col] = ev_breakdown[col].apply(lambda x: f"${x:,.0f}")

        st.dataframe(ev_breakdown, use_container_width=True, hide_index=True)

    st.markdown("---")

    # Sensitivity Analysis
    st.subheader("🔍 Sensitivity Analysis")

    st.markdown("### Impact of Key Variables on Cash Flow")

    # Define variables and their impact ranges
    variables = {
        'Operating Efficiency': np.linspace(-20, 20, 9),
        'Revenue Growth': np.linspace(-15, 15, 9),
        'Cost Reduction': np.linspace(-10, 10, 9),
        'Collection Period': np.linspace(-30, 30, 9)
    }

    selected_variable = st.selectbox(
        "Select Variable to Analyze",
        list(variables.keys())
    )

    base_cf = company_data['net cash flow-net cash flow'].mean()
    changes = variables[selected_variable]

    # Calculate impact
    if selected_variable == 'Collection Period':
        # Negative collection period change is good
        impact_values = [base_cf * (1 - change / 100) for change in changes]
    else:
        # Positive change is good
        impact_values = [base_cf * (1 + change / 100) for change in changes]

    # Create tornado chart
    fig_sensitivity = go.Figure()

    fig_sensitivity.add_trace(go.Bar(
        x=impact_values,
        y=[f"{change:+.0f}%" for change in changes],
        orientation='h',
        marker=dict(
            color=impact_values,
            colorscale='RdYlGn',
            showscale=True,
            colorbar=dict(title="Cash Flow ($)")
        )
    ))

    fig_sensitivity.add_vline(x=base_cf, line_dash="dash", line_color="black", annotation_text="Base Case")

    fig_sensitivity.update_layout(
        title=f"Sensitivity to {selected_variable}",
        xaxis_title="Projected Net Cash Flow ($)",
        yaxis_title="Change in Variable",
        height=400,
        margin=dict(l=0, r=0, t=50, b=0)
    )

    st.plotly_chart(fig_sensitivity, use_container_width=True)

    st.markdown("---")

    # Action Items
    st.subheader("✅ Recommended Actions by Scenario")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"#### {scenario1}")
        if scenario1 == 'Optimistic':
            st.success("""
            - 💰 Consider strategic investments
            - 📈 Expand operations
            - 💎 Optimize excess cash
            - 🎯 Pursue growth opportunities
            """)
        elif scenario1 == 'Pessimistic':
            st.error("""
            - ✂️ Reduce discretionary spending
            - 💼 Preserve cash reserves
            - 🏦 Secure credit lines
            - 📊 Monitor daily cash position
            """)
        else:
            st.info("""
            - 📋 Maintain current strategy
            - 👀 Monitor key metrics
            - 🔄 Regular reviews
            - ⚡ Stay flexible
            """)

    with col2:
        st.markdown(f"#### {scenario2}")
        if scenario2 == 'Optimistic':
            st.success("""
            - 💰 Consider strategic investments
            - 📈 Expand operations
            - 💎 Optimize excess cash
            - 🎯 Pursue growth opportunities
            """)
        elif scenario2 == 'Pessimistic':
            st.error("""
            - ✂️ Reduce discretionary spending
            - 💼 Preserve cash reserves
            - 🏦 Secure credit lines
            - 📊 Monitor daily cash position
            """)
        else:
            st.info("""
            - 📋 Maintain current strategy
            - 👀 Monitor key metrics
            - 🔄 Regular reviews
            - ⚡ Stay flexible
            """)

    with col3:
        st.markdown(f"#### {scenario3}")
        if scenario3 == 'Optimistic':
            st.success("""
            - 💰 Consider strategic investments
            - 📈 Expand operations
            - 💎 Optimize excess cash
            - 🎯 Pursue growth opportunities
            """)
        elif scenario3 == 'Pessimistic':
            st.error("""
            - ✂️ Reduce discretionary spending
            - 💼 Preserve cash reserves
            - 🏦 Secure credit lines
            - 📊 Monitor daily cash position
            """)
        else:
            st.info("""
            - 📋 Maintain current strategy
            - 👀 Monitor key metrics
            - 🔄 Regular reviews
            - ⚡ Stay flexible
            """)

    st.markdown("---")

    # Export Scenarios
    st.subheader("📥 Export Scenario Analysis")

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("Export Scenarios (CSV)"):
            # Combine all scenarios
            export_data = pd.DataFrame()
            export_data['Date'] = scenario_data[scenario1]['date']

            for scenario_name, scenario_df in scenario_data.items():
                export_data[scenario_name] = scenario_df['value']

            csv = export_data.to_csv(index=False)
            st.download_button(
                "Download CSV",
                csv,
                "scenario_analysis.csv",
                "text/csv"
            )

    with col2:
        if st.button("Export Summary Report"):
            st.info("Summary report generation feature - coming soon!")

    with col3:
        if st.button("Share Analysis"):
            st.info("Share functionality - coming soon!")