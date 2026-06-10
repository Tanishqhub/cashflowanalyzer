import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta


def calculate_risk_metrics(data):
    """Calculate various risk metrics"""
    metrics = {}

    # Volatility (standard deviation of net cash flow)
    metrics['volatility'] = data['net cash flow-net cash flow'].std()

    # Cash flow at risk (5th percentile)
    metrics['cash_flow_at_risk'] = data['net cash flow-net cash flow'].quantile(0.05)

    # Probability of negative cash flow
    negative_count = (data['net cash flow-net cash flow'] < 0).sum()
    metrics['prob_negative'] = (negative_count / len(data)) * 100

    # Average positive and negative flows
    positive_flows = data[data['net cash flow-net cash flow'] > 0]['net cash flow-net cash flow']
    negative_flows = data[data['net cash flow-net cash flow'] < 0]['net cash flow-net cash flow']

    metrics['avg_positive_flow'] = positive_flows.mean() if len(positive_flows) > 0 else 0
    metrics['avg_negative_flow'] = negative_flows.mean() if len(negative_flows) > 0 else 0

    # Consecutive negative months
    metrics['max_consecutive_negative'] = calculate_max_consecutive_negative(data)

    # Liquidity coverage ratio (operating CF / abs(investment CF))
    avg_operating = data['operating cash flow-net operating cash flow'].mean()
    avg_investment = abs(data['investment cash flow-net investment cash flow'].mean())
    metrics['liquidity_coverage_ratio'] = avg_operating / avg_investment if avg_investment != 0 else 0

    return metrics


def calculate_max_consecutive_negative(data):
    """Calculate maximum consecutive periods of negative cash flow"""
    cash_flow = data['net cash flow-net cash flow'].values
    max_consecutive = 0
    current_consecutive = 0

    for cf in cash_flow:
        if cf < 0:
            current_consecutive += 1
            max_consecutive = max(max_consecutive, current_consecutive)
        else:
            current_consecutive = 0

    return max_consecutive


def calculate_risk_score(metrics, overdraft_threshold):
    """Calculate overall risk score (0-100, higher is riskier)"""
    score = 0

    # Probability of negative cash flow (0-30 points)
    score += min(metrics['prob_negative'], 30)

    # Volatility component (0-25 points)
    if metrics['volatility'] > 1000000:
        score += 25
    elif metrics['volatility'] > 500000:
        score += 15
    elif metrics['volatility'] > 100000:
        score += 10

    # Cash flow at risk (0-25 points)
    if metrics['cash_flow_at_risk'] < overdraft_threshold:
        score += 25
    elif metrics['cash_flow_at_risk'] < overdraft_threshold * 0.5:
        score += 15
    elif metrics['cash_flow_at_risk'] < 0:
        score += 10

    # Consecutive negative months (0-20 points)
    if metrics['max_consecutive_negative'] >= 3:
        score += 20
    elif metrics['max_consecutive_negative'] >= 2:
        score += 10
    elif metrics['max_consecutive_negative'] >= 1:
        score += 5

    return min(score, 100)


def get_risk_level(score):
    """Get risk level based on score"""
    if score >= 70:
        return "🔴 High Risk", "red"
    elif score >= 40:
        return "🟡 Medium Risk", "orange"
    else:
        return "🟢 Low Risk", "green"


def render_risk_analysis(df, selected_company, overdraft_threshold, liquidity_target):
    """Render the risk analysis component"""
    st.header("⚠️ Risk Analysis & Early Warning System")

    company_data = df[df['ticker'] == selected_company].copy()

    if len(company_data) < 3:
        st.warning("⚠️ Insufficient data for risk analysis. Need at least 3 data points.")
        return

    # Calculate risk metrics
    risk_metrics = calculate_risk_metrics(company_data)
    risk_score = calculate_risk_score(risk_metrics, overdraft_threshold)
    risk_level, risk_color = get_risk_level(risk_score)

    # Risk Score Display
    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("### Overall Risk Score")

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk_score,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': risk_level},
            gauge={
                'axis': {'range': [None, 100]},
                'bar': {'color': risk_color},
                'steps': [
                    {'range': [0, 40], 'color': "lightgreen"},
                    {'range': [40, 70], 'color': "lightyellow"},
                    {'range': [70, 100], 'color': "lightcoral"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 70
                }
            }
        ))

        fig_gauge.update_layout(
            height=300,
            margin=dict(l=20, r=20, t=50, b=20)
        )

        st.plotly_chart(fig_gauge, use_container_width=True)

    with col2:
        st.markdown("### Key Risk Indicators")

        col2a, col2b = st.columns(2)

        with col2a:
            st.metric(
                "Probability of Negative CF",
                f"{risk_metrics['prob_negative']:.1f}%",
                delta=None,
                help="Historical probability of negative cash flow"
            )

            st.metric(
                "Cash Flow at Risk (5%)",
                f"${risk_metrics['cash_flow_at_risk']:,.0f}",
                delta=None,
                help="5th percentile of cash flow distribution"
            )

            st.metric(
                "Max Consecutive Negative",
                f"{int(risk_metrics['max_consecutive_negative'])} months",
                delta=None,
                help="Maximum consecutive periods with negative cash flow"
            )

        with col2b:
            st.metric(
                "Cash Flow Volatility",
                f"${risk_metrics['volatility']:,.0f}",
                delta=None,
                help="Standard deviation of net cash flow"
            )

            st.metric(
                "Liquidity Coverage Ratio",
                f"{risk_metrics['liquidity_coverage_ratio']:.2f}",
                delta=None,
                help="Operating CF / Investment CF"
            )

            latest_cf = company_data['net cash flow-net cash flow'].iloc[-1]
            liquidity_gap = latest_cf - liquidity_target
            st.metric(
                "Liquidity Gap",
                f"${liquidity_gap:,.0f}",
                delta=f"Target: ${liquidity_target:,.0f}",
                help="Difference from liquidity target"
            )

    st.markdown("---")

    # Risk Breakdown
    st.subheader("📊 Risk Factor Breakdown")

    risk_factors = pd.DataFrame({
        'Risk Factor': [
            'Negative Cash Flow Probability',
            'Cash Flow Volatility',
            'Overdraft Exposure',
            'Consecutive Negative Periods'
        ],
        'Score': [
            min(risk_metrics['prob_negative'], 30),
            25 if risk_metrics['volatility'] > 1000000 else (15 if risk_metrics['volatility'] > 500000 else 10),
            25 if risk_metrics['cash_flow_at_risk'] < overdraft_threshold else 10,
            20 if risk_metrics['max_consecutive_negative'] >= 3 else (
                10 if risk_metrics['max_consecutive_negative'] >= 2 else 5)
        ],
        'Max Score': [30, 25, 25, 20]
    })

    fig_breakdown = go.Figure()

    fig_breakdown.add_trace(go.Bar(
        y=risk_factors['Risk Factor'],
        x=risk_factors['Score'],
        name='Current Score',
        orientation='h',
        marker=dict(color='#ff7f0e')
    ))

    fig_breakdown.add_trace(go.Bar(
        y=risk_factors['Risk Factor'],
        x=risk_factors['Max Score'] - risk_factors['Score'],
        name='Remaining',
        orientation='h',
        marker=dict(color='#d3d3d3')
    ))

    fig_breakdown.update_layout(
        barmode='stack',
        height=300,
        xaxis_title="Risk Score",
        showlegend=True,
        margin=dict(l=0, r=0, t=30, b=0)
    )

    st.plotly_chart(fig_breakdown, use_container_width=True)

    st.markdown("---")

    # Cash Flow Distribution
    st.subheader("📈 Cash Flow Distribution Analysis")

    col1, col2 = st.columns(2)

    with col1:
        # Histogram
        fig_hist = go.Figure()

        fig_hist.add_trace(go.Histogram(
            x=company_data['net cash flow-net cash flow'],
            nbinsx=20,
            marker=dict(color='#1f77b4', line=dict(color='white', width=1))
        ))

        fig_hist.add_vline(
            x=overdraft_threshold,
            line_dash="dash",
            line_color="red",
            annotation_text="Overdraft Threshold"
        )

        fig_hist.add_vline(
            x=liquidity_target,
            line_dash="dash",
            line_color="green",
            annotation_text="Liquidity Target"
        )

        fig_hist.update_layout(
            title="Cash Flow Distribution",
            xaxis_title="Net Cash Flow ($)",
            yaxis_title="Frequency",
            height=350,
            margin=dict(l=0, r=0, t=50, b=0)
        )

        st.plotly_chart(fig_hist, use_container_width=True)

    with col2:
        # Box plot
        fig_box = go.Figure()

        fig_box.add_trace(go.Box(
            y=company_data['net cash flow-net cash flow'],
            name='Net Cash Flow',
            marker=dict(color='#2ca02c'),
            boxmean='sd'
        ))

        fig_box.add_hline(
            y=overdraft_threshold,
            line_dash="dash",
            line_color="red",
            annotation_text="Overdraft Threshold"
        )

        fig_box.update_layout(
            title="Cash Flow Box Plot",
            yaxis_title="Net Cash Flow ($)",
            height=350,
            showlegend=False,
            margin=dict(l=0, r=0, t=50, b=0)
        )

        st.plotly_chart(fig_box, use_container_width=True)

    st.markdown("---")

    # Early Warning Alerts
    st.subheader("🚨 Early Warning Alerts")

    alerts = []

    # Check for recent negative trend
    recent_data = company_data.tail(3)
    if len(recent_data) >= 3:
        if (recent_data['net cash flow-net cash flow'] < 0).sum() >= 2:
            alerts.append({
                'severity': 'high',
                'message': 'Multiple negative cash flows in recent periods detected',
                'recommendation': 'Review operational expenses and accelerate receivables collection'
            })

    # Check if latest cash flow is below threshold
    latest_cf = company_data['net cash flow-net cash flow'].iloc[-1]
    if latest_cf < overdraft_threshold:
        alerts.append({
            'severity': 'high',
            'message': f'Latest cash flow (${latest_cf:,.0f}) is below overdraft threshold',
            'recommendation': 'Consider emergency financing options or cost reduction measures'
        })
    elif latest_cf < liquidity_target:
        alerts.append({
            'severity': 'medium',
            'message': f'Latest cash flow (${latest_cf:,.0f}) is below liquidity target',
            'recommendation': 'Monitor closely and prepare contingency plans'
        })

    # Check volatility
    if risk_metrics['volatility'] > 1000000:
        alerts.append({
            'severity': 'medium',
            'message': f'High cash flow volatility detected (${risk_metrics["volatility"]:,.0f})',
            'recommendation': 'Implement cash flow smoothing strategies and increase reserves'
        })

    # Check liquidity coverage ratio
    if risk_metrics['liquidity_coverage_ratio'] < 1.0:
        alerts.append({
            'severity': 'medium',
            'message': f'Low liquidity coverage ratio ({risk_metrics["liquidity_coverage_ratio"]:.2f})',
            'recommendation': 'Operating cash flow may not cover investment needs'
        })

    if len(alerts) == 0:
        st.success("✅ No critical alerts at this time. Cash flow health is good.")
    else:
        for alert in alerts:
            if alert['severity'] == 'high':
                st.error(f"🔴 **HIGH PRIORITY:** {alert['message']}\n\n💡 *Recommendation:* {alert['recommendation']}")
            else:
                st.warning(
                    f"🟡 **MEDIUM PRIORITY:** {alert['message']}\n\n💡 *Recommendation:* {alert['recommendation']}")

    st.markdown("---")

    # Risk Mitigation Strategies
    with st.expander("📋 Risk Mitigation Strategies"):
        st.markdown("""
        ### Recommended Actions Based on Risk Level

        **For High Risk (Score > 70):**
        - 🏦 Secure credit lines or emergency financing immediately
        - 💰 Accelerate accounts receivable collection
        - ✂️ Implement immediate cost reduction measures
        - 📊 Daily cash position monitoring
        - 🤝 Negotiate extended payment terms with suppliers

        **For Medium Risk (Score 40-70):**
        - 📈 Weekly cash flow monitoring
        - 💼 Review and optimize working capital
        - 📉 Reduce discretionary spending
        - 🔄 Improve cash conversion cycle
        - 📞 Maintain open communication with lenders

        **For Low Risk (Score < 40):**
        - 📅 Monthly cash flow reviews
        - 💎 Optimize excess cash through investments
        - 🎯 Focus on strategic growth initiatives
        - 🔍 Continue monitoring key metrics
        - 📊 Maintain strong financial discipline
        """)