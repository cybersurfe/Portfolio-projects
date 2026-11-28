import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Page configuration
st.set_page_config(
    page_title="Loan Risk Analyzer",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
    <style>
    /* Main container styling */
    .main {
        background: linear-gradient(135deg, #f5f0fa 0%, #e8dff5 100%);
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #7f46c5 0%, #a78bca 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .main-title {
        color: white;
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0;
        text-align: center;
    }
    
    .subtitle {
        color: #f5f0fa;
        font-size: 1.1rem;
        text-align: center;
        margin-top: 0.5rem;
    }
    
    /* Card styling */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.08);
        margin-bottom: 1rem;
        border-left: 4px solid #a78bca;
    }
    
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #7f46c5;
        margin: 0.5rem 0;
    }
    
    .metric-label {
        color: #7d6b94;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        font-weight: 600;
    }
    
    /* Status indicators */
    .status-compliant {
        background: #dcfce7;
        color: #166534;
        padding: 0.5rem 1rem;
        border-radius: 6px;
        display: inline-block;
        font-weight: 600;
        border-left: 3px solid #16a34a;
    }
    
    .status-warning {
        background: #fef3c7;
        color: #92400e;
        padding: 0.5rem 1rem;
        border-radius: 6px;
        display: inline-block;
        font-weight: 600;
        border-left: 3px solid #f59e0b;
    }
    
    .status-danger {
        background: #fee2e2;
        color: #991b1b;
        padding: 0.5rem 1rem;
        border-radius: 6px;
        display: inline-block;
        font-weight: 600;
        border-left: 3px solid #dc2626;
    }
    
    /* Risk score styling */
    .risk-container {
        background: white;
        padding: 2rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        text-align: center;
        margin: 2rem 0;
    }
    
    .risk-score {
        font-size: 4rem;
        font-weight: 800;
        margin: 1rem 0;
    }
    
    .risk-low { color: #16a34a; }
    .risk-moderate { color: #f59e0b; }
    .risk-high { color: #dc2626; }
    
    /* Factor list styling */
    .factor-item {
        background: #f5f0fa;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 6px;
        border-left: 3px solid #a78bca;
    }
    
    .factor-label {
        font-weight: 600;
        color: #4a4a4a;
    }
    
    .factor-value {
        color: #7d6b94;
        float: right;
    }
    
    /* Button styling */
    .stDownloadButton button {
        background: linear-gradient(135deg, #7f46c5 0%, #a78bca 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        font-weight: 600;
        border-radius: 6px;
        width: 100%;
    }
    
    .stDownloadButton button:hover {
        background: linear-gradient(135deg, #a78bca 0%, #7f46c5 100%);
    }
    
    /* Input section */
    .input-section {
        background: white;
        padding: 1.5rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.08);
        margin-bottom: 1rem;
    }
    
    /* Section headers */
    h2 {
        color: #7d6b94;
        font-weight: 700;
        border-bottom: 2px solid #a78bca;
        padding-bottom: 0.5rem;
        margin-top: 2rem;
    }
    
    h3 {
        color: #4a4a4a;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    model = joblib.load(Path(__file__).parent / "models" / "risk_model_rf.pkl")
    return model

model = load_model()

st.markdown("""
    <div class="main-header">
        <h1 class="main-title">Loan Affordability & Risk Analysis</h1>
        <p class="subtitle">South African National Credit Act Compliance Assessment</p>
    </div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Application Parameters")
    st.markdown("---")
    
    st.markdown("#### Financial Information")
    monthly_income = st.slider("Monthly Income (ZAR)", min_value=5000, max_value=200000, value=20000, step=500)
    monthly_expense = st.slider("Monthly Expenses (ZAR)", min_value=0, max_value=150000, value=6000, step=500)
    credit_score = st.slider("Credit Score", min_value=400, max_value=850, value=810, step=10)
    
    st.markdown("#### Loan Details")
    loan_amount = st.slider("Loan Amount (ZAR)", min_value=50000, max_value=5000000, value=500000, step=1000)
    interest_rate = st.slider("Interest Rate (%)", min_value=5.0, max_value=20.0, value=5.0, step=0.5)
    loan_term_years = st.slider("Loan Term (Years)", min_value=1, max_value=20, value=8, step=1)

def calculate_monthly_repayment(principal, annual_rate, years):
    monthly_rate = annual_rate / 100 / 12
    num_payments = years * 12
    if monthly_rate == 0:
        return principal / num_payments
    return principal * (monthly_rate * (1 + monthly_rate)**num_payments) / ((1 + monthly_rate)**num_payments - 1)

monthly_payment = calculate_monthly_repayment(loan_amount, interest_rate, loan_term_years)

disposable_income = monthly_income - monthly_expense
debt_service_ratio = monthly_payment / monthly_income
dti_ratio = (monthly_expense + monthly_payment) / monthly_income
payment_to_income = monthly_payment / monthly_income
expense_coverage = disposable_income - monthly_payment

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Monthly Repayment</div>
            <div class="metric-value">R {monthly_payment:,.2f}</div>
        </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Debt Service Ratio</div>
            <div class="metric-value">{debt_service_ratio:.1%}</div>
        </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Disposable Income</div>
            <div class="metric-value">R {disposable_income:,.2f}</div>
        </div>
    """, unsafe_allow_html=True)

st.markdown("## Affordability Assessment")

col1, col2 = st.columns(2)

with col1:
    nca_compliant = debt_service_ratio <= 0.75
    status_class = "status-compliant" if nca_compliant else "status-danger"
    status_text = "NCA Compliant (DTI ≤ 75%)" if nca_compliant else "Exceeds NCA Limit (DTI > 75%)"
    st.markdown(f'<div class="{status_class}">✓ {status_text}</div>', unsafe_allow_html=True)

with col2:
    if expense_coverage >= 2000:
        st.markdown(f'<div class="status-compliant">✓ Sufficient Buffer: R {expense_coverage:,.0f}</div>', unsafe_allow_html=True)
    elif expense_coverage >= 0:
        st.markdown(f'<div class="status-warning">⚠ Limited Buffer: R {expense_coverage:,.0f}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="status-danger">✕ Insufficient Income: R {expense_coverage:,.0f}</div>', unsafe_allow_html=True)

feature_names = model.feature_names_in_ if hasattr(model, 'feature_names_in_') else [
    "monthly_income", "loan_amount", "interest_rate", "loan_term_years", 
    "monthly_expense", "credit_score", "dti_ratio", "payment_to_income", "disposable_income"
]

X_input = pd.DataFrame([[
    monthly_income, loan_amount, interest_rate, loan_term_years,
    monthly_expense, credit_score, dti_ratio, payment_to_income, disposable_income
]], columns=feature_names)

risk_prob = model.predict_proba(X_input)[0][1]
risk_label = model.predict(X_input)[0]

def smooth_probability(prob):
    """Prevent jarring 0% or 100% displays"""
    if prob > 0.95:
        return 0.85 + (prob - 0.95) * 1.0
    elif prob < 0.05:
        return 0.10 + prob * 1.0
    return prob

risk_prob_display = smooth_probability(risk_prob)

st.markdown("## Risk Assessment")

if risk_label == 1 or risk_prob_display > 0.7:
    risk_class = "risk-high"
    risk_text = "HIGH RISK"
    recommendation = "The assessment indicates significant default risk. Consider reducing the loan amount, extending the term, or improving your credit profile before proceeding."
elif risk_prob_display > 0.4:
    risk_class = "risk-moderate"
    risk_text = "MODERATE RISK"
    recommendation = "The loan presents moderate risk. Proceed with careful consideration. A shorter loan term or higher down payment may improve your position."
else:
    risk_class = "risk-low"
    risk_text = "LOW RISK"
    recommendation = "The assessment indicates favorable conditions. The loan appears affordable based on your current financial position."

st.markdown(f"""
    <div class="risk-container">
        <h3>Risk Classification</h3>
        <div class="risk-score {risk_class}">{risk_prob_display:.1%}</div>
        <div style="font-size: 1.5rem; font-weight: 600; color: #7d6b94;">{risk_text}</div>
        <p style="margin-top: 1rem; color: #4a4a4a;">{recommendation}</p>
    </div>
""", unsafe_allow_html=True)

with st.expander("Probability Details"):
    st.write(f"**Raw model probability**: {risk_prob:.1%}")
    st.write(f"**Display probability**: {risk_prob_display:.1%}")
    st.write("*(Smoothed to prevent extreme 0% or 100% displays)*")

st.markdown("## Contributing Factors")

col1, col2 = st.columns(2)

with col1:
    credit_status = "Excellent" if credit_score >= 740 else "Good" if credit_score >= 670 else "Fair" if credit_score >= 580 else "Poor"
    st.markdown(f"""
        <div class="factor-item">
            <span class="factor-label">Credit Score</span>
            <span class="factor-value">{credit_score} ({credit_status})</span>
        </div>
        <div class="factor-item">
            <span class="factor-label">Debt-to-Income Ratio</span>
            <span class="factor-value">{debt_service_ratio:.2%}</span>
        </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
        <div class="factor-item">
            <span class="factor-label">Payment-to-Income Ratio</span>
            <span class="factor-value">{payment_to_income:.2%}</span>
        </div>
        <div class="factor-item">
            <span class="factor-label">Monthly Buffer</span>
            <span class="factor-value">R {expense_coverage:,.0f}</span>
        </div>
    """, unsafe_allow_html=True)

st.markdown("## Financial Analysis")

col1, col2 = st.columns([1, 1])

with col1:
    income_breakdown = {
        'Category': ['Monthly Expenses', 'Loan Payment', 'Remaining Buffer'],
        'Amount': [monthly_expense, monthly_payment, max(0, expense_coverage)]
    }
    if expense_coverage < 0:
        income_breakdown['Category'] = ['Monthly Expenses', 'Loan Payment', 'Shortfall']
        income_breakdown['Amount'] = [monthly_expense, monthly_payment, abs(expense_coverage)]
    
    df_income = pd.DataFrame(income_breakdown)
    
    fig_income = go.Figure(data=[go.Pie(
        labels=df_income['Category'],
        values=df_income['Amount'],
        hole=0.4,
        marker=dict(colors=['#c8b6e2', '#7f46c5', '#16a34a' if expense_coverage >= 0 else '#dc2626']),
        textinfo='label+percent',
        textfont=dict(size=14)
    )])
    
    fig_income.update_layout(
        title=dict(text=f"Monthly Income Allocation (R {monthly_income:,.0f})", font=dict(size=18, color='#7d6b94')),
        height=400,
        showlegend=True,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    
    st.plotly_chart(fig_income, use_container_width=True)

with col2:
    total_paid = monthly_payment * loan_term_years * 12
    total_interest = total_paid - loan_amount
    

    st.markdown(f"""
        <div style="text-align: center; margin-top: 2rem; margin-bottom: 1.5rem;">
            <div style="color: #7d6b94; font-size: 0.9rem; text-transform: uppercase; letter-spacing: 0.5px; font-weight: 600;">Principal Amount</div>
            <div style="color: #7f46c5; font-size: 2rem; font-weight: 700; margin-top: 0.5rem;">R {loan_amount:,.0f}</div>
        </div>
        
        <div style="text-align: center; margin-bottom: 1.5rem;">
            <div style="color: #7d6b94; font-size: 0.9rem; text-transform: uppercase; letter-spacing: 0.5px; font-weight: 600;">Total Interest</div>
            <div style="color: #a78bca; font-size: 2rem; font-weight: 700; margin-top: 0.5rem;">R {total_interest:,.0f}</div>
        </div>
        
        <div style="text-align: center;">
            <div style="color: #7d6b94; font-size: 0.9rem; text-transform: uppercase; letter-spacing: 0.5px; font-weight: 600;">Total Repayment</div>
            <div style="color: #a78bca; font-size: 2rem; font-weight: 700; margin-top: 0.5rem;">R {total_paid:,.0f}</div>
        </div>
        
        </div>
    """, unsafe_allow_html=True)

st.markdown("## Generate Report")

report = f"""LOAN AFFORDABILITY ASSESSMENT REPORT
{'='*60}

APPLICANT FINANCIAL PROFILE
Monthly Income:                 R {monthly_income:>15,.2f}
Monthly Expenses:               R {monthly_expense:>15,.2f}
Disposable Income:              R {disposable_income:>15,.2f}
Credit Score:                   {credit_score:>19}

LOAN SPECIFICATION
Requested Amount:               R {loan_amount:>15,.2f}
Interest Rate:                  {interest_rate:>18.2f}%
Loan Term:                      {loan_term_years:>15} years
Estimated Monthly Payment:      R {monthly_payment:>15,.2f}

AFFORDABILITY METRICS
Debt Service Ratio:             {debt_service_ratio:>18.2%}
Payment-to-Income Ratio:        {payment_to_income:>18.2%}
Remaining Monthly Buffer:       R {expense_coverage:>15,.2f}
NCA Compliance Status:          {'Compliant' if nca_compliant else 'Non-Compliant':>19}

RISK ASSESSMENT
Risk Classification:            {risk_text:>19}
Default Probability:            {risk_prob_display:>18.1%}
Credit Rating:                  {credit_status:>19}

RECOMMENDATION
{recommendation}

{'='*60}
Report generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

DISCLAIMER: This assessment is provided for informational purposes only 
and does not constitute financial advice. Consult with a qualified 
financial advisor before making lending decisions.
"""

st.download_button(
    label="Download Assessment Report",
    data=report,
    file_name=f"loan_assessment_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.txt",
    mime="text/plain"
)

with st.sidebar:
    st.markdown("---")
    with st.expander("Model Information"):
        st.write("**Model Type**: Random Forest Classifier")
        if hasattr(model, 'n_estimators'):
            st.write(f"**Number of trees**: {model.n_estimators}")
        if hasattr(model, 'max_depth'):
            st.write(f"**Max tree depth**: {model.max_depth}")
        st.write("**Feature scaling**: Not required")

st.markdown("---")
st.markdown("""
    <div style="text-align: center; color: #7d6b94; font-size: 0.9rem;">
        <p>This assessment is provided for informational purposes only 
and does not constitute financial advice. Consult with a qualified 
financial advisor before making lending decisions.</p>
        <p>© 2025 Loan Risk Analysis System | For Portfolio Demonstration</p>
    </div>
""", unsafe_allow_html=True)