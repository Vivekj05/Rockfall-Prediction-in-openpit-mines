import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import base64
import io
from datetime import datetime, timedelta

# Set page configuration
st.set_page_config(
    page_title="PralayaRakshak",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark theme and styling
st.markdown("""
<style>
    /* Main background and text colors */
    .stApp {
        background-color: #0e1117;
        color: #ffffff;
        padding-top: 0 !important;
        margin-top: 0 !important;
    }
    
    /* Remove default spacing */
    .main .block-container {
        padding-top: 0 !important;
        margin-top: 0 !important;
    }
    
    /* Responsive padding for block container */
    @media (min-width: 576px) {
        .st-emotion-cache-z5fcl4 {
            padding-left: 2rem;
            padding-right: 2rem;
        }
    }
    
    /* Remove top padding from main content */
    .css-18e3th9, .css-1d391kg {
        padding-top: 0 !important;
    }
    
    /* Header styling */
    .main-header {
        margin-top: 0 !important;
        padding-top: 0.5rem !important;
    }
    
    /* Sidebar styling */
    .css-1d391kg, .css-1lcbmhc, .css-12oz5g7 {
        background: linear-gradient(180deg, #1a1c24 0%, #242838 100%);
        border-right: 2px solid #00d4ff;
        padding-top: 0 !important;
        margin-top: 0 !important;
    }
    
    /* Remove sidebar top padding */
    .css-1lcbmhc .css-1outpf7 {
        padding-top: 0 !important;
        margin-top: 0 !important;
    }
    
    /* Sidebar container */
    section[data-testid="stSidebar"] {
        padding-top: 0 !important;
        margin-top: 0 !important;
    }
    
    /* Sidebar content */
    section[data-testid="stSidebar"] > div {
        padding-top: 0 !important;
        margin-top: 0 !important;
    }
    
    /* First element in sidebar */
    section[data-testid="stSidebar"] > div > div:first-child {
        margin-top: 0 !important;
        padding-top: 0.5rem !important;
    }
    
    /* Sidebar sections */
    .sidebar-section {
        background: linear-gradient(135deg, rgba(0, 212, 255, 0.1) 0%, rgba(26, 28, 36, 0.8) 100%);
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 1rem;
        border: 1px solid rgba(0, 212, 255, 0.3);
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background: linear-gradient(90deg, rgba(0, 212, 255, 0.2) 0%, rgba(26, 28, 36, 0.8) 100%);
        border-radius: 8px;
        border: 1px solid rgba(0, 212, 255, 0.4);
        color: #00d4ff !important;
        font-weight: bold;
    }
    
    /* Input widgets styling */
    .stSlider > div > div > div > div {
        background-color: #00d4ff;
    }
    
    .stSlider > div > div > div {
        background-color: #2d3139;
    }
    
    /* Headers */
    h1, h2, h3, h4, h5, h6 {
        color: #ffffff !important;
    }
    
    /* Cards and containers */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #1a1c24;
    }
    
    .stTabs [data-baseweb="tab"] {
        color: #ffffff;
    }
    
    /* Metric styling */
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: bold;
        color: #00d4ff;
    }
    
    /* Custom card styling */
    .custom-card {
        background-color: #1a1c24;
        border-radius: 10px;
        padding: 1.5rem;
        border: 1px solid #2d3139;
        margin-bottom: 1rem;
    }
    
    /* Custom metric container */
    .metric-container {
        display: flex;
        justify-content: center;
        align-items: center;
        flex-direction: column;
        padding: 1rem;
        background-color: #1a1c24;
        border-radius: 10px;
        border: 1px solid #2d3139;
    }
    
    /* Custom header with icon */
    .header-with-icon {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 1rem;
    }
    
    /* Data source card */
    .data-source-card {
        background-color: #1a1c24;
        border-radius: 5px;
        padding: 0.75rem;
        border: 1px solid #2d3139;
        margin-bottom: 0.5rem;
        display: flex;
        align-items: center;
    }
    
    .data-source-card img {
        width: 40px;
        height: 40px;
        margin-right: 10px;
        border-radius: 5px;
    }
    
    /* Alert styling */
    .alert-high {
        background-color: #7e2553;
        color: white;
        padding: 0.5rem;
        border-radius: 5px;
        margin-bottom: 0.5rem;
    }
    
    .alert-warning {
        background-color: #ff9d00;
        color: white;
        padding: 0.5rem;
        border-radius: 5px;
        margin-bottom: 0.5rem;
    }
    
    /* Button styling */
    .stButton>button {
        background-color: #00d4ff;
        color: #0e1117;
        font-weight: bold;
    }
    
    /* Chart container */
    .chart-container {
        background-color: #1a1c24;
        border-radius: 10px;
        padding: 1rem;
        border: 1px solid #2d3139;
    }
            
     /* Custom sidebar padding */
    .st-emotion-cache-16txtl3 {
        padding: 3rem 1.5rem;
    }
</style>
""", unsafe_allow_html=True)

# Load the trained XGBoost model
try:
    with open('rockfall_xgb_model.pkl', 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    st.error("❌ Model file 'rockfall_xgb_model.pkl' not found. Please ensure it's in the same directory.")
    st.stop()
except Exception as e:
    st.error(f"❌ Error loading model: {e}")
    st.stop()

# Header with enhanced styling to match sidebar design
st.markdown('''
<div style="
    display: flex; 
    align-items: center; 
    justify-content: left;
    gap: 1rem; 
    margin-top: 2.5rem;
    margin-bottom: 2rem;
    padding: 0.5rem 1rem;
    background: linear-gradient(135deg, rgba(0, 212, 255, 0.15) 0%, rgba(26, 28, 36, 0.9) 50%, rgba(0, 212, 255, 0.1) 100%);
    border-radius: 20px;
    border: 2px solid rgba(0, 212, 255, 0.4);
    box-shadow: 0 6px 20px rgba(0, 212, 255, 0.2), inset 0 1px 0 rgba(255, 255, 255, 0.1);
    backdrop-filter: blur(10px);
    max-width: 1200px;
    margin-left: auto;
    margin-right: auto;
">
    <span style="
        font-size: 3rem; 
        color: #00d4ff; 
        text-shadow: 0 0 15px rgba(0, 212, 255, 0.6), 0 0 30px rgba(0, 212, 255, 0.3);
        margin-right: 0.5rem;
    "></span>
    <div style="text-align: left;">
        <div style="
            font-weight: bold; 
            font-size: 1.6rem; 
            color: #ffffff; 
            margin-bottom: -0.5rem;
            text-shadow: 0 2px 4px rgba(0, 0, 0, 0.3);
            background: linear-gradient(45deg, #00d4ff 0%, #ffffff 50%, #00d4ff 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        ">PralayaRakshak</div>
        <div style="
            font-size: 0.8rem; 
            color: #aaa; 
            font-style: italic;
            text-shadow: 0 1px 2px rgba(0, 0, 0, 0.5);
            letter-spacing: 0.5px;
        ">AI-powered Multi-Source Rockfall Prediction & Alert System</div>
    </div>
    <span style="
        font-size: 3rem; 
        color: #00d4ff; 
        text-shadow: 0 0 15px rgba(0, 212, 255, 0.6), 0 0 30px rgba(0, 212, 255, 0.3);
        margin-left: 0.5rem;
    "></span>
</div>
''', unsafe_allow_html=True)


# Sidebar with collapsible sections
with st.sidebar:
    # Logo and title with enhanced styling to match header
    st.markdown('''
    <div style="
        display: flex; 
        align-items: center; 
        justify-content: center;
        gap: 0.8rem; 
        margin-top: 0;
        margin-bottom: 1.5rem;
        padding: 0.8rem;
        background: linear-gradient(135deg, rgba(0, 212, 255, 0.15) 0%, rgba(26, 28, 36, 0.9) 50%, rgba(0, 212, 255, 0.1) 100%);
        border-radius: 15px;
        border: 2px solid rgba(0, 212, 255, 0.4);
        box-shadow: 0 6px 20px rgba(0, 212, 255, 0.2), inset 0 1px 0 rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
    ">
        <span style="
            font-size: 1.5rem; 
            color: #00d4ff; 
            text-shadow: 0 0 15px rgba(0, 212, 255, 0.6), 0 0 30px rgba(0, 212, 255, 0.3);
        ">🛡️</span>
        <div style="text-align: center;">
            <div style="
                font-weight: bold; 
                font-size: 1.5rem; 
                color: #ffffff; 
                margin-bottom: 0.2rem;
                text-shadow: 0 2px 4px rgba(0, 0, 0, 0.3);
                background: linear-gradient(45deg, #00d4ff 0%, #ffffff 50%, #00d4ff 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
            ">PralayaRakshak</div>
            
    </div>
    ''', unsafe_allow_html=True)
    
    # Input Parameters (collapsible)
    with st.expander("Input Parameters(ModelTesting)", expanded=True):
        # Create input widgets for all features
        slope_angle = st.slider("Slope Angle (deg)", 0.0, 90.0, 45.0)
        displacement = st.slider("Displacement (mm)", 0.0, 100.0, 10.0)
        strain = st.slider("Strain (%)", 0.0, 10.0, 2.0)
        pore_pressure = st.slider("Pore Pressure (kPa)", 0.0, 500.0, 100.0)
        vibration = st.slider("Vibration (Hz)", 0.0, 100.0, 20.0)
        rainfall = st.slider("Rainfall (mm/hr)", 0.0, 100.0, 5.0)
        temperature = st.slider("Temperature (°C)", -20.0, 50.0, 25.0)
        humidity = st.slider("Humidity (%)", 0.0, 100.0, 60.0)
        wind_speed = st.slider("Wind Speed (km/h)", 0.0, 100.0, 15.0)
        elevation = st.slider("Elevation (m)", 0.0, 5000.0, 1000.0)
        aspect = st.slider("Aspect (deg)", 0.0, 360.0, 180.0)
        surface_roughness = st.slider("Surface Roughness", 0.0, 10.0, 2.0)
        crack_width = st.slider("Crack Width (cm)", 0.0, 50.0, 5.0)
        surface_change = st.slider("Surface Change Index", 0.0, 10.0, 1.0)

# Create feature dictionary
features = {
    'Slope_Angle_deg': slope_angle,
    'Displacement_mm': displacement,
    'Strain_percent': strain,
    'Pore_Pressure_kPa': pore_pressure,
    'Vibration_Hz': vibration,
    'Rainfall_mm_hr': rainfall,
    'Temperature_C': temperature,
    'Humidity_percent': humidity,
    'Wind_Speed_kmh': wind_speed,
    'Elevation_m': elevation,
    'Aspect_deg': aspect,
    'Surface_Roughness': surface_roughness,
    'Crack_Width_cm': crack_width,
    'Surface_Change_Index': surface_change
}

# Convert to DataFrame for prediction
input_df = pd.DataFrame([features])

# Main content area
# Create a 3-column layout for the main content
left_col, center_col, right_col = st.columns([1, 2, 1])

# Right column - Active Overview and Alerts
with right_col:
    # Active Overview section with header styling
    
    
    
    # Risk score gauge
    try:
        # Make prediction
        prediction_proba = model.predict_proba(input_df)
        risk_probability = prediction_proba[0][1]  # Assuming class 1 is "risk"
        risk_score = int(risk_probability * 100)  # Scale to 0-100
        
        # Create styled risk score container
        
        
        # Create gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk_score,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Risk Score", 'font': {'color': "white", 'family': "Segoe UI, Tahoma, Geneva, Verdana, sans-serif", 'size': 16}},
            gauge={
                'axis': {'range': [0, 100], 'tickcolor': "white", 'tickfont': {'family': "Segoe UI, Tahoma, Geneva, Verdana, sans-serif"}},
                'bar': {'color': "#00d4ff"},
                'bgcolor': "rgba(26, 28, 36, 0.9)",
                'bordercolor': "rgba(0, 212, 255, 0.4)",
                'borderwidth': 2,
                'steps': [
                    {'range': [0, 40], 'color': "rgba(0, 255, 0, 0.3)"},
                    {'range': [40, 70], 'color': "rgba(255, 255, 0, 0.3)"},
                    {'range': [70, 100], 'color': "rgba(255, 0, 0, 0.3)"}
                ],
            },
            number={'font': {'family': "Segoe UI, Tahoma, Geneva, Verdana, sans-serif", 'size': 24, 'color': "#00d4ff"}}
        ))
        
        fig.update_layout(
            height=150,
            margin=dict(l=10, r=10, t=30, b=10),
            paper_bgcolor="rgba(26, 28, 36, 0.9)",
            plot_bgcolor="rgba(0, 212, 255, 0.05)",
            font={'color': "white", 'family': "Segoe UI, Tahoma, Geneva, Verdana, sans-serif"},
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Styled caution text
        st.markdown(f'''
        <div style="
            text-align: center; 
            padding: 0.5rem;
            background: linear-gradient(135deg, rgba(0, 212, 255, 0.1) 0%, rgba(26, 28, 36, 0.8) 100%);
            border-radius: 8px;
            border: 1px solid rgba(0, 212, 255, 0.3);
            margin-top: 0.5rem;
        ">
            <div style="
                font-weight: bold;
                font-size: 0.9rem;
                color: #ffaa00;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            ">(CAUTION)</div>
            <div style="
                font-size: 0.8rem;
                color: #ffffff;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            ">Score is {risk_score}/100 RISK LEVEL</div>
        </div>
        ''', unsafe_allow_html=True)
        
        # Active Alerts section with header styling
        st.markdown('''
        <div style="
            border-radius: 15px; 
            padding: 0.7rem; 
            background: linear-gradient(135deg, rgba(0, 212, 255, 0.15) 0%, rgba(26, 28, 36, 0.9) 50%, rgba(0, 212, 255, 0.1) 100%);
            border: 2px solid rgba(0, 212, 255, 0.4);
            box-shadow: 0 4px 12px rgba(0, 212, 255, 0.2);
            backdrop-filter: blur(10px);
            margin-top: 0.8rem;
        ">
            <div style="
                display: flex;
                align-items: center;
                justify-content: center;
                margin-bottom: 0.5rem;
            ">
                <div style="
                    font-weight: bold;
                    font-size: 1.2rem;
                    color: #ffffff;
                    text-shadow: 0 2px 4px rgba(0, 0, 0, 0.3);
                    background: linear-gradient(45deg, #00d4ff 0%, #ffffff 50%, #00d4ff 100%);
                    -webkit-background-clip: text;
                    -webkit-text-fill-color: transparent;
                    background-clip: text;
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                ">Active Alerts</div>
            </div>
        </div>
        ''', unsafe_allow_html=True)
        
        # Add small margin between header and content
        st.markdown('<div style="margin-top: 0.5rem;"></div>', unsafe_allow_html=True)
        
        # Show alerts based on risk level
        if risk_probability > 0.7:
            st.markdown('''
            <div style="
                background: linear-gradient(135deg, rgba(255, 68, 68, 0.2) 0%, rgba(26, 28, 36, 0.8) 100%);
                border-radius: 10px;
                padding: 0.7rem;
                border: 2px solid rgba(255, 68, 68, 0.5);
                box-shadow: 0 3px 6px rgba(0, 0, 0, 0.2);
                margin-bottom: 0.7rem;
            ">
                <div style="
                    font-weight: bold;
                    font-size: 0.9rem;
                    color: #ff4444;
                    margin-bottom: 0.3rem;
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                ">HIGH RISK ALERT</div>
                <div style="
                    font-size: 0.85rem;
                    color: #ffffff;
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                ">Sector C, Bench 14 (Possible fall hazard zone)</div>
            </div>
            ''', unsafe_allow_html=True)
            
            # Styled dispatch team section
            st.markdown('''
            <div style="
                background: linear-gradient(135deg, rgba(0, 212, 255, 0.1) 0%, rgba(26, 28, 36, 0.8) 100%);
                border-radius: 10px;
                padding: 0.6rem;
                border: 2px solid rgba(0, 212, 255, 0.3);
                box-shadow: 0 3px 6px rgba(0, 0, 0, 0.2);
                margin-bottom: 0.7rem;
            ">
                <div style="
                    font-weight: bold;
                    font-size: 0.85rem;
                    color: #ffffff;
                    text-align: center;
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                ">Dispatch Team:</div>
            </div>
            ''', unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            with col1:
                st.button("Issue Warning", key="warning_btn", use_container_width=True)
            with col2:
                st.button("Issue Warning", key="warning_btn2", use_container_width=True)
                
        elif risk_probability > 0.5:
            st.markdown('''
            <div style="
                background: linear-gradient(135deg, rgba(255, 170, 0, 0.2) 0%, rgba(26, 28, 36, 0.8) 100%);
                border-radius: 10px;
                padding: 0.7rem;
                border: 2px solid rgba(255, 170, 0, 0.5);
                box-shadow: 0 3px 6px rgba(0, 0, 0, 0.2);
                margin-bottom: 0.7rem;
            ">
                <div style="
                    font-weight: bold;
                    font-size: 0.9rem;
                    color: #ffaa00;
                    margin-bottom: 0.3rem;
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                ">WARNING</div>
                <div style="
                    font-size: 0.85rem;
                    color: #ffffff;
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                ">Sector B, Bench 8 (Monitoring required)</div>
            </div>
            ''', unsafe_allow_html=True)
            
            # Styled dispatch team section
            st.markdown('''
            <div style="
                background: linear-gradient(135deg, rgba(0, 212, 255, 0.1) 0%, rgba(26, 28, 36, 0.8) 100%);
                border-radius: 10px;
                padding: 0.6rem;
                border: 2px solid rgba(0, 212, 255, 0.3);
                box-shadow: 0 3px 6px rgba(0, 0, 0, 0.2);
                margin-bottom: 0.7rem;
            ">
                <div style="
                    font-weight: bold;
                    font-size: 0.85rem;
                    color: #ffffff;
                    text-align: center;
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                ">Dispatch Team:</div>
            </div>
            ''', unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            with col1:
                st.button("Issue Warning", key="warning_btn3", use_container_width=True)
            with col2:
                st.button("Issue Warning", key="warning_btn4", use_container_width=True)
        else:
            st.markdown('''
            <div style="
                background: linear-gradient(135deg, rgba(68, 255, 68, 0.2) 0%, rgba(26, 28, 36, 0.8) 100%);
                border-radius: 10px;
                padding: 0.8rem;
                border: 2px solid rgba(68, 255, 68, 0.5);
                box-shadow: 0 3px 6px rgba(0, 0, 0, 0.2);
                text-align: center;
                margin-bottom: 0.7rem;
            ">
                <div style="
                    font-weight: bold;
                    font-size: 0.9rem;
                    color: #44ff44;
                    margin-bottom: 0.3rem;
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                ">No Active Alerts</div>
                <div style="
                    font-size: 0.8rem;
                    color: #ffffff;
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                ">All systems operating normally</div>
            </div>
            ''', unsafe_allow_html=True)
        
        # Alert Settings & Notifications section with header styling - unified container
        st.markdown('''
        <div style="
            border-radius: 15px; 
            padding: 0.5rem; 
            background: linear-gradient(135deg, rgba(0, 212, 255, 0.15) 0%, rgba(26, 28, 36, 0.9) 50%, rgba(0, 212, 255, 0.1) 100%);
            border: 2px solid rgba(0, 212, 255, 0.4);
            box-shadow: 0 4px 12px rgba(0, 212, 255, 0.2);
            backdrop-filter: blur(10px);
            margin-top: 1rem;
        ">
            <div style="
                display: flex;
                align-items: center;
                justify-content: center;
                margin-bottom: 0.8rem;
            ">
                <div style="
                    font-weight: bold;
                    font-size: 1.1rem;
                    color: #ffffff;
                    text-shadow: 0 2px 4px rgba(0, 0, 0, 0.3);
                    background: linear-gradient(45deg, #00d4ff 0%, #ffffff 50%, #00d4ff 100%);
                    -webkit-background-clip: text;
                    -webkit-text-fill-color: transparent;
                    background-clip: text;
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                ">Alert Settings</div>
            </div>
        </div>
        ''', unsafe_allow_html=True)
        
        # Create a container for the toggle switches inside the same styled area
        with st.container():
            # Create toggle switches for notification settings
            col_email, col_email_toggle = st.columns([3, 1])
            with col_email:
                st.markdown('''
                <div style="
                    color: #ffffff;
                    font-size: 0.9rem;
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    margin-top: 0.3rem;
                ">Email</div>
                ''', unsafe_allow_html=True)
            with col_email_toggle:
                email_toggle = st.toggle("", key="email_notifications", value=True)
            
            col_sms, col_sms_toggle = st.columns([3, 1])
            with col_sms:
                st.markdown('''
                <div style="
                    color: #ffffff;
                    font-size: 0.9rem;
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    margin-top: 0.3rem;
                ">SMS</div>
                ''', unsafe_allow_html=True)
            with col_sms_toggle:
                sms_toggle = st.toggle("", key="sms_notifications", value=True)
            
            col_radio, col_radio_toggle = st.columns([3, 1])
            with col_radio:
                st.markdown('''
                <div style="
                    color: #ffffff;
                    font-size: 0.9rem;
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    margin-top: 0.3rem;
                ">Radio</div>
                ''', unsafe_allow_html=True)
            with col_radio_toggle:
                radio_toggle = st.toggle("", key="radio_notifications", value=False)
            
    except Exception as e:
        st.error(f"❌ Prediction error: {e}")

# Center column - Mine visualization with risk zones
with center_col:
    # Create a styled container for the mine image with risk zone overlay matching header theme
    st.markdown('''
    <div style="
        border-radius: 20px; 
        padding: 0.5rem; 
        background: linear-gradient(135deg, rgba(0, 212, 255, 0.15) 0%, rgba(26, 28, 36, 0.9) 50%, rgba(0, 212, 255, 0.1) 100%);
        border: 2px solid rgba(0, 212, 255, 0.4);
        box-shadow: 0 6px 20px rgba(0, 212, 255, 0.2), inset 0 1px 0 rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        margin-bottom: 0.5rem;
    ">
        <div style="
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 0.5rem;
            margin-bottom: 0.5rem;
        ">
            <span style="
                font-size: 1.5rem;
                color: #00d4ff;
                text-shadow: 0 0 10px rgba(0, 212, 255, 0.6);
            "></span>
            <div style="
                font-weight: bold;
                font-size: 1.3rem;
                color: #ffffff;
                text-shadow: 0 2px 4px rgba(0, 0, 0, 0.3);
                background: linear-gradient(45deg, #00d4ff 0%, #ffffff 50%, #00d4ff 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
            ">Mine Risk Zones</div>
            <span style="
                font-size: 1.5rem;
                color: #00d4ff;
                text-shadow: 0 0 10px rgba(0, 212, 255, 0.6);
            "></span>
        </div>
    ''', unsafe_allow_html=True)
    
    # Use the local image.png file for the mine visualization
    # Load the image from the local file
    mine_image_path = "image.png"
    
    # Create a figure for the mine visualization
    fig = go.Figure()
    
    # Convert the image to base64 for embedding in plotly
    with open(mine_image_path, "rb") as img_file:
        encoded_image = base64.b64encode(img_file.read()).decode('ascii')
    
    # Add the base image
    fig.add_layout_image(
        dict(
            source=f'data:image/png;base64,{encoded_image}',
            xref="x",
            yref="y",
            x=0,
            y=1,
            sizex=1,
            sizey=1,
            sizing="stretch",
            opacity=1,
            layer="below"
        )
    )
    
    # Calculate risk levels for each zone based on input parameters
    # Zone A (North Slope) - influenced by slope angle, displacement, rainfall
    zone_a_risk = min(100, max(0, (slope_angle/90*40 + displacement/100*30 + rainfall/100*30)))
    # Zone B (East Face) - influenced by strain, pore pressure, vibration
    zone_b_risk = min(100, max(0, (strain/10*40 + pore_pressure/500*30 + vibration/100*30)))
    # Zone C (South Wall) - influenced by temperature, humidity, wind speed
    zone_c_risk = min(100, max(0, ((temperature+20)/70*40 + humidity/100*30 + wind_speed/100*30)))
    
    # Determine colors based on risk levels
    def get_zone_color(risk_level):
        if risk_level >= 70:
            return "rgba(255, 0, 0, 0.7)", "red"
        elif risk_level >= 40:
            return "rgba(255, 255, 0, 0.7)", "yellow"
        else:
            return "rgba(0, 255, 0, 0.7)", "green"
    
    zone_a_color, zone_a_line = get_zone_color(zone_a_risk)
    zone_b_color, zone_b_line = get_zone_color(zone_b_risk)
    zone_c_color, zone_c_line = get_zone_color(zone_c_risk)
    
    # Zone A (North Slope)
    fig.add_trace(go.Scatter(
        x=[0.2, 0.4, 0.5, 0.3, 0.2],
        y=[0.8, 0.8, 0.6, 0.5, 0.8],
        fill="toself",
        fillcolor=zone_a_color,
        line=dict(color=zone_a_line, width=2),
        name=f"Zone A: {int(zone_a_risk)}% Risk",
        text=[f"North Slope<br>Risk: {int(zone_a_risk)}%"],
        hoverinfo="text"
    ))
    
    # Zone B (East Face)
    fig.add_trace(go.Scatter(
        x=[0.3, 0.5, 0.6, 0.4, 0.3],
        y=[0.5, 0.6, 0.4, 0.3, 0.5],
        fill="toself",
        fillcolor=zone_b_color,
        line=dict(color=zone_b_line, width=2),
        name=f"Zone B: {int(zone_b_risk)}% Risk",
        text=[f"East Face<br>Risk: {int(zone_b_risk)}%"],
        hoverinfo="text"
    ))
    
    # Zone C (South Wall)
    fig.add_trace(go.Scatter(
        x=[0.6, 0.8, 0.9, 0.7, 0.6],
        y=[0.4, 0.5, 0.3, 0.2, 0.4],
        fill="toself",
        fillcolor=zone_c_color,
        line=dict(color=zone_c_line, width=2),
        name=f"Zone C: {int(zone_c_risk)}% Risk",
        text=[f"South Wall<br>Risk: {int(zone_c_risk)}%"],
        hoverinfo="text"
    ))
    
    # Add some markers for sensor locations
    fig.add_trace(go.Scatter(
        x=[0.25, 0.45, 0.65],
        y=[0.75, 0.55, 0.35],
        mode="markers",
        marker=dict(size=10, color="white", symbol="circle"),
        name="Sensors"
    ))
    
    # Update layout
    fig.update_layout(
        autosize=True,
        height=380,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            range=[0, 1]
        ),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            range=[0, 1]
        ),
        showlegend=True,
        legend=dict(
            x=0.01,
            y=0.99,
            bgcolor="rgba(26, 28, 36, 0.7)",
            bordercolor="#2d3139",
            font=dict(color="white", size=10)
        )
    )
    
    # Display the plot inside the styled container
    st.plotly_chart(fig, use_container_width=True)
    
    # Risk Alerts Section with Header Styling
    st.markdown('''
    <div style="
        border-radius: 20px; 
        padding: -0.5rem; 
        background: linear-gradient(135deg, rgba(0, 212, 255, 0.15) 0%, rgba(26, 28, 36, 0.9) 50%, rgba(0, 212, 255, 0.1) 100%);
        border: 2px solid rgba(0, 212, 255, 0.4);
        box-shadow: 0 6px 20px rgba(0, 212, 255, 0.2), inset 0 1px 0 rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        margin-top: 0.5rem;
    ">
        <div style="
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 0.5rem;
            margin-bottom: 0.5rem;
        ">
            <span style="
                font-size: 1.5rem;
                color: #00d4ff;
                text-shadow: 0 0 10px rgba(0, 212, 255, 0.6);
            "></span>
            <div style="
                font-weight: bold;
                font-size: 1.3rem;
                color: #ffffff;
                text-shadow: 0 2px 4px rgba(0, 0, 0, 0.3);
                background: linear-gradient(45deg, #00d4ff 0%, #ffffff 50%, #00d4ff 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
            ">RISK ALERTS</div>
            <span style="
                font-size: 1.5rem;
                color: #00d4ff;
                text-shadow: 0 0 10px rgba(0, 212, 255, 0.6);
            "></span>
        </div>
    </div>
    ''', unsafe_allow_html=True)
    
    # Add small margin between header and alert cards
    st.markdown('<div style="margin-top: 1rem;"></div>', unsafe_allow_html=True)
    
    # Create three columns for risk alerts
    alert_col1, alert_col2, alert_col3 = st.columns(3)
    
    # Zone A Alert
    with alert_col1:
        zone_a_color = "#ff4444" if zone_a_risk >= 70 else "#ffaa00" if zone_a_risk >= 40 else "#44ff44"
        zone_a_icon = "🚨" if zone_a_risk >= 70 else "⚠️" if zone_a_risk >= 40 else "✅"
        zone_a_status = "HIGH RISK" if zone_a_risk >= 70 else "MEDIUM RISK" if zone_a_risk >= 40 else "LOW RISK"
        
        st.markdown(f'''
        <div style="
            background: linear-gradient(135deg, rgba(0, 212, 255, 0.1) 0%, rgba(26, 28, 36, 0.8) 100%);
            border-radius: 12px;
            padding: 1rem;
            border: 2px solid rgba(0, 212, 255, 0.3);
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
            text-align: center;
            height: 120px;
            display: flex;
            flex-direction: column;
            justify-content: center;
        ">
            <div style="
                font-size: 1.5rem;
                margin-bottom: 0.5rem;
            ">{zone_a_icon}</div>
            <div style="
                font-weight: bold;
                font-size: 0.9rem;
                color: {zone_a_color};
                margin-bottom: 0.3rem;
                margin-top: 0.2rem;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            ">{zone_a_status}</div>
            <div style="
                font-size: 0.8rem;
                color: #ffffff;
                margin-bottom: 0.2rem;
                margin-top: 0.2rem;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            ">Zone A (North Slope)</div>
            <div style="
                font-size: 0.9rem;
                color: #00d4ff;
                font-weight: bold;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            ">{int(zone_a_risk)}% Risk Level</div>
        </div>
        ''', unsafe_allow_html=True)
    
    # Zone B Alert
    with alert_col2:
        zone_b_color = "#ff4444" if zone_b_risk >= 70 else "#ffaa00" if zone_b_risk >= 40 else "#44ff44"
        zone_b_icon = "🚨" if zone_b_risk >= 70 else "⚠️" if zone_b_risk >= 40 else "✅"
        zone_b_status = "HIGH RISK" if zone_b_risk >= 70 else "MEDIUM RISK" if zone_b_risk >= 40 else "LOW RISK"
        
        st.markdown(f'''
        <div style="
            background: linear-gradient(135deg, rgba(0, 212, 255, 0.1) 0%, rgba(26, 28, 36, 0.8) 100%);
            border-radius: 12px;
            padding: 1rem;
            border: 2px solid rgba(0, 212, 255, 0.3);
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
            text-align: center;
            height: 120px;
            display: flex;
            flex-direction: column;
            justify-content: center;
        ">
            <div style="
                font-size: 1.5rem;
                margin-bottom: 0.5rem;
            ">{zone_b_icon}</div>
            <div style="
                font-weight: bold;
                font-size: 0.9rem;
                color: {zone_b_color};
                margin-bottom: 0.3rem;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            ">{zone_b_status}</div>
            <div style="
                font-size: 0.8rem;
                color: #ffffff;
                margin-bottom: 0.2rem;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            ">Zone B (East Face)</div>
            <div style="
                font-size: 0.9rem;
                color: #00d4ff;
                font-weight: bold;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            ">{int(zone_b_risk)}% Risk Level</div>
        </div>
        ''', unsafe_allow_html=True)
    
    # Zone C Alert
    with alert_col3:
        zone_c_color = "#ff4444" if zone_c_risk >= 70 else "#ffaa00" if zone_c_risk >= 40 else "#44ff44"
        zone_c_icon = "🚨" if zone_c_risk >= 70 else "⚠️" if zone_c_risk >= 40 else "✅"
        zone_c_status = "HIGH RISK" if zone_c_risk >= 70 else "MEDIUM RISK" if zone_c_risk >= 40 else "LOW RISK"
        
        st.markdown(f'''
        <div style="
            background: linear-gradient(135deg, rgba(0, 212, 255, 0.1) 0%, rgba(26, 28, 36, 0.8) 100%);
            border-radius: 12px;
            padding: 1rem;
            border: 2px solid rgba(0, 212, 255, 0.3);
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
            text-align: center;
            height: 120px;
            display: flex;
            flex-direction: column;
            justify-content: center;
        ">
            <div style="
                font-size: 1.5rem;
                margin-bottom: 0.5rem;
            ">{zone_c_icon}</div>
            <div style="
                font-weight: bold;
                font-size: 0.9rem;
                color: {zone_c_color};
                margin-bottom: 0.3rem;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            ">{zone_c_status}</div>
            <div style="
                font-size: 0.8rem;
                color: #ffffff;
                margin-bottom: 0.2rem;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            ">Zone C (South Wall)</div>
            <div style="
                font-size: 0.9rem;
                color: #00d4ff;
                font-weight: bold;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            ">{int(zone_c_risk)}% Risk Level</div>
        </div>
        ''', unsafe_allow_html=True)
    
    # Close the styled container div
    st.markdown('</div>', unsafe_allow_html=True)

# Left column - Input Summary and Prediction Controls
with left_col:
    # Input Summary in a collapsible section
    with st.expander("Input Summary", expanded=True):
        st.dataframe(input_df.T, use_container_width=True)
    
    # Styled button container
    st.markdown('''
    <div style="
        display: flex;
        justify-content: center;
        margin-bottom: 1rem;
    ">
    </div>
    ''', unsafe_allow_html=True)
    
    if st.button("🚀 Predict Rockfall Risk", type="primary", use_container_width=True):
        try:
            # Make prediction (already done in the right column, but we'll show different outputs here)
            prediction_proba = model.predict_proba(input_df)
            risk_probability = prediction_proba[0][1]  # Assuming class 1 is "risk"
            
            # Display results in styled container
            st.markdown(f'''
            <div style="
                background: linear-gradient(135deg, rgba(0, 212, 255, 0.1) 0%, rgba(26, 28, 36, 0.8) 100%);
                border-radius: 12px;
                padding: 0.5rem;
                border: 2px solid rgba(0, 212, 255, 0.3);
                box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
                text-align: center;
                margin: 1rem 0;
            ">
                <div style="
                    font-weight: bold;
                    font-size: 0.9rem;
                    color: #ffffff;
                    margin-bottom: 0.5rem;
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                ">Risk Probability</div>
                <div style="
                    font-size: 1.8rem;
                    color: #00d4ff;
                    font-weight: bold;
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    margin-bottom: 0.5rem;
                ">{risk_probability:.3f}</div>
            </div>
            ''', unsafe_allow_html=True)
            
            # Show appropriate alert in styled format
            if risk_probability > 0.7:
                st.markdown('''
                <div style="
                    background: linear-gradient(135deg, rgba(255, 68, 68, 0.2) 0%, rgba(26, 28, 36, 0.8) 100%);
                    border-radius: 12px;
                    padding: 1rem;
                    border: 2px solid rgba(255, 68, 68, 0.5);
                    box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
                    text-align: center;
                    margin: 1rem 0;
                ">
                    <div style="
                        font-size: 1.5rem;
                        margin-bottom: 0.5rem;
                    ">🚨</div>
                    <div style="
                        font-weight: bold;
                        font-size: 1rem;
                        color: #ff4444;
                        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    ">Critical Risk! Immediate action required.</div>
                </div>
                ''', unsafe_allow_html=True)
            elif risk_probability > 0.5:
                st.markdown('''
                <div style="
                    background: linear-gradient(135deg, rgba(255, 170, 0, 0.2) 0%, rgba(26, 28, 36, 0.8) 100%);
                    border-radius: 12px;
                    padding: 1rem;
                    border: 2px solid rgba(255, 170, 0, 0.5);
                    box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
                    text-align: center;
                    margin: 1rem 0;
                ">
                    <div style="
                        font-size: 1.5rem;
                        margin-bottom: 0.5rem;
                    ">⚠️</div>
                    <div style="
                        font-weight: bold;
                        font-size: 1rem;
                        color: #ffaa00;
                        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    ">High Risk. Monitor closely.</div>
                </div>
                ''', unsafe_allow_html=True)
            else:
                st.markdown('''
                <div style="
                    background: linear-gradient(135deg, rgba(68, 255, 68, 0.2) 0%, rgba(26, 28, 36, 0.8) 100%);
                    border-radius: 12px;
                    padding: 1rem;
                    border: 2px solid rgba(68, 255, 68, 0.5);
                    box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
                    text-align: center;
                    margin: 1rem 0;
                ">
                    <div style="
                        font-size: 1.5rem;
                        margin-bottom: 0.5rem;
                    ">✅</div>
                    <div style="
                        font-weight: bold;
                        font-size: 1rem;
                        color: #44ff44;
                        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    ">Slope is currently stable.</div>
                </div>
                ''', unsafe_allow_html=True)
                
        except Exception as e:
            st.markdown(f'''
            <div style="
                background: linear-gradient(135deg, rgba(255, 68, 68, 0.2) 0%, rgba(26, 28, 36, 0.8) 100%);
                border-radius: 12px;
                padding: 1rem;
                border: 2px solid rgba(255, 68, 68, 0.5);
                box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
                text-align: center;
                margin: 1rem 0;
            ">
                <div style="
                    font-size: 1.5rem;
                    margin-bottom: 0.5rem;
                ">❌</div>
                <div style="
                    font-weight: bold;
                    font-size: 1rem;
                    color: #ff4444;
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                ">Prediction error: {e}</div>
            </div>
            ''', unsafe_allow_html=True)

# Bottom section with charts
st.markdown("<hr style='margin: 1rem 0;'>", unsafe_allow_html=True)

# Create a 4-column layout for the charts
chart1, chart2, chart3, chart4 = st.columns(4)

# Function to generate random time series data
def generate_time_series(length=100, volatility=0.1, trend=0):
    base = 100
    series = [base]
    for i in range(1, length):
        change = np.random.normal(trend, volatility)
        new_val = max(0, series[-1] + change)
        series.append(new_val)
    return series

# Generate timestamps for the last 100 hours
timestamps = [(datetime.now() - timedelta(hours=i)).strftime("%H:%M") for i in range(100, 0, -1)]


