# ⛏️ Rockfall Prediction & Alert System

A Streamlit web dashboard for predicting rockfall risk in open-pit mines using a trained XGBoost model.

## Features

- Real-time rockfall risk prediction based on 14 geological and environmental parameters
- Interactive input controls with sliders for all features
- Risk probability display (0-1 scale)
- Color-coded risk alerts (Safe/Warning/High Risk/Critical Risk)
- Input summary table
- Simulated risk zone heatmap visualization

## Installation

1. Ensure you have Python 3.8+ installed
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

1. Place your trained XGBoost model file (`rockfall_xgb_model.pkl`) in the project directory
2. Run the Streamlit application:

```bash
streamlit run app.py
```

3. Open your web browser and navigate to the local URL shown in the terminal (typically http://localhost:8501)

## Input Parameters

The model uses the following 14 features for prediction:

- Slope Angle (deg)
- Displacement (mm)
- Strain (%)
- Pore Pressure (kPa)
- Vibration (Hz)
- Rainfall (mm/hr)
- Temperature (°C)
- Humidity (%)
- Wind Speed (km/h)
- Elevation (m)
- Aspect (deg)
- Surface Roughness
- Crack Width (cm)
- Surface Change Index

## Risk Assessment

- **Risk Probability ≤ 0.5**: ✅ Safe/Warning
- **Risk Probability > 0.5**: ⚠️ High Risk
- **Risk Probability > 0.7**: 🚨 Critical Risk (Immediate action required)
- **Risk Probability ≤ 0.5**: ✅ Slope is currently stable

## Files

- `app.py` - Main Streamlit application
- `requirements.txt` - Python dependencies
- `rockfall_xgb_model.pkl` - Trained XGBoost model (must be provided by user)
- `README.md` - This documentation file

## Note

Make sure your `rockfall_xgb_model.pkl` file is compatible with the expected feature set and XGBoost version (2.0.3).