import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import joblib
import os

# --- PAGE CONFIG ---
st.set_page_config(page_title="AI Cold Storage Dashboard", layout="wide")

# Custom CSS for Dark UI
st.markdown("""
<style>
    .main { background-color: #0e1117; color: white; }
    .stMetric { background-color: #1e2130; padding: 15px; border-radius: 10px; border: 1px solid #30363d; }
    .stAlert { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)

# --- LOAD MODELS & DATA ---
@st.cache_resource
def load_resources():
    files = {
        'spoil': 'spoilage_model.joblib',
        'shelf': 'shelf_life_model.joblib',
        'anomaly': 'anomaly_model.joblib',
        'le': 'label_encoder.joblib',
        'data': 'dataset.csv'
    }
    
    loaded = {}
    for key, path in files.items():
        if os.path.exists(path):
            if key == 'data':
                loaded[key] = pd.read_csv(path)
            else:
                loaded[key] = joblib.load(path)
        else:
            loaded[key] = None
    return loaded

res = load_resources()

# --- SIDEBAR ---
st.sidebar.title("❄️ AI Cold Storage")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigation", ["Home", "AI Predictions", "Inventory", "Alerts", "Reports", "Settings"])

# --- SHARED COMPONENTS ---
def get_risk_color(risk):
    if risk == "Low": return "green"
    if risk == "Medium": return "orange"
    return "red"

# --- PAGES ---

if page == "Home":
    st.title("🚀 Cold Storage Command Center")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Avg Temperature", "2.4°C", "-0.2°C")
    with col2:
        st.metric("Humidity", "86%", "2%")
    with col3:
        st.metric("Power Usage", "45.2 kWh", "5.1 kWh", delta_color="inverse")
    with col4:
        st.metric("Spoilage Risk", "Low", "Stable", delta_color="normal")

    st.subheader("Environmental Trends")
    chart_col1, chart_col2 = st.columns(2)
    
    # Mock time series data
    times = pd.date_range(datetime.now() - timedelta(hours=24), periods=24, freq='H')
    temp_data = pd.DataFrame({
        'Time': times,
        'Temperature': np.random.normal(2.5, 0.5, 24),
        'Power': np.random.normal(15, 2, 24)
    })
    
    with chart_col1:
        fig_temp = px.line(temp_data, x='Time', y='Temperature', title="24h Temperature Log (°C)", 
                          color_discrete_sequence=['#00d4ff'])
        st.plotly_chart(fig_temp, use_container_width=True)
        
    with chart_col2:
        fig_power = px.area(temp_data, x='Time', y='Power', title="Energy Consumption (kWh)",
                           color_discrete_sequence=['#ff4b4b'])
        st.plotly_chart(fig_power, use_container_width=True)

    st.subheader("Warehouse Status Matrix")
    rooms = pd.DataFrame({
        'Room': ['R-101 (Meat)', 'R-102 (Dairy)', 'R-103 (Produce)', 'R-104 (Seafood)'],
        'Temp': [1.2, 4.5, 7.8, -2.1],
        'Humidity': [88, 85, 92, 78],
        'Alerts': ['None', 'None', 'Humidity High', 'None']
    })
    st.table(rooms)

elif page == "AI Predictions":
    st.title("🧠 Predictive Analytics")
    
    if res['spoil'] is None:
        st.error("AI Models not found. Please run Training first.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Diagnostics Tool")
            prod_type = st.selectbox("Product Type", res['le'].classes_)
            temp = st.slider("Storage Temperature (°C)", -10.0, 30.0, 4.0)
            hum = st.slider("Humidity (%)", 20, 100, 85)
            age = st.number_input("Days in Storage", 0, 100, 5)
            
            if st.button("Analyze Risk"):
                type_enc = res['le'].transform([prod_type])[0]
                features = np.array([[temp, hum, type_enc, age]])
                
                # Predict
                prob = res['spoil'].predict_proba(features)[0][1]
                shelf_life = res['shelf'].predict(features)[0]
                
                risk = "High" if prob > 0.7 else "Medium" if prob > 0.3 else "Low"
                
                st.markdown(f"### Result: <span style='color:{get_risk_color(risk)}'>{risk} Spoilage Risk</span>", unsafe_allow_html=True)
                st.progress(prob)
                st.metric("Predicted Remaining Shelf Life", f"{int(shelf_life)} Days")

        with col2:
            st.subheader("Batch Impact Analysis")
            if res['data'] is not None:
                fig = px.scatter(res['data'].sample(200), x="age_days", y="temperature", 
                                color="spoiled", size="power_usage",
                                title="Age vs Temp Impact on Spoilage",
                                color_discrete_map={0: '#00cc96', 1: '#ef553b'})
                st.plotly_chart(fig, use_container_width=True)

elif page == "Inventory":
    st.title("📦 Inventory & Freshness Tracker")
    
    # Simple form to add products
    with st.expander("➕ Add New Batch"):
        c1, c2, c3 = st.columns(3)
        c1.text_input("Product Name")
        c2.selectbox("Category", ["Dairy", "Meat", "Produce", "Seafood", "Bakery"])
        c3.number_input("Quantity", 1)
        st.button("Register Batch")

    inventory = pd.DataFrame({
        'Batch ID': ['B-9021', 'B-8832', 'B-7721', 'B-6652'],
        'Product': ['Ground Beef', 'Whole Milk', 'Strawberries', 'Salmon Fillet'],
        'Days in': [2, 5, 1, 8],
        'Freshness Score': ['95%', '82%', '91%', '34%'],
        'Status': ['Store', 'Store', 'Store', 'Expiring Soon']
    })
    
    st.dataframe(inventory, use_container_width=True)
    st.info("💡 FIFO Advice: Clearance sale recommended for B-6652 (Salmon).")

elif page == "Alerts":
    st.title("⚠️ System Alerts")
    
    st.error("🆘 CRITICAL: Room R-103 (Produce) Humidity at 98% - Sensor check required.")
    st.warning("⚡ WARNING: Power spike detected in Transformer 2 (R-104).")
    st.info("📅 REMINDER: Batch B-6652 (Salmon) reaches 10-day limit in 48 hours.")
    
    st.subheader("Anomaly Log (AI-Detected)")
    anomalies = pd.DataFrame({
        'Timestamp': [datetime.now() - timedelta(minutes=45), datetime.now() - timedelta(hours=3)],
        'Incident': ['Power Spike', 'Temperature Drift'],
        'Severity': ['High', 'Medium'],
        'Model Node': ['ISO-Forest-01', 'ISO-Forest-01']
    })
    st.table(anomalies)

elif page == "Reports":
    st.title("📊 Compliance & Usage Reports")
    
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Temperature Compliance")
        if res['data'] is not None:
            fig = px.box(res['data'], x="product_type", y="temperature", title="Temperature Variance per Category")
            st.plotly_chart(fig, use_container_width=True)
            
    with c2:
        st.subheader("Energy Audit")
        if res['data'] is not None:
            fig = px.histogram(res['data'], x="power_usage", title="Energy Distribution", color_discrete_sequence=['#ffaa00'])
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    if st.button("Generate & Download Full CSV Report"):
        st.success("Report generated: report_Apr2024.csv")
        if res['data'] is not None:
            st.download_button("Download Now", res['data'].to_csv(), "cold_storage_report.csv")

else: # Settings
    st.title("⚙️ System Settings")
    st.subheader("Storage Thresholds")
    st.slider("Global Temperature Alert Threshold (°C)", -5, 25, 10)
    st.slider("Global Humidity Alert Threshold (%)", 50, 100, 95)
    st.checkbox("Enable Automated AI Retraining")
    st.checkbox("Cloud Sync Enabled")
    st.button("Save Configuration")

st.sidebar.markdown("---")
st.sidebar.write("System Status: **Online**")
st.sidebar.write(f"Last AI Update: {datetime.now().strftime('%Y-%m-%d')}")
