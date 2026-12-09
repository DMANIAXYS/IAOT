PREREQUISITES
-------------
- Python 3.9+
- Internet connection (for MQTTS broker and Wokwi)



STEP 1: CLONE THE REPOSITORY
----------------------------
    git clone https://github.com/DMANIAXYS/IAOT
    cd smart-library-aiot



STEP 2: INSTALL DEPENDENCIES
----------------------------
    pip install -r requirements.txt



STEP 3: (OPTIONAL) RETRAIN AI MODELS
------------------------------------
Pre-trained weights (library_ai_weights.json and library_forecast_weights.json) are included. To regenerate them:
    python train_model.py
    python train_forecast.py



STEP 4: RUN THE STREAMLIT DASHBOARD
-------------------------------------
streamlit run app.py
Access the dashboard at: http://localhost:8501



STEP 5: START THE ESP32 EDGE SIMULATION (WOKWI)
-----------------------------------------------
1. Open the Wokwi simulation project: https://wokwi.com/projects/480876817709932545
2. Click "Start Simulation" and confirm MQTTS TLS connection (Port 8883) in the Serial Monitor.
   (Source files are also available in the edge/ directory.)



STEP 6: QUICK VERIFICATION
--------------------------
- Use "+1 Entry (A->B)" / "-1 Exit (B->A)" or the Wokwi sensors to update live occupancy.
- Trigger "Fault A" / "Fault B" to activate Protocol 4 sensor isolation and CCTV verification.
- Click "Inject Forged Packet (Spoof Test)" to verify HMAC-SHA256 packet rejection.
