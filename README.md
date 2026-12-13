# CareWatch (Streamlit) - simulated diabetes early-warning review workflow

Streamlit version of the Jupyter notebook prototype. **Simulated data only. Not a medical device.**
No real devices, patient records, SMS, calls or alarms.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push `app.py` and `requirements.txt` to a GitHub repository (public, or grant Streamlit access).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app**, choose the repository and branch, set **Main file path** to `app.py`, and click **Deploy**.
