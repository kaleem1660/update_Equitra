# EQUITRA X

AI-powered equity research and wealth-technology prototype for Pakistan Stock Exchange (PSX) investors.
Educational demo only. Market data is **simulated** (stand-in for a licensed PSX feed). Not financial advice.

## Features
Dashboard | Company Intelligence (live Google News, HTML report download) | Financial Analysis | Valuation (DDM, FCFE, P/E) |
Stock Screener | Technical Analysis | Portfolio & Risk | Revenue Simulation | Compare | **Annual Report AI** (PDF upload, Claude) |
**AI Advisor** (risk-profile quiz, BUY/HOLD/SELL signal, score radar, chat) | Price alerts | About

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
1. Push this repo to GitHub. 2. New app, main file `app.py`.
3. Optional: in **Settings > Secrets** add `ANTHROPIC_API_KEY = "your-key"` to enable Claude for PDF analysis and advisor chat.
   Without a key the app still works (sample report and rule-based advisor).

## Files
`app.py` main app | `report_ai.py` annual-report module | `requirements.txt` | `.streamlit/config.toml` theme
