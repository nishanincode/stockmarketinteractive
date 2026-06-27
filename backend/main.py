# backend/main.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from data_loader import load_stock_data, prepare_data
from model import build_lstm_model

app = FastAPI(title="Stock Prediction API")

# Allow frontend to access backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, change this to your specific domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class TickerRequest(BaseModel):
    ticker: str
    epochs: int = 10
    lookback_days: int = 60

@app.post("/api/predict")
async def predict_stock(request: TickerRequest):
    ticker = request.ticker.upper()
    lookback = request.lookback_days
    epochs = request.epochs
    
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=3*365)).strftime("%Y-%m-%d")
    
    try:
        # 1. Fetch Data
        df = load_stock_data(ticker, start_date, end_date)
        if df.empty:
            raise HTTPException(status_code=404, detail="Ticker not found or no data available.")
        
        # Format historical data for chart
        historical_dates = df.index.strftime('%Y-%m-%d').tolist()
        historical_prices = df['Close'].values.flatten().tolist()
        
        # 2. Process and Train
        X, y, scaler, scaled_data = prepare_data(df, lookback)
        
        # Quick train-test split for backtest line
        split_idx = int(len(X) * 0.8)
        X_train, y_train = X[:split_idx], y[:split_idx]
        X_test = X[split_idx:]
        
        model = build_lstm_model((X_train.shape[1], 1))
        model.fit(X_train, y_train, batch_size=32, epochs=epochs, verbose=0)
        
        # 3. Generate Backtest predictions
        test_preds = model.predict(X_test)
        test_preds = scaler.inverse_transform(test_preds).flatten().tolist()
        test_dates = df.index[lookback + split_idx:].strftime('%Y-%m-%d').tolist()
        
        # 4. Predict Tomorrow
        last_window = scaled_data[-lookback:]
        X_input = np.reshape(np.array([last_window]), (1, lookback, 1))
        
        tomorrow_scaled = model.predict(X_input)
        tomorrow_pred = float(scaler.inverse_transform(tomorrow_scaled)[0][0])
        
        # --- FIXED STEP: Robust conversion from Pandas Series/DataFrame to single float ---
        last_actual_val = df['Close'].iloc[-1]
        
        if hasattr(last_actual_val, "values"):
            last_actual = float(last_actual_val.values[0])
        elif isinstance(last_actual_val, (pd.Series, np.ndarray)):
            last_actual = float(last_actual_val[0])
        else:
            last_actual = float(last_actual_val)
        # ---------------------------------------------------------------------------------
        
        return {
            "ticker": ticker,
            "last_actual_price": round(last_actual, 2),
            "predicted_price": round(tomorrow_pred, 2),
            "price_change": round(tomorrow_pred - last_actual, 2),
            "historical": {"dates": historical_dates, "prices": historical_prices},
            "backtest": {"dates": test_dates, "predictions": test_preds}
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))