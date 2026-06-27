# backend/data_loader.py
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler

def load_stock_data(ticker, start_date, end_date):
    """Dynamically fetches stock data for any given ticker and flattens column layout."""
    df = yf.download(ticker, start=start_date, end=end_date)
    
    # FIX: If yfinance packages the table with a multi-level index layout, flatten it
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    elif len(df.columns) > 0 and isinstance(df.columns[0], tuple):
        df.columns = [col[0] for col in df.columns]
        
    return df

def prepare_data(df, lookback_days=60):
    """Extracts, scales, and creates sequential datasets for the LSTM."""
    # Ensure we are using a 1D array of Close prices
    data = df[['Close']].values.astype('float32')
    
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    
    X, y = [], []
    for i in range(lookback_days, len(scaled_data)):
        X.append(scaled_data[i - lookback_days:i, 0])
        y.append(scaled_data[i, 0])
        
    X, y = np.array(X), np.array(y)
    
    # Reshape for LSTM: [samples, time steps, features]
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))
    
    return X, y, scaler, scaled_data