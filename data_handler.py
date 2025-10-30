"""
Data Handler Module for Stock Predictor
Handles fetching, preprocessing, and feature engineering for Walmart stock data
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
import pickle
import os


class StockDataHandler:
    def __init__(self, ticker='WMT', sequence_length=60):
        """
        Initialize the data handler
        
        Args:
            ticker (str): Stock ticker symbol (default: WMT for Walmart)
            sequence_length (int): Number of days to look back for predictions
        """
        self.ticker = ticker
        self.sequence_length = sequence_length
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.feature_scaler = MinMaxScaler(feature_range=(0, 1))
        
    def fetch_data(self, start_date=None, end_date=None):
        """
        Fetch stock data from Yahoo Finance
        
        Args:
            start_date (str): Start date in 'YYYY-MM-DD' format
            end_date (str): End date in 'YYYY-MM-DD' format
            
        Returns:
            pd.DataFrame: Stock data with OHLCV columns
        """
        if start_date is None:
            # Default to 5 years of data
            start_date = (datetime.now() - timedelta(days=5*365)).strftime('%Y-%m-%d')
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')
            
        print(f"Fetching {self.ticker} data from {start_date} to {end_date}...")
        stock = yf.Ticker(self.ticker)
        df = stock.history(start=start_date, end=end_date)
        
        if df.empty:
            raise ValueError(f"No data found for {self.ticker}")
            
        return df
    
    def engineer_features(self, df):
        """
        Create technical indicators and features
        
        Args:
            df (pd.DataFrame): Raw stock data
            
        Returns:
            pd.DataFrame: Data with additional features
        """
        df = df.copy()
        
        # Moving averages
        df['MA7'] = df['Close'].rolling(window=7).mean()
        df['MA21'] = df['Close'].rolling(window=21).mean()
        df['MA50'] = df['Close'].rolling(window=50).mean()
        
        # Relative Strength Index (RSI)
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # MACD
        exp1 = df['Close'].ewm(span=12, adjust=False).mean()
        exp2 = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = exp1 - exp2
        df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
        
        # Volatility
        df['Volatility'] = df['Close'].rolling(window=10).std()
        
        # Price momentum
        df['Momentum'] = df['Close'] - df['Close'].shift(4)
        
        # Volume momentum
        df['Volume_MA'] = df['Volume'].rolling(window=20).mean()
        
        # Target: Next day's closing price
        df['Target'] = df['Close'].shift(-1)
        
        # Direction: 1 if price goes up, 0 if it goes down
        df['Direction'] = (df['Target'] > df['Close']).astype(int)
        
        # Drop NaN values
        df = df.dropna()
        
        return df
    
    def prepare_sequences(self, df, train_ratio=0.8):
        """
        Prepare sequences for LSTM training
        
        Args:
            df (pd.DataFrame): Processed dataframe with features
            train_ratio (float): Ratio of training data
            
        Returns:
            tuple: (X_train, y_train, X_test, y_test, y_train_direction, y_test_direction)
        """
        # Select features for training
        feature_columns = ['Open', 'High', 'Low', 'Close', 'Volume', 
                          'MA7', 'MA21', 'MA50', 'RSI', 'MACD', 
                          'Signal_Line', 'Volatility', 'Momentum', 'Volume_MA']
        
        # Ensure we have target and direction columns
        if 'Target' not in df.columns or 'Direction' not in df.columns:
            df = self.engineer_features(df)
        
        # Get feature data and targets
        features = df[feature_columns].values
        targets = df['Target'].values
        directions = df['Direction'].values
        
        # Normalize features
        features_scaled = self.feature_scaler.fit_transform(features)
        targets_scaled = self.scaler.fit_transform(targets.reshape(-1, 1))
        
        # Create sequences
        X, y, y_dir = [], [], []
        for i in range(self.sequence_length, len(features_scaled)):
            X.append(features_scaled[i-self.sequence_length:i])
            y.append(targets_scaled[i])
            y_dir.append(directions[i])
        
        X, y, y_dir = np.array(X), np.array(y), np.array(y_dir)
        
        # Split into train and test
        train_size = int(len(X) * train_ratio)
        
        X_train = X[:train_size]
        y_train = y[:train_size]
        y_train_direction = y_dir[:train_size]
        
        X_test = X[train_size:]
        y_test = y[train_size:]
        y_test_direction = y_dir[train_size:]
        
        return X_train, y_train, X_test, y_test, y_train_direction, y_test_direction
    
    def prepare_latest_sequence(self, df):
        """
        Prepare the latest sequence for prediction
        
        Args:
            df (pd.DataFrame): Full dataframe with features
            
        Returns:
            np.array: Sequence ready for prediction
        """
        feature_columns = ['Open', 'High', 'Low', 'Close', 'Volume', 
                          'MA7', 'MA21', 'MA50', 'RSI', 'MACD', 
                          'Signal_Line', 'Volatility', 'Momentum', 'Volume_MA']
        
        # Get last sequence_length days
        features = df[feature_columns].values[-self.sequence_length:]
        
        # Scale features
        features_scaled = self.feature_scaler.transform(features)
        
        # Reshape for prediction
        return features_scaled.reshape(1, self.sequence_length, len(feature_columns))
    
    def inverse_transform_price(self, scaled_price):
        """
        Convert scaled price back to actual price
        
        Args:
            scaled_price (float): Normalized price
            
        Returns:
            float: Actual price
        """
        return self.scaler.inverse_transform(scaled_price.reshape(-1, 1))[0][0]
    
    def save_scalers(self, path='models'):
        """Save scalers for later use"""
        os.makedirs(path, exist_ok=True)
        with open(f'{path}/scaler.pkl', 'wb') as f:
            pickle.dump(self.scaler, f)
        with open(f'{path}/feature_scaler.pkl', 'wb') as f:
            pickle.dump(self.feature_scaler, f)
    
    def load_scalers(self, path='models'):
        """Load previously saved scalers"""
        with open(f'{path}/scaler.pkl', 'rb') as f:
            self.scaler = pickle.load(f)
        with open(f'{path}/feature_scaler.pkl', 'rb') as f:
            self.feature_scaler = pickle.load(f)
