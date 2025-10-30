"""
Prediction Tracker Module
Tracks daily predictions, verifies accuracy, and logs performance metrics
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import json


class PredictionTracker:
    def __init__(self, predictions_file='predictions/prediction_history.csv',
                 metrics_file='predictions/metrics.json'):
        """
        Initialize the prediction tracker
        
        Args:
            predictions_file (str): Path to store prediction history
            metrics_file (str): Path to store metrics
        """
        self.predictions_file = predictions_file
        self.metrics_file = metrics_file
        
        # Create predictions directory if it doesn't exist
        os.makedirs(os.path.dirname(predictions_file), exist_ok=True)
        
        # Load or create prediction history
        self.load_history()
        
    def load_history(self):
        """Load existing prediction history or create new dataframe"""
        if os.path.exists(self.predictions_file):
            self.history = pd.read_csv(self.predictions_file)
            self.history['date'] = pd.to_datetime(self.history['date'])
        else:
            self.history = pd.DataFrame(columns=[
                'date',
                'predicted_price',
                'predicted_direction',
                'actual_price',
                'verified'
            ])
    
    def log_prediction(self, date, predicted_price, predicted_direction):
        """
        Log a new prediction
        
        Args:
            date (str or datetime): Prediction date (YYYY-MM-DD)
            predicted_price (float): Predicted price
            predicted_direction (int): Predicted direction (1=up, 0=down)
        """
        if isinstance(date, str):
            date = datetime.strptime(date, '%Y-%m-%d')
        
        # Check if prediction for this date already exists
        existing = self.history[self.history['date'].dt.date == date.date()]
        
        if len(existing) > 0:
            print(f"Prediction for {date.date()} already exists. Skipping.")
            return
        
        new_prediction = {
            'date': date,
            'predicted_price': predicted_price,
            'predicted_direction': predicted_direction,
            'actual_price': np.nan,
            'verified': False
        }
        
        self.history = pd.concat([
            self.history,
            pd.DataFrame([new_prediction])
        ], ignore_index=True)
        
        self.save_history()
        print(f"✓ Prediction logged for {date.date()}")
    
    def verify_predictions(self):
        """
        Verify predictions by checking actual stock prices
        Fetches latest data and matches with prediction dates
        
        Returns:
            int: Number of predictions verified
        """
        from data_handler import StockDataHandler
        
        # Find unverified predictions
        unverified = self.history[self.history['verified'] == False].copy()
        
        if len(unverified) == 0:
            return 0
        
        # Fetch latest stock data
        try:
            data_handler = StockDataHandler(ticker='WMT')
            df = data_handler.fetch_data()
            
            verified_count = 0
            for idx, row in unverified.iterrows():
                pred_date = row['date']
                
                # Check if actual price is available for this date
                if pred_date in df.index:
                    actual_price = df.loc[pred_date, 'Close']
                    
                    # Update history
                    self.history.at[idx, 'actual_price'] = actual_price
                    self.history.at[idx, 'verified'] = True
                    verified_count += 1
                    
                    print(f"✓ Verified {pred_date.date()}: Predicted ${row['predicted_price']:.2f}, Actual ${actual_price:.2f}")
            
            if verified_count > 0:
                self.save_history()
            
            return verified_count
            
        except Exception as e:
            print(f"Error verifying predictions: {e}")
            return 0
    
    def calculate_accuracy(self):
        """
        Calculate prediction accuracy percentage
        
        Returns:
            float: Accuracy percentage
        """
        verified = self.history[self.history['verified'] == True]
        if len(verified) == 0:
            return 0.0
        
        # Calculate average absolute percentage error
        errors = []
        for _, row in verified.iterrows():
            if pd.notna(row['actual_price']):
                error_pct = abs((row['actual_price'] - row['predicted_price']) / row['actual_price'] * 100)
                errors.append(error_pct)
        
        if len(errors) == 0:
            return 0.0
        
        avg_error = np.mean(errors)
        accuracy = max(0, 100 - avg_error)
        return accuracy
    
    def get_accuracy_metrics(self):
        """
        Calculate overall accuracy metrics
        
        Returns:
            dict: Dictionary containing various accuracy metrics
        """
        verified = self.history[self.history['verified'] == True]
        
        if len(verified) == 0:
            return {
                'total_predictions': 0,
                'verified_predictions': 0,
                'direction_accuracy': 0.0,
                'avg_price_error': 0.0,
                'avg_price_error_pct': 0.0,
                'recent_accuracy': 0.0,
                'total_correct': 0,
                'total_incorrect': 0
            }
        
        total_predictions = len(self.history)
        verified_predictions = len(verified)
        direction_correct = verified['direction_correct'].sum()
        direction_accuracy = (direction_correct / verified_predictions) * 100
        
        avg_price_error = verified['price_error'].mean()
        avg_price_error_pct = verified['price_error_pct'].mean()
        
        # Recent accuracy (last 30 predictions)
        recent = verified.tail(30)
        recent_accuracy = (recent['direction_correct'].sum() / len(recent)) * 100 if len(recent) > 0 else 0.0
        
        return {
            'total_predictions': total_predictions,
            'verified_predictions': verified_predictions,
            'direction_accuracy': direction_accuracy,
            'avg_price_error': avg_price_error,
            'avg_price_error_pct': avg_price_error_pct,
            'recent_accuracy': recent_accuracy,
            'total_correct': int(direction_correct),
            'total_incorrect': verified_predictions - int(direction_correct)
        }
    
    def update_metrics(self):
        """Update and save metrics to JSON file"""
        metrics = self.get_accuracy_metrics()
        metrics['last_updated'] = datetime.now().isoformat()
        
        with open(self.metrics_file, 'w') as f:
            json.dump(metrics, f, indent=4)
    
    def save_history(self):
        """Save prediction history to CSV"""
        self.history.to_csv(self.predictions_file, index=False)
    
    def get_recent_predictions(self, n=10):
        """
        Get recent predictions
        
        Args:
            n (int): Number of recent predictions to retrieve
            
        Returns:
            pd.DataFrame: Recent predictions
        """
        return self.history.tail(n).sort_values('prediction_date', ascending=False)
    
    def get_accuracy_over_time(self, window=30):
        """
        Calculate rolling accuracy over time
        
        Args:
            window (int): Rolling window size
            
        Returns:
            pd.DataFrame: Dataframe with rolling accuracy
        """
        verified = self.history[self.history['verified'] == True].copy()
        
        if len(verified) < window:
            return verified
        
        verified = verified.sort_values('verification_date')
        verified['rolling_accuracy'] = (
            verified['direction_correct']
            .rolling(window=window, min_periods=1)
            .mean() * 100
        )
        
        return verified
    
    def should_retrain(self, accuracy_threshold=60.0, min_predictions=10):
        """
        Determine if model should be retrained based on recent performance
        
        Args:
            accuracy_threshold (float): Minimum acceptable accuracy
            min_predictions (int): Minimum number of predictions needed
            
        Returns:
            bool: True if model should be retrained
        """
        verified = self.history[self.history['verified'] == True]
        
        if len(verified) < min_predictions:
            return False
        
        recent = verified.tail(20)
        recent_accuracy = (recent['direction_correct'].sum() / len(recent)) * 100
        
        return recent_accuracy < accuracy_threshold
