"""
Deep Learning Model Module for Stock Prediction
LSTM-based model for non-linear stock price prediction
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional, GRU
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
import numpy as np
import os
from datetime import datetime


class StockPredictor:
    def __init__(self, sequence_length=60, n_features=14):
        """
        Initialize the stock predictor model
        
        Args:
            sequence_length (int): Number of time steps in each sequence
            n_features (int): Number of features per time step
        """
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = None
        self.history = None
        
    def build_model(self, lstm_units=[128, 64, 32], dropout_rate=0.3):
        """
        Build a deep LSTM model with multiple layers
        
        Args:
            lstm_units (list): Number of units in each LSTM layer
            dropout_rate (float): Dropout rate for regularization
        """
        self.model = Sequential()
        
        # First LSTM layer with return sequences
        self.model.add(Bidirectional(
            LSTM(lstm_units[0], return_sequences=True),
            input_shape=(self.sequence_length, self.n_features)
        ))
        self.model.add(Dropout(dropout_rate))
        
        # Second LSTM layer
        if len(lstm_units) > 1:
            self.model.add(Bidirectional(
                LSTM(lstm_units[1], return_sequences=True)
            ))
            self.model.add(Dropout(dropout_rate))
        
        # Third LSTM layer (final, no return sequences)
        if len(lstm_units) > 2:
            self.model.add(LSTM(lstm_units[2], return_sequences=False))
            self.model.add(Dropout(dropout_rate))
        
        # Dense layers for final prediction
        self.model.add(Dense(32, activation='relu'))
        self.model.add(Dropout(dropout_rate / 2))
        self.model.add(Dense(16, activation='relu'))
        
        # Output layer
        self.model.add(Dense(1))
        
        # Compile model
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='huber',  # Huber loss is robust to outliers
            metrics=['mae', 'mse']
        )
        
        print("Model built successfully!")
        print(self.model.summary())
        
        return self.model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32):
        """
        Train the model
        
        Args:
            X_train (np.array): Training sequences
            y_train (np.array): Training targets
            X_val (np.array): Validation sequences
            y_val (np.array): Validation targets
            epochs (int): Number of training epochs
            batch_size (int): Batch size for training
            
        Returns:
            History object containing training history
        """
        if self.model is None:
            self.build_model()
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=7,
                min_lr=0.00001,
                verbose=1
            ),
            ModelCheckpoint(
                'models/best_model.h5',
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Create models directory if it doesn't exist
        os.makedirs('models', exist_ok=True)
        
        print(f"\nTraining model on {len(X_train)} samples...")
        print(f"Validation on {len(X_val)} samples...")
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        print("\nTraining completed!")
        
        return self.history
    
    def predict(self, X):
        """
        Make predictions
        
        Args:
            X (np.array): Input sequences
            
        Returns:
            np.array: Predicted values
        """
        if self.model is None:
            raise ValueError("Model not built or loaded!")
            
        return self.model.predict(X, verbose=0)
    
    def predict_next_day(self, latest_sequence):
        """
        Predict the next day's price
        
        Args:
            latest_sequence (np.array): Latest sequence of data
            
        Returns:
            float: Predicted price (scaled)
        """
        prediction = self.predict(latest_sequence)
        return prediction[0][0]
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate model performance
        
        Args:
            X_test (np.array): Test sequences
            y_test (np.array): Test targets
            
        Returns:
            dict: Evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not built or loaded!")
        
        results = self.model.evaluate(X_test, y_test, verbose=0)
        
        metrics = {
            'loss': results[0],
            'mae': results[1],
            'mse': results[2],
            'rmse': np.sqrt(results[2])
        }
        
        return metrics
    
    def save_model(self, path='models/stock_predictor.keras'):
        """
        Save the trained model
        
        Args:
            path (str): Path to save the model
        """
        if self.model is None:
            raise ValueError("No model to save!")
        
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save(path)
        print(f"Model saved to {path}")
    
    def load_model(self, path='models/stock_predictor.keras'):
        """
        Load a trained model
        
        Args:
            path (str): Path to the saved model
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found at {path}")
        
        self.model = load_model(path)
        print(f"Model loaded from {path}")
        
    def retrain(self, X_new, y_new, epochs=10, batch_size=32):
        """
        Retrain the model with new data (incremental learning)
        
        Args:
            X_new (np.array): New training sequences
            y_new (np.array): New training targets
            epochs (int): Number of training epochs
            batch_size (int): Batch size for training
        """
        if self.model is None:
            raise ValueError("Model not built or loaded!")
        
        print(f"Retraining model with {len(X_new)} new samples...")
        
        # Use a smaller learning rate for fine-tuning
        self.model.compile(
            optimizer=Adam(learning_rate=0.0001),
            loss='huber',
            metrics=['mae', 'mse']
        )
        
        history = self.model.fit(
            X_new, y_new,
            epochs=epochs,
            batch_size=batch_size,
            verbose=1
        )
        
        print("Retraining completed!")
        return history


class DirectionClassifier:
    """
    Separate classifier for predicting price direction (up/down)
    """
    def __init__(self, sequence_length=60, n_features=14):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = None
        
    def build_model(self):
        """Build a classification model for direction prediction"""
        self.model = Sequential()
        
        # LSTM layers
        self.model.add(Bidirectional(
            LSTM(64, return_sequences=True),
            input_shape=(self.sequence_length, self.n_features)
        ))
        self.model.add(Dropout(0.3))
        
        self.model.add(LSTM(32, return_sequences=False))
        self.model.add(Dropout(0.3))
        
        # Dense layers
        self.model.add(Dense(16, activation='relu'))
        self.model.add(Dropout(0.2))
        
        # Output layer (binary classification)
        self.model.add(Dense(1, activation='sigmoid'))
        
        # Compile
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
        """Train the direction classifier"""
        if self.model is None:
            self.build_model()
        
        callbacks = [
            EarlyStopping(
                monitor='val_accuracy',
                patience=10,
                restore_best_weights=True,
                verbose=1
            )
        ]
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def predict(self, X):
        """Predict direction (0 or 1)"""
        if self.model is None:
            raise ValueError("Model not built or loaded!")
        
        predictions = self.model.predict(X, verbose=0)
        return (predictions > 0.5).astype(int)
    
    def save_model(self, path='models/direction_classifier.keras'):
        """Save the classifier"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save(path)
    
    def load_model(self, path='models/direction_classifier.keras'):
        """Load the classifier"""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found at {path}")
        self.model = load_model(path)
