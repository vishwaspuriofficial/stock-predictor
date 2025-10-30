"""
Walmart Stock Predictor - Streamlit App
Automated daily prediction with manual training option
Includes embedded scheduler that runs in background
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import os
import json
import threading
import schedule
import time

from data_handler import StockDataHandler
from prediction_tracker import PredictionTracker
from model import StockPredictor, DirectionClassifier

# Page configuration
st.set_page_config(
    page_title="Walmart Stock Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS
st.markdown("""
    <style>
    .main {padding: 1rem 2rem;}
    
    /* High-contrast metric tiles for dark theme */
    [data-testid="stMetric"] {
        background: #0f172a;            /* slate-900 */
        border: 1px solid #334155;      /* slate-700 */
        border-radius: 12px;
        padding: 16px 20px;
        color: #e5e7eb;                 /* zinc-200 */
    }
    [data-testid="stMetricLabel"] {
        color: #93c5fd !important;      /* sky-300 */
        font-weight: 600;
    }
    [data-testid="stMetricValue"] {
        color: #f8fafc !important;      /* slate-50 */
        font-weight: 800;
        font-size: 1.8rem;
    }
    [data-testid="stMetricDelta"] { font-weight: 600; }

    h1 {color: #60a5fa; padding-bottom: 10px;}
    .prediction-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 25px;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin: 20px 0;
        box-shadow: 0 8px 20px rgba(0,0,0,0.25);
    }
    .prediction-card h2 {color: white; margin: 0;}
    .prediction-card .price {font-size: 48px; font-weight: bold; margin: 10px 0;}
    
    /* Info boxes with stronger contrast */
    .info-box {
        background-color: #0b1220;      /* deep navy */
        color: #e5e7eb;
        padding: 16px;
        border-radius: 10px;
        border-left: 5px solid #3b82f6; /* blue-500 */
        margin: 10px 0;
        box-shadow: inset 0 0 0 1px #1f2937;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    """Load trained models if available"""
    price_model = StockPredictor(sequence_length=60, n_features=14)
    direction_model = DirectionClassifier(sequence_length=60, n_features=14)
    
    models_exist = os.path.exists('models/stock_predictor.keras') and \
                   os.path.exists('models/direction_classifier.keras')
    
    if models_exist:
        try:
            price_model.load_model('models/stock_predictor.keras')
            direction_model.load_model('models/direction_classifier.keras')
            return price_model, direction_model, True
        except Exception as e:
            st.error(f"Error loading models: {e}")
            return price_model, direction_model, False
    
    return price_model, direction_model, False


@st.cache_data(ttl=1800)  # Cache for 30 minutes
def load_stock_data():
    """Load and process stock data"""
    data_handler = StockDataHandler(ticker='WMT')
    df = data_handler.fetch_data()
    if df is None or df.empty:
        raise ValueError("Failed to fetch stock data")
    df = data_handler.engineer_features(df)
    return df, data_handler


def create_stock_chart(df, days=90):
    """Create candlestick chart with volume"""
    df_subset = df.tail(days).copy()
    
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.7, 0.3],
        subplot_titles=('WMT Stock Price', 'Volume')
    )
    
    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=df_subset.index,
            open=df_subset['Open'],
            high=df_subset['High'],
            low=df_subset['Low'],
            close=df_subset['Close'],
            name='Price'
        ),
        row=1, col=1
    )
    
    # Moving averages
    for ma, color in [('MA7', 'orange'), ('MA21', 'blue'), ('MA50', 'green')]:
        if ma in df_subset.columns:
            fig.add_trace(
                go.Scatter(
                    x=df_subset.index,
                    y=df_subset[ma],
                    name=ma,
                    line=dict(color=color, width=1)
                ),
                row=1, col=1
            )
    
    # Volume bars
    colors = ['red' if close < open else 'green' 
              for close, open in zip(df_subset['Close'], df_subset['Open'])]
    
    fig.add_trace(
        go.Bar(
            x=df_subset.index,
            y=df_subset['Volume'],
            name='Volume',
            marker_color=colors,
            showlegend=False
        ),
        row=2, col=1
    )
    
    fig.update_layout(
        height=600,
        xaxis_rangeslider_visible=False,
        hovermode='x unified',
        template='plotly_white'
    )
    
    fig.update_xaxes(title_text="Date", row=2, col=1)
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    
    return fig


def train_models_flow(data_handler, price_model, direction_model):
    """Train models with progress indicators"""
    with st.spinner("🔄 Preparing training data..."):
        df = data_handler.fetch_data()
        df = data_handler.engineer_features(df)
        (
            X_train,
            y_train_price,
            X_test,
            y_test_price,
            y_train_dir,
            y_test_dir,
        ) = data_handler.prepare_sequences(df, train_ratio=0.8)
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Train price model
    status_text.text("🎯 Training price prediction model...")
    price_model.build_model()
    price_history = price_model.train(X_train, y_train_price, X_test, y_test_price, epochs=30, batch_size=32)
    progress_bar.progress(50)
    
    # Train direction model
    status_text.text("🎯 Training direction classifier...")
    direction_model.build_model()
    dir_history = direction_model.train(X_train, y_train_dir, X_test, y_test_dir, epochs=30, batch_size=32)
    progress_bar.progress(100)
    
    # Save models
    status_text.text("💾 Saving models...")
    price_model.save_model('models/stock_predictor.keras')
    direction_model.save_model('models/direction_classifier.keras')
    data_handler.save_scalers('models')
    
    progress_bar.empty()
    status_text.empty()
    
    return price_history, dir_history


def make_prediction(data_handler, price_model, direction_model):
    """Generate prediction for next trading day"""
    df = data_handler.fetch_data()
    df = data_handler.engineer_features(df)
    
    # Latest sequence according to current scalers
    last_sequence = data_handler.prepare_latest_sequence(df)
    
    # Predict (price comes out scaled)
    predicted_price_scaled = price_model.predict(last_sequence)
    predicted_direction = direction_model.predict(last_sequence)
    
    predicted_price = data_handler.inverse_transform_price(predicted_price_scaled.squeeze())
    
    return predicted_price, int(predicted_direction[0][0])


def daily_prediction_job():
    """
    Daily automated job:
    1. Verify yesterday's prediction
    2. Fetch latest data
    3. Retrain models with updated data
    4. Generate tomorrow's prediction
    5. Log results
    """
    print("\n" + "=" * 70)
    print(f"🤖 AUTOMATED PREDICTION JOB - {datetime.now().strftime('%Y-%m-%d %I:%M %p')}")
    print("=" * 70)
    
    try:
        # Initialize components
        data_handler = StockDataHandler(ticker='WMT', sequence_length=60)
        price_model = StockPredictor(sequence_length=60, n_features=14)
        direction_model = DirectionClassifier(sequence_length=60, n_features=14)
        tracker = PredictionTracker()
        
        # Step 1: Verify yesterday's prediction
        print("\n📊 Step 1: Verifying yesterday's prediction...")
        verified_count = tracker.verify_predictions()
        if verified_count > 0:
            print(f"   ✅ Verified {verified_count} prediction(s)")
            accuracy = tracker.calculate_accuracy()
            print(f"   📈 Current accuracy: {accuracy:.2f}%")
        else:
            print("   ℹ️  No predictions to verify yet")
        
        # Step 2: Fetch latest data
        print("\n📥 Step 2: Fetching latest stock data...")
        df = data_handler.fetch_data()
        df = data_handler.engineer_features(df)
        latest_close = df['Close'].iloc[-1]
        print(f"   💹 Latest close: ${latest_close:.2f}")
        print(f"   📅 Data up to: {df.index[-1].strftime('%Y-%m-%d')}")
        
        # Step 3: Retrain models
        print("\n🎯 Step 3: Retraining models with latest data...")
        (
            X_train,
            y_train_price,
            X_test,
            y_test_price,
            y_train_dir,
            y_test_dir,
        ) = data_handler.prepare_sequences(df, train_ratio=0.8)
        
        # Train price model
        print("   🔄 Training price predictor...")
        price_model.build_model()
        price_model.train(X_train, y_train_price, X_test, y_test_price, epochs=20, batch_size=32, verbose=0)
        price_model.save_model('models/stock_predictor.keras')
        
        # Train direction model
        print("   🔄 Training direction classifier...")
        direction_model.build_model()
        direction_model.train(X_train, y_train_dir, X_test, y_test_dir, epochs=20, batch_size=32, verbose=0)
        direction_model.save_model('models/direction_classifier.keras')
        
        # Save scalers
        data_handler.save_scalers('models')
        print("   ✅ Models retrained and saved")
        
        # Step 4: Generate tomorrow's prediction
        print("\n🔮 Step 4: Generating tomorrow's prediction...")
        last_sequence = data_handler.prepare_latest_sequence(df)
        
        predicted_price_scaled = price_model.predict(last_sequence)
        predicted_direction = direction_model.predict(last_sequence)
        
        predicted_price = data_handler.inverse_transform_price(predicted_price_scaled.squeeze())
        direction = int(predicted_direction[0][0])
        direction_text = "UP 📈" if direction == 1 else "DOWN 📉"
        
        print(f"   💰 Predicted price: ${predicted_price:.2f}")
        print(f"   🎯 Predicted direction: {direction_text}")
        
        # Step 5: Log prediction
        print("\n📝 Step 5: Logging prediction...")
        tracker.log_prediction(
            date=datetime.now().strftime('%Y-%m-%d'),
            predicted_price=predicted_price,
            predicted_direction=direction
        )
        print("   ✅ Prediction logged")
        
        print("\n" + "=" * 70)
        print("✅ DAILY JOB COMPLETED SUCCESSFULLY")
        print(f"⏰ Next run: Tomorrow at 4:30 PM EST")
        print("=" * 70 + "\n")
        
    except Exception as e:
        print(f"\n❌ ERROR in daily job: {str(e)}")
        import traceback
        traceback.print_exc()
        print("=" * 70 + "\n")


def run_scheduler_background():
    """Run the scheduler in a background thread"""
    # Schedule daily at 4:30 PM EST
    schedule.every().day.at("16:30").do(daily_prediction_job)
    
    print("\n🤖 Background scheduler started")
    print("⏰ Next prediction job: Daily at 4:30 PM EST\n")
    
    while True:
        schedule.run_pending()
        time.sleep(60)  # Check every minute


def initialize_scheduler():
    """Start the scheduler in a daemon thread (runs once per session)"""
    if 'scheduler_started' not in st.session_state:
        scheduler_thread = threading.Thread(target=run_scheduler_background, daemon=True)
        scheduler_thread.start()
        st.session_state.scheduler_started = True


def main():
    # Start background scheduler
    initialize_scheduler()
    
    # Header
    st.title("📈 Walmart Stock Predictor")
    st.markdown("**Automated AI-powered stock prediction with daily updates**")
    
    # Show scheduler status in sidebar
    with st.sidebar:
        st.success("🤖 Auto-scheduler running")
        st.caption("Next prediction: 4:30 PM EST daily")
    
    # Load data
    try:
        df, data_handler = load_stock_data()
    except Exception as e:
        st.error(f"❌ Failed to load stock data: {e}")
        st.stop()
    
    # Load models
    price_model, direction_model, models_loaded = load_models()
    
    # Ensure scalers are available when models are loaded
    scalers_loaded = False
    if models_loaded:
        try:
            data_handler.load_scalers('models')
            scalers_loaded = True
        except Exception:
            scalers_loaded = False
    
    # Current stats
    latest = df.iloc[-1]
    prev = df.iloc[-2]
    change = latest['Close'] - prev['Close']
    change_pct = (change / prev['Close']) * 100
    
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Current Price", f"${latest['Close']:.2f}", f"{change:+.2f} ({change_pct:+.2f}%)")
    with col2:
        st.metric("Volume", f"{latest['Volume']:,.0f}")
    with col3:
        st.metric("Day High", f"${latest['High']:.2f}")
    with col4:
        st.metric("Day Low", f"${latest['Low']:.2f}")
    with col5:
        st.metric("RSI", f"{latest['RSI']:.1f}" if 'RSI' in latest else "N/A")
    
    st.markdown("---")
    
    # Prediction section
    col_pred, col_train = st.columns([3, 1])
    
    with col_pred:
        st.subheader("🔮 Next Day Prediction")
        
        if models_loaded and scalers_loaded:
            try:
                predicted_price, direction = make_prediction(data_handler, price_model, direction_model)
                direction_emoji = "📈" if direction == 1 else "📉"
                direction_text = "UP" if direction == 1 else "DOWN"
                
                st.markdown(f"""
                <div class="prediction-card">
                    <h2>Tomorrow's Predicted Price</h2>
                    <div class="price">${predicted_price:.2f}</div>
                    <h3>{direction_emoji} Direction: {direction_text}</h3>
                    <p>Last updated: {datetime.now().strftime('%Y-%m-%d %I:%M %p')}</p>
                </div>
                """, unsafe_allow_html=True)
                
            except Exception as e:
                st.error(f"Error generating prediction: {e}")
                st.info("💡 Try training the model first using the button on the right.")
        else:
            st.markdown("""
            <div class="info-box">
                <h3>⚠️ Model/Scalers Not Ready</h3>
                <p>Click the "Train Model" button to train the model and fit scalers, or wait for the daily auto-update.</p>
            </div>
            """, unsafe_allow_html=True)
    
    with col_train:
        st.subheader("🎯 Model Control")
        if st.button("🚀 Train Model", type="primary"):
            with st.spinner("Training in progress..."):
                try:
                    train_models_flow(data_handler, price_model, direction_model)
                    st.success("✅ Models trained successfully!")
                    st.balloons()
                    st.cache_resource.clear()
                    st.rerun()
                except Exception as e:
                    st.error(f"Training failed: {e}")
        
        st.markdown("""
        <div class="info-box" style="background-color: #0f172a;">
            <strong>📅 Auto-Update Schedule</strong><br>
            <small>Daily at 4:30 PM EST</small><br>
            <small>(30 min after market close)</small>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Stock chart
    st.subheader("📊 Stock Price History")
    days_to_show = st.slider("Days to display", 30, 365, 90)
    fig = create_stock_chart(df, days_to_show)
    st.plotly_chart(fig, width='stretch')
    
    st.markdown("---")
    
    # Prediction history
    st.subheader("📝 Prediction History")
    tracker = PredictionTracker()
    
    if len(tracker.history) > 0:
        history_df = tracker.history.copy()
        history_df['Prediction Date'] = pd.to_datetime(history_df['date'])
        history_df['Predicted Price'] = history_df['predicted_price'].apply(lambda x: f"${x:.2f}")
        history_df['Actual Price'] = history_df['actual_price'].apply(
            lambda x: f"${x:.2f}" if pd.notna(x) else "Pending"
        )
        history_df['Difference'] = history_df.apply(
            lambda row: f"${row['actual_price'] - row['predicted_price']:.2f}" 
            if pd.notna(row['actual_price']) else "Pending",
            axis=1
        )
        history_df['Error %'] = history_df.apply(
            lambda row: f"{abs((row['actual_price'] - row['predicted_price']) / row['actual_price'] * 100):.2f}%" 
            if pd.notna(row['actual_price']) else "Pending",
            axis=1
        )
        history_df['Direction'] = history_df['predicted_direction'].apply(
            lambda x: "📈 UP" if x == 1 else "📉 DOWN"
        )
        
        display_df = history_df[['Prediction Date', 'Predicted Price', 'Actual Price', 
                                 'Difference', 'Error %', 'Direction']].tail(20)
        
        st.dataframe(display_df, width='stretch')
        
        # Quick stats
        verified = history_df[history_df['actual_price'].notna()]
        if len(verified) > 0:
            avg_error = verified.apply(
                lambda row: abs((row['actual_price'] - row['predicted_price']) / row['actual_price'] * 100),
                axis=1
            ).mean()
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Predictions", len(history_df))
            with col2:
                st.metric("Verified Predictions", len(verified))
            with col3:
                st.metric("Avg. Error", f"{avg_error:.2f}%")
    else:
        st.info("📭 No prediction history yet. Predictions will be logged automatically after training.")


if __name__ == "__main__":
    main()
