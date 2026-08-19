"""
Baseline: Deep Learning LSTM

A sequence-to-sequence model using rolling windows of log returns to
predict the crash labels. This validates whether the quantum walker
adds value beyond standard deep learning time-series models.
"""

import os
import sys
import numpy as np
import pandas as pd
import warnings

_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.classical.baseline_metrics import compute_benchmarks

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    warnings.warn("PyTorch not found. LSTM baseline will not run.")

class LSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0
        )
        self.fc = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x shape: (batch, seq_len, features)
        out, (h_n, c_n) = self.lstm(x)
        # Use last hidden state
        last_out = out[:, -1, :]
        return self.sigmoid(self.fc(last_out))

def run_lstm_baseline(
    log_ret: pd.DataFrame,
    spx: pd.Series,
    T_window: int = 252,
    epochs: int = 20,
    batch_size: int = 32
) -> dict:
    """
    Run LSTM baseline using walk-forward validation.
    """
    if not TORCH_AVAILABLE:
        return {"model": "LSTM (PyTorch)", "error": "PyTorch not installed"}
        
    print("Running LSTM Baseline (this may take a few minutes)...")
    
    # We need to construct supervised sequences
    # Input: (T_window, N)
    # Target: label at T_window
    
    from src.classical.baseline_metrics import identify_crash_periods
    labels = identify_crash_periods(spx)
    
    # Align labels with returns
    labels = labels.reindex(log_ret.index, method='ffill').fillna(0)
    
    ret_values = log_ret.values
    lab_values = labels.values
    dates = log_ret.index
    
    X, y, eval_dates = [], [], []
    for i in range(len(ret_values) - T_window):
        X.append(ret_values[i:i+T_window])
        y.append(lab_values[i+T_window])
        eval_dates.append(dates[i+T_window])
        
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32).reshape(-1, 1)
    
    # We will do a 70-30 train-test split (walk-forward chronological)
    split_idx = int(len(X) * 0.7)
    
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    test_dates = eval_dates[split_idx:]
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    train_dataset = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    model = LSTMClassifier(
        input_size=log_ret.shape[1],
        hidden_size=64,
        num_layers=2
    ).to(device)
    
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Train
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
    # Evaluate
    model.eval()
    with torch.no_grad():
        X_test_tensor = torch.tensor(X_test).to(device)
        preds = model(X_test_tensor).cpu().numpy().flatten()
        
    # We now have predictions (probabilities) for the test set.
    # To benchmark this like the others, we will create a DataFrame
    df_preds = pd.DataFrame({"lstm_prob": preds}, index=test_dates)
    
    bench = compute_benchmarks(
        df_preds,
        spx,
        mixing_time_col="lstm_prob",
        model_name="LSTM Baseline",
        direction="above",
        threshold_method="percentile_85"
    )
    
    return bench

if __name__ == "__main__":
    data_path = os.path.join(PROJECT_ROOT, "data", "processed", "clean_log_returns.csv")
    spx_path = os.path.join(PROJECT_ROOT, "data", "processed", "clean_nifty_index.csv")
    
    log_ret = pd.read_csv(data_path, index_col=0, parse_dates=True)
    spx = pd.read_csv(spx_path, index_col=0, parse_dates=True).squeeze()
    
    bench = run_lstm_baseline(log_ret, spx)
    print("\nLSTM Baseline Results:")
    print(pd.DataFrame([bench]).T)
