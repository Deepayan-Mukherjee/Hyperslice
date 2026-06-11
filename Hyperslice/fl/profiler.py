

from __future__ import annotations

import copy
from collections import OrderedDict
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn


class DemandPredictor(nn.Module):
    

    def __init__(self, input_dim: int = 1, hidden_dim: int = 16) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]  # (batch, hidden_dim)
        pred = self.fc(last_hidden)  # (batch, 1)
        return pred


class LocalTrainer:
    """Per-user local trainer for the federated learning protocol.

    Each user/device has its own DemandPredictor instance that is trained
    on its local demand history during FL rounds.

    """

    def __init__(self, history_len: int = 20, device: str = "cpu") -> None:
        self.history_len = history_len
        self.device = device
        self.model = DemandPredictor(input_dim=1, hidden_dim=16).to(device)

    def train(self, history: Sequence[float], lr: float, epochs: int) -> float:
        """Train the local model on sliding-window pairs from demand history.
        """
        hist = list(history)
        if len(hist) < 3:
            return 0.0

        # Build sliding-window dataset: input = hist[i:i+w], target = hist[i+w]
        window = max(2, len(hist) - 1)
        xs, ys = [], []
        for i in range(len(hist) - window):
            xs.append(hist[i : i + window])
            ys.append(hist[i + window])
        if len(xs) == 0:
            # Fallback: use all but last as input, last as target
            xs.append(hist[:-1])
            ys.append(hist[-1])

        # Pad / truncate to uniform length
        seq_len = max(len(s) for s in xs)
        x_arr = np.zeros((len(xs), seq_len, 1), dtype=np.float32)
        for i, seq in enumerate(xs):
            for j, v in enumerate(seq):
                x_arr[i, j, 0] = v
        y_arr = np.array(ys, dtype=np.float32).reshape(-1, 1)

        x_t = torch.tensor(x_arr, dtype=torch.float32, device=self.device)
        y_t = torch.tensor(y_arr, dtype=torch.float32, device=self.device)

        optimiser = torch.optim.SGD(self.model.parameters(), lr=lr)
        criterion = nn.MSELoss()

        self.model.train()
        loss_val = 0.0
        for _ in range(epochs):
            optimiser.zero_grad()
            pred = self.model(x_t)
            loss = criterion(pred, y_t)
            loss.backward()
            optimiser.step()
            loss_val = loss.item()

        return loss_val

    def predict(self, history: Sequence[float]) -> float:
        """Predict next-slot demand from the current history.
        """
        hist = list(history)
        if len(hist) < 2:
            return 0.0

        x_arr = np.array(hist, dtype=np.float32).reshape(1, -1, 1)
        x_t = torch.tensor(x_arr, dtype=torch.float32, device=self.device)
        self.model.eval()
        with torch.no_grad():
            pred = self.model(x_t)
        return float(pred.item())

    def get_weights(self) -> OrderedDict:
        """Return a deep copy of model weights."""
        return copy.deepcopy(self.model.state_dict())

    def set_weights(self, state_dict: OrderedDict) -> None:
        """Load weights into the local model."""
        self.model.load_state_dict(copy.deepcopy(state_dict))


class FLProfiler:
    """Base-station FL orchestrator implementing FedAvg with personalisation.

    Maintains one LocalTrainer per user/device.  Each federated round:
      1. Distributes current global weights to all local models.
      2. Each local model trains on its own demand history.
      3. Averages updated weights via FedAvg.
      4. Distributes averaged weights back.
      5. One more local fine-tune round for personalisation.
    """

    def __init__(self, n_users: int, cfg: Any, device: str = "cpu") -> None:
        self.n_users = n_users
        self.cfg = cfg
        self.device = device
        self.trainers: List[LocalTrainer] = [
            LocalTrainer(history_len=cfg.fl_history_len, device=device)
            for _ in range(n_users)
        ]
        # Initialise global weights from first trainer
        self.global_weights: OrderedDict = self.trainers[0].get_weights()

    def federated_round(self, users: Sequence[Any]) -> None:
        """Execute one complete FedAvg round with personalisation.
        """
        n = min(len(users), len(self.trainers))

        # Step 1 — distribute global weights
        for i in range(n):
            self.trainers[i].set_weights(self.global_weights)

        # Step 2 — local training
        for i in range(n):
            history = list(users[i].demand_history)
            self.trainers[i].train(
                history, lr=self.cfg.fl_lr, epochs=self.cfg.fl_local_epochs
            )

        # Step 3 — FedAvg aggregation
        self._fedavg(n)

        # Step 4 — distribute averaged weights
        for i in range(n):
            self.trainers[i].set_weights(self.global_weights)

        # Step 5 — one personalisation fine-tune round
        for i in range(n):
            history = list(users[i].demand_history)
            self.trainers[i].train(history, lr=self.cfg.fl_lr, epochs=1)

    def _fedavg(self, n: int) -> None:
        """Average local model weights (uniform weighting)."""
        avg_state: Dict[str, torch.Tensor] = {}
        for key in self.global_weights:
            tensors = [self.trainers[i].get_weights()[key].float() for i in range(n)]
            avg_state[key] = torch.stack(tensors).mean(dim=0)
        self.global_weights = OrderedDict(avg_state)

    def get_predictions(self, users: Sequence[Any]) -> np.ndarray:
        """Return per-user next-slot demand predictions, normalised to [0, 1].
        """
        n = min(len(users), len(self.trainers))
        preds = np.zeros(self.n_users, dtype=np.float32)
        for i in range(n):
            history = list(users[i].demand_history)
            raw = self.trainers[i].predict(history)
            preds[i] = raw
        # Normalise to [0, 1]
        max_val = preds.max()
        if max_val > 1e-9:
            preds = preds / max_val
        preds = np.clip(preds, 0.0, 1.0).astype(np.float32)
        return preds
