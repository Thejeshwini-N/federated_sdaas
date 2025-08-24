# federated_server.py
import numpy as np
from typing import List, Tuple
from classifier import train_local_logistic, train_local_mlp, eval_model_state, state_to_cpu, LogisticModel, MLP

# -------------------------
# Utils
# -------------------------
def split_clients_idx(n:int, k:int, seed:int) -> List[np.ndarray]:
    np.random.seed(seed)
    idx = np.random.permutation(n)
    return [np.array(p) for p in np.array_split(idx, k)]

def compute_client_stats(x: np.ndarray):
    mean = x.mean(axis=0)
    std = x.std(axis=0, ddof=1)
    std[std==0] = 1.0
    return mean, std

def fedavg(states: List[Tuple[int, dict]]):
    total = sum(n for n,_ in states)
    keys = list(states[0][1].keys())
    out = {}
    for k in keys:
        acc = None
        for n, sd in states:
            w = n/total
            t = sd[k]
            acc = t*w if acc is None else acc+t*w
        out[k] = acc
    return out

# -------------------------
# Federated server
# -------------------------
class FederatedServer:
    def __init__(self, X_train, y_train, X_val, y_val,
                 model_type="MLP", num_clients=5, samples_per_client=500,
                 client_drift_pct=10, rounds=10, local_epochs=3, batch_size=64,
                 lr=1e-3, seed=42, n_classes=2, hidden=128):
        self.X_train, self.y_train = X_train, y_train
        self.X_val, self.y_val = X_val, y_val
        self.model_type = model_type
        self.num_clients = num_clients
        self.samples_per_client = samples_per_client
        self.client_drift_pct = client_drift_pct
        self.rounds = rounds
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.n_classes = n_classes
        self.hidden = hidden

    def train_local(self, X, y, init_state=None, seed_shift=0):
        if self.model_type.startswith("Logistic"):
            return train_local_logistic(X, y, init_state, self.local_epochs, self.batch_size, self.lr, seed=self.seed+seed_shift)
        else:
            return train_local_mlp(X, y, init_state, self.local_epochs, self.batch_size, self.lr, seed=self.seed+seed_shift,
                                   n_classes=self.n_classes, hidden=self.hidden)

    def train(self, progress_callback=None):
        # split clients
        parts = split_clients_idx(len(self.X_train), self.num_clients, self.seed)
        client_data = []
        mean, std = compute_client_stats(self.X_train)
        for p in parts:
            Xi, yi = self.X_train[p], self.y_train[p]
            if len(Xi) > self.samples_per_client:
                perm = np.random.permutation(len(Xi))[:self.samples_per_client]
                Xi, yi = Xi[perm], yi[perm]
            if self.client_drift_pct>0:
                shift = np.random.uniform(-self.client_drift_pct/100.0, self.client_drift_pct/100.0, size=Xi.shape[1])*std
                Xi = Xi + shift
            client_data.append((Xi, yi))

        # init global model
        if self.model_type.startswith("Logistic"):
            init_model = LogisticModel(self.X_train.shape[1])
        else:
            init_model = MLP(self.X_train.shape[1], self.n_classes, hidden=self.hidden)
        global_state = state_to_cpu(init_model.state_dict())

        history = []
        for r in range(1, self.rounds+1):
            local_states = []
            for i, (Xi, yi) in enumerate(client_data):
                stt = self.train_local(Xi, yi, init_state=global_state, seed_shift=r+i)
                local_states.append((len(Xi), stt))
            global_state = fedavg(local_states)

            # evaluate
            res = eval_model_state(global_state, self.X_val, self.y_val, self.model_type, self.n_classes)
            history.append({"round":r, "acc":res["acc"], "f1_macro":res["f1_macro"],
                            "prec":res["prec_macro"], "rec":res["rec_macro"]})
            if progress_callback:
                progress_callback(r, self.rounds, res)

        final = eval_model_state(global_state, self.X_val, self.y_val, self.model_type, self.n_classes)
        return {"global_state":global_state, "history":history, "final":final}
