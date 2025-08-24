# classifier.py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------
# Utilities
# -------------------------
def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def prep_numeric(df):
    dfn = df.select_dtypes(include=[np.number]).copy()
    dfn = dfn.dropna(axis=1, how="all").dropna(axis=0, how="any")
    dfn = dfn.loc[:, ~dfn.columns.duplicated()]
    return dfn

def state_to_cpu(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k,v in state.items()}

# -------------------------
# Models
# -------------------------
class LogisticModel(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, 1)
    def forward(self, x):
        return self.linear(x)  # output shape [batch,1] for BCEWithLogitsLoss

class MLP(nn.Module):
    def __init__(self, in_dim:int, out_dim:int, hidden:int=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim)
        )
    def forward(self, x):
        return self.net(x)

# -------------------------
# Local training
# -------------------------
def train_local_logistic(X: np.ndarray, y: np.ndarray, init_state=None,
                         epochs=3, batch=64, lr=1e-2, seed=0):
    set_seed(seed)
    model = LogisticModel(X.shape[1]).to(device)
    if init_state:
        model.load_state_dict(init_state)
    opt = optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    X_t = torch.tensor(X, dtype=torch.float32, device=device)
    y_t = torch.tensor(y.reshape(-1,1), dtype=torch.float32, device=device)  # shape [batch,1]
    for _ in range(epochs):
        perm = np.random.permutation(len(X))
        for i in range(0, len(X), batch):
            idx = perm[i:i+batch]
            xb = X_t[idx]; yb = y_t[idx]
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
    return state_to_cpu(model.state_dict())

def train_local_mlp(X: np.ndarray, y: np.ndarray, init_state=None,
                    epochs=3, batch=64, lr=1e-3, seed=0, n_classes=2, hidden=128):
    set_seed(seed)
    model = MLP(X.shape[1], n_classes, hidden=hidden).to(device)
    if init_state:
        model.load_state_dict(init_state)
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    X_t = torch.tensor(X, dtype=torch.float32, device=device)
    y_t = torch.tensor(y.astype(int), dtype=torch.long, device=device)
    for _ in range(epochs):
        perm = np.random.permutation(len(X))
        for i in range(0, len(X), batch):
            idx = perm[i:i+batch]
            xb = X_t[idx]; yb = y_t[idx]
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
    return state_to_cpu(model.state_dict())

# -------------------------
# Evaluation
# -------------------------
def eval_model_state(state, X, y, model_type, n_classes):
    if model_type.startswith("Logistic"):
        model = LogisticModel(X.shape[1]).to(device)
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor(X, dtype=torch.float32, device=device)).cpu().numpy()
            probs = 1/(1+np.exp(-logits))
            preds = (probs>=0.5).astype(int).flatten()
    else:
        model = MLP(X.shape[1], n_classes).to(device)
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor(X, dtype=torch.float32, device=device)).cpu().numpy()
            preds = np.argmax(logits, axis=1)
            probs = None

    # Metrics
    acc = (preds==y).mean()
    classes = np.unique(y)
    precisions, recalls, f1s = [], [], []
    for c in classes:
        tp = int(((preds==c)&(y==c)).sum())
        fp = int(((preds==c)&(y!=c)).sum())
        fn = int(((preds!=c)&(y==c)).sum())
        prec = tp/(tp+fp) if (tp+fp)>0 else 0.0
        rec = tp/(tp+fn) if (tp+fn)>0 else 0.0
        f1 = (2*prec*rec)/(prec+rec) if (prec+rec)>0 else 0.0
        precisions.append(prec); recalls.append(rec); f1s.append(f1)

    # Confusion matrix
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for i, gt in enumerate(classes):
        for j, predc in enumerate(classes):
            cm[i,j] = int(((y==gt)&(preds==predc)).sum())

    return {"acc":float(acc), "prec_macro":float(np.mean(precisions)),
            "rec_macro":float(np.mean(recalls)), "f1_macro":float(np.mean(f1s)),
            "confusion":(classes, cm)}
