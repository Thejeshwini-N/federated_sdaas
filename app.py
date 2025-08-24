# app.py
import time
import numpy as np
import pandas as pd
import streamlit as st
from classifier import prep_numeric, set_seed, LogisticModel, MLP, state_to_cpu, eval_model_state
from federated_server import FederatedServer

# ---------------------
# Page config
# ---------------------
st.set_page_config(page_title="Federated SDaaS — Classifier (MLP)", layout="wide", initial_sidebar_state="collapsed")

# ---------------------
# Theme toggle
# ---------------------
def apply_simple_theme(dark: bool):
    if dark:
        st.markdown("""
        <style>
        :root { --bg:#0f1117; --text:#eaeef8; --panel:#161a23; --accent:#12b886; }
        html, body, .stApp { background:#0f1117 !important; color:var(--text) !important; }
        .stFileUploader label div { color: var(--text) !important; }
        .stButton>button { border-radius:8px; font-weight:700; }
        </style>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <style>
        :root { --bg:#ffffff; --text:#0f172a; --panel:#ffffff; --accent:#2563eb; }
        html, body, .stApp { background:#ffffff !important; color:var(--text) !important; }
        .stFileUploader label div { color: var(--text) !important; }
        .stButton>button { border-radius:8px; font-weight:700; }
        </style>
        """, unsafe_allow_html=True)

col1, col2 = st.columns([1,1])
with col1:
    st.markdown("### 🛰️ Federated SDaaS — Classifier Upgrade")
with col2:
    dark = st.toggle("🌙 Dark mode", value=True)
apply_simple_theme(dark)

st.write("Upload a CSV (or use demo). Non-numeric features are dropped automatically.")

# ---------------------
# Demo data or upload
# ---------------------
def demo_data(n=3000, seed=42):
    rng = np.random.default_rng(seed)
    a = rng.normal(0,1,n)
    b = 0.8*a + rng.normal(0,0.5,n)
    c = rng.normal(50,10,n)
    logits = 0.6*a - 0.4*b + 0.02*c + rng.normal(0,0.6,n)
    y3 = pd.cut(logits, bins=3, labels=[0,1,2]).astype(int)
    df = pd.DataFrame({"A": a, "B": b, "C": c, "target": y3})
    return df

uploaded = st.file_uploader("Drag & drop CSV (or click)", type=["csv"])
if uploaded is None:
    st.info("No file uploaded — using demo dataset")
    df_raw = demo_data()
else:
    try:
        df_raw = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Could not read CSV: {e}")
        st.stop()

st.write("Preview:")
st.dataframe(df_raw.head())

# ---------------------
# Sidebar: federated + model settings
# ---------------------
with st.sidebar:
    st.header("⚙️ Federated Setup")
    num_clients = st.slider("Number of Clients", 2, 20, 5)
    samples_per_client = st.slider("Samples per Client (cap)", 50, 2000, 500, step=50)
    client_drift_pct = st.slider("Client Drift (% of std)", 0, 50, 10)
    rounds = st.slider("Federated Rounds", 1, 30, 10)
    seed = st.number_input(
        "Random Seed",
        min_value=0,
        max_value=10000,
        value=42
    )

    st.header("🧠 Classifier Settings")
    model_type = st.selectbox("Model Type", ["Logistic (binary, single-output)","MLP (multi-class/binary)"])
    local_epochs = st.slider("Local Epochs (per round)", 1, 20, 3)
    batch_size = st.select_slider("Batch Size", [16,32,64,128], value=64)
    lr = st.number_input("Learning Rate", value=1e-2, format="%.4f")
    val_split = st.select_slider("Validation Split", [0.1,0.15,0.2,0.25,0.3], value=0.2)

# ---------------------
# Prepare features and target
# ---------------------
st.subheader("Choose target column for classifier")
target_col = st.selectbox("Target column", options=list(df_raw.columns), index=min(len(df_raw.columns)-1,0))
df_feats = df_raw.drop(columns=[target_col], errors='ignore')
df_num = prep_numeric(df_feats)
if df_num.shape[1] == 0:
    st.error("No numeric features after cleaning. Provide numeric columns.")
    st.stop()

y_raw = df_raw[target_col].dropna()
df_all = pd.concat([df_num, y_raw], axis=1).dropna(axis=0, how="any")
X_all = df_all[df_num.columns].to_numpy().astype('float32')
y_series = df_all[target_col].reset_index(drop=True)

if y_series.dtype.kind in "iu" or pd.api.types.is_categorical_dtype(y_series):
    y_vals = y_series.to_numpy()
else:
    try:
        y_vals = pd.Categorical(y_series).codes
    except Exception:
        y_vals = y_series.astype(str).factorize()[0]

n_classes = int(pd.unique(y_vals).size)
st.write(f"Detected classes: {pd.unique(y_vals)} (n_classes={n_classes})")

if model_type.startswith("Logistic") and n_classes != 2:
    st.warning("Logistic selected but target not binary — mapping last class ->1, others->0")
    classes_sorted = pd.Series(y_vals).sort_values().unique()
    y_all = (y_vals == classes_sorted[-1]).astype(int)
else:
    if n_classes == 2:
        y_all = (y_vals == pd.unique(y_vals)[1]).astype(int) if model_type.startswith("Logistic") else y_vals
    else:
        y_all = y_vals.astype(int)

# ---------------------
# Train/val split
# ---------------------
set_seed(seed)
n = X_all.shape[0]
perm = np.random.permutation(n)
val_n = int(n * val_split)
val_idx = perm[:val_n]
train_idx = perm[val_n:]
X_train, y_train = X_all[train_idx], y_all[train_idx]
X_val, y_val = X_all[val_idx], y_all[val_idx]
st.write(f"Training rows: {len(X_train)}, Validation rows: {len(X_val)}")

# ---------------------
# Federated training workflow
# ---------------------
if st.button("🚀 Train Federated Classifier"):
    server = FederatedServer(
        X_train, y_train, X_val, y_val,
        model_type=model_type,
        num_clients=num_clients,
        samples_per_client=samples_per_client,
        client_drift_pct=client_drift_pct,
        rounds=rounds,
        local_epochs=local_epochs,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
        n_classes=n_classes,
        hidden=128
    )

    def progress_cb(r, total, res):
        st.progress(int(r/total*100), text=f"Round {r}/{total} — Val Acc: {res['acc']:.3f}")

    t0 = time.time()
    results = server.train(progress_callback=progress_cb)
    st.success(f"Federated training finished in {time.time()-t0:.1f}s")

    # Show metrics
    df_hist = pd.DataFrame(results["history"]).set_index("round")
    st.subheader("Validation metrics per round")
    st.line_chart(df_hist[["acc","f1_macro"]])

    final = results["final"]
    st.subheader("Final Evaluation on Validation Set")
    st.write(f"Accuracy: **{final['acc']:.4f}** • Precision (macro): **{final['prec_macro']:.4f}** • Recall (macro): **{final['rec_macro']:.4f}** • F1 (macro): **{final['f1_macro']:.4f}**")

    # Confusion matrix
    classes, cm = final["confusion"]
    st.markdown("**Confusion Matrix (rows=true, cols=pred)**")
    cm_df = pd.DataFrame(cm, index=[str(c) for c in classes], columns=[str(c) for c in classes])
    st.dataframe(cm_df)

    # Download global model
    import io, torch
    buf = io.BytesIO()
    torch.save(results["global_state"], buf)
    buf.seek(0)
    st.download_button("📦 Download Global Model (.pt)", data=buf, file_name="global_model.pt", mime="application/octet-stream")

else:
    st.info("Set parameters and click **Train Federated Classifier**.")

st.caption("Federated training uses FedAvg. No raw data leaves clients — only model weights are aggregated.")
