import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score,roc_curve,auc,roc_auc_score
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# 0. Config — EDIT THESE PATHS / COLUMN NAMES FOR YOUR DATA
# ----------------------------------------------------------------------
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_DIR.mkdir(exist_ok=True)

CUSTOM_CSV = DATA_DIR / "best_latest_dataset_extended.csv"
GRAM_CSV = DATA_DIR / "grembedding_features_extended.csv"
PHI_CSV = DATA_DIR / "phiusill_test_enhanced_features.csv"
LEGITPHISH_CSV = DATA_DIR / "legitphish_clean.csv"
URL_COL = "url"
LABEL_COL = "phishing"

MAX_LEN = 300          # URLs longer than this are truncated
BATCH_SIZE = 256
EPOCHS = 8
LR = 1e-3
EMBED_DIM = 32
ALPHA = 0.1             # conformal miscoverage rate -> 90% target coverage
DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

# ----------------------------------------------------------------------
# 1. Character-level vocabulary
# ----------------------------------------------------------------------
# Printable ASCII covers virtually everything that shows up in a URL.
VOCAB = list(
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789"
    "-._~:/?#[]@!$&'()*+,;=%"
)
CHAR2IDX = {c: i + 2 for i, c in enumerate(VOCAB)}  # 0=pad, 1=unknown
PAD_IDX = 0
UNK_IDX = 1
VOCAB_SIZE = len(VOCAB) + 2


def encode_url(url: str, max_len: int = MAX_LEN) -> np.ndarray:
    ids = [CHAR2IDX.get(c, UNK_IDX) for c in str(url)[:max_len]]
    ids = ids + [PAD_IDX] * (max_len - len(ids))
    return np.array(ids, dtype=np.int64)


class UrlDataset(Dataset):
    def __init__(self, urls, labels):
        self.urls = urls
        self.labels = labels

    def __len__(self):
        return len(self.urls)

    def __getitem__(self, idx):
        x = encode_url(self.urls[idx])
        y = np.float32(self.labels[idx])
        return torch.from_numpy(x), torch.tensor(y)


# ----------------------------------------------------------------------
# 2. Model: embedding -> parallel conv1d (n-gram detectors) -> maxpool -> MLP
# ----------------------------------------------------------------------
class CharCNN(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, embed_dim=EMBED_DIM,
                 num_filters=128, kernel_sizes=(3,5, 7,9,11)):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, kernel_size=k, padding=k // 2)
            for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(num_filters * len(kernel_sizes), 64)
        self.fc2 = nn.Linear(64, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        # x: (batch, seq_len)
        e = self.embedding(x).transpose(1, 2)          # (batch, embed_dim, seq_len)
        pooled = []
        for conv in self.convs:
            c = self.relu(conv(e))                       # (batch, num_filters, seq_len)
            p = torch.max(c, dim=2).values                # global max pool -> (batch, num_filters)
            pooled.append(p)
        h = torch.cat(pooled, dim=1)                       # (batch, num_filters * len(kernels))
        h = self.dropout(h)
        h = self.relu(self.fc1(h))
        out = self.fc2(h).squeeze(1)                       # (batch,) raw logits
        return out
    # این متد رو داخل کلاس CharCNN (بعد از تابع forward) اضافه کنید:

    def get_embedding(self, x):
        """همون مسیر forward، ولی به‌جای خروجی نهایی (fc2)،
        بردار میانی بعد از fc1 رو برمی‌گردونه — این embedding معنادار URL است."""
        e = self.embedding(x).transpose(1, 2)
        pooled = []
        for conv in self.convs:
            c = self.relu(conv(e))
            p = torch.max(c, dim=2).values
            pooled.append(p)
        h = torch.cat(pooled, dim=1)
        h = self.dropout(h)
        h = self.relu(self.fc1(h))   # <-- همینجا متوقف می‌شیم، قبل از fc2
        return h


# ----------------------------------------------------------------------
# 3. Train / eval helpers
# ----------------------------------------------------------------------
def train_model(model, train_loader, monitor_loader, epochs=EPOCHS, lr=LR):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    model.to(DEVICE)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)

        probs, labels = get_probs_labels(model, monitor_loader)
        val_f1 = f1_score(labels, (probs >= 0.5).astype(int), zero_division=0)
        print(f"Epoch {epoch}/{epochs} — train_loss={total_loss/len(train_loader.dataset):.4f} "
              f"val_F1={val_f1:.4f}")

    return model


@torch.no_grad()
def get_probs_labels(model, loader):
    """Run the model over a loader and return (probs, labels) as numpy arrays.

    This is the single place that talks to the model — everything downstream
    (classification metrics AND conformal prediction) consumes these two
    arrays, so char_cnn_phishing.py never duplicates prediction logic and
    conformal.py never has to know the model exists.
    """
    model.eval()
    all_probs, all_labels = [], []
    for x, y in loader:
        x = x.to(DEVICE)
        logits = model(x)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(y.numpy())
    return np.concatenate(all_probs), np.concatenate(all_labels)


def classification_metrics(probs, labels, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "f1": f1_score(labels, preds, zero_division=0),
        "roc_auc": roc_auc_score(labels, probs),
    }


def evaluate_all(name, probs, labels, q):
    """Print classification metrics  for one dataset."""
    cls_metrics = classification_metrics(probs, labels)

    print("=" * 60)
    print(name)
    print("=" * 60)
    for k, v in cls_metrics.items():
        print(f"{k.capitalize():20s}: {v:.4f}")

def make_loader(df, shuffle=False):
    ds = UrlDataset(df[URL_COL].astype(str).tolist(), df[LABEL_COL].tolist())
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)


# ----------------------------------------------------------------------
# 4. Main
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print(f"Using device: {DEVICE}")

    df_custom = pd.read_csv(CUSTOM_CSV)
    df_gram = pd.read_csv(GRAM_CSV)
    df_phi = pd.read_csv(PHI_CSV)
    df_legit = pd.read_csv(LEGITPHISH_CSV)

    # Three-way split of Custom ONLY — Gram/PhiUSIIL stay fully unseen (zero-shot):
    #   train: gradient updates
    #   cal:   used both to monitor training AND to fit the conformal
    #          threshold q afterwards (never used for gradient updates)
    #   test:  final held-out Custom evaluation, reported alongside Gram/PhiUSIIL
    train_df, rest_df = train_test_split(
        df_custom, test_size=0.30, stratify=df_custom[LABEL_COL], random_state=42
    )
    cal_df, test_df = train_test_split(
        rest_df, test_size=0.50, stratify=rest_df[LABEL_COL], random_state=42
    )

    train_loader = make_loader(train_df, shuffle=True)
    cal_loader = make_loader(cal_df)
    test_loader = make_loader(test_df)
    gram_loader = make_loader(df_gram)
    phi_loader = make_loader(df_phi)
    legit_loader = make_loader(df_legit)

    model = CharCNN()
    model = train_model(model, train_loader, monitor_loader=cal_loader)

    torch.save(model.state_dict(), MODEL_DIR / "char_cnn.pt")
    print(f"✓ Model saved to {MODEL_DIR / 'char_cnn.pt'}")

# ---- Fit conformal threshold on the Custom calibration split ----
    cal_probs, cal_labels = get_probs_labels(model, cal_loader)
 