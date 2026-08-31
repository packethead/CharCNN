import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.model_selection import train_test_split

from src.char_cnn import (
    CharCNN,
    get_probs_labels,
    make_loader,
    DEVICE,
)


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "char_cnn.pt"
DATA_DIR = BASE_DIR / "data"

CUSTOM_CSV = DATA_DIR / "best_latest_dataset_extended.csv"
GRAM_CSV = DATA_DIR / "grembedding_features_extended.csv"
PHI_CSV = DATA_DIR / "phiusill_test_enhanced_features.csv"
LEGIT_CSV = DATA_DIR / "legitphish_clean.csv"

ALPHA = 0.1
# Target coverage = 90%


# ============================================================
# 1. NONCONFORMITY SCORE
# ============================================================

def conformity_score(probs, labels):
    """
    Nonconformity score:

        score = 1 - probability assigned
                to the true class

    label 0 = benign
    label 1 = phishing
    """

    probs = np.asarray(probs)
    labels = np.asarray(labels).astype(int)

    true_prob = np.where(
        labels == 1,
        probs,
        1.0 - probs
    )

    return 1.0 - true_prob


# ============================================================
# 2. FIT SPLIT CONFORMAL PREDICTION
# ============================================================

def fit_split_cp(probs, labels, alpha=0.1):

    scores = conformity_score(
        probs,
        labels
    )

    n = len(scores)

    # Finite-sample conformal quantile
    rank = int(
        np.ceil((n + 1) * (1 - alpha))
    ) - 1

    rank = min(
        max(rank, 0),
        n - 1
    )

    q = np.sort(scores)[rank]

    return q


# ============================================================
# 3. PREDICT WITH SPLIT CP
# ============================================================

def predict_split_cp(probs, q):

    probs = np.asarray(probs)

    # --------------------------------------------------------
    # Candidate class = BENIGN
    #
    # score = 1 - P(benign)
    #       = P(phishing)
    # --------------------------------------------------------

    score_benign = probs

    # --------------------------------------------------------
    # Candidate class = PHISHING
    #
    # score = 1 - P(phishing)
    # --------------------------------------------------------

    score_phishing = 1.0 - probs

    # --------------------------------------------------------
    # Check which labels belong to prediction set
    # --------------------------------------------------------

    in_benign = score_benign <= q
    in_phishing = score_phishing <= q

    set_size = (
        in_benign.astype(int)
        +
        in_phishing.astype(int)
    )

    # --------------------------------------------------------
    # Prediction
    #
    # 0 = benign
    # 1 = phishing
    # -1 = uncertain / abstain
    # --------------------------------------------------------

    prediction = np.full(
        len(probs),
        -1,
        dtype=int
    )

    # Only benign
    prediction[
        in_benign & (~in_phishing)
    ] = 0

    # Only phishing
    prediction[
        in_phishing & (~in_benign)
    ] = 1

    # Both OR neither -> uncertain
    prediction[
        in_benign & in_phishing
    ] = -1

    prediction[
        (~in_benign) & (~in_phishing)
    ] = -1

    return {
        "in_benign": in_benign,
        "in_phishing": in_phishing,
        "set_size": set_size,
        "prediction": prediction,
    }


# ============================================================
# 4. EVALUATION
# ============================================================

def evaluate_split_cp(
    probs,
    labels,
    q
):

    labels = np.asarray(labels).astype(int)

    result = predict_split_cp(
        probs,
        q
    )

    in_benign = result["in_benign"]
    in_phishing = result["in_phishing"]

    prediction = result["prediction"]
    set_size = result["set_size"]

    # --------------------------------------------------------
    # Coverage
    #
    # TRUE conformal coverage:
    # is the ACTUAL label inside the prediction set?
    # (not just "is the set non-empty")
    # --------------------------------------------------------

    covered = np.where(
        labels == 0,
        in_benign,
        in_phishing
    )

    # --------------------------------------------------------
    # Singleton predictions
    # --------------------------------------------------------

    singleton = set_size == 1

    # --------------------------------------------------------
    # Abstention
    # --------------------------------------------------------

    abstained = ~singleton

    # --------------------------------------------------------
    # Accuracy on accepted predictions
    # --------------------------------------------------------

    correct = np.zeros(
        len(labels),
        dtype=bool
    )

    correct[singleton] = (
        prediction[singleton]
        ==
        labels[singleton]
    )

    if singleton.sum() > 0:
        accuracy_singleton = correct[singleton].mean()
    else:
        accuracy_singleton = float("nan")

    return {

        "coverage":
            covered.mean(),

        "avg_set_size":
            set_size.mean(),

        "singleton_rate":
            singleton.mean(),

        "abstention_rate":
            abstained.mean(),

        "ambiguity_rate":
            (set_size == 2).mean(),

        "empty_rate":
            (set_size == 0).mean(),

        "accuracy_on_singleton":
            accuracy_singleton,

        "accepted":
            int(singleton.sum()),

        "abstained":
            int(abstained.sum()),
    }


# ============================================================
# 5. MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("SPLIT CONFORMAL PREDICTION")
    print("=" * 70)

    # --------------------------------------------------------
    # Load datasets
    # --------------------------------------------------------

    df_custom = pd.read_csv(CUSTOM_CSV)
    df_gram = pd.read_csv(GRAM_CSV)
    df_phi = pd.read_csv(PHI_CSV)
    df_legit = pd.read_csv(LEGIT_CSV)

    # --------------------------------------------------------
    # 15% Train
    # 15% Calibration
    # 70% Test
    # --------------------------------------------------------

    train_df, rest_df = train_test_split(
        df_custom,
        test_size=0.30,
        stratify=df_custom["phishing"],
        random_state=42
    )

    cal_df, test_df = train_test_split(
        rest_df,
        test_size=0.50,
        stratify=rest_df["phishing"],
        random_state=42
    )

    print("\nDataset split:")
    print(f"Train       : {len(train_df)}")
    print(f"Calibration : {len(cal_df)}")
    print(f"Test        : {len(test_df)}")

    # --------------------------------------------------------
    # Loaders
    # --------------------------------------------------------

    train_loader = make_loader(train_df)
    cal_loader = make_loader(cal_df)
    test_loader = make_loader(test_df)

    gram_loader = make_loader(df_gram)
    phi_loader = make_loader(df_phi)
    legit_loader = make_loader(df_legit)

    # --------------------------------------------------------
    # Load trained model
    # --------------------------------------------------------

    model = CharCNN()

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE
        )
    )

    model.to(DEVICE)
    model.eval()

    print("\nModel loaded.")

    # ========================================================
    # CALIBRATION
    # ========================================================

    print("\nComputing calibration predictions...")

    cal_probs, cal_labels = get_probs_labels(
        model,
        cal_loader
    )

    # --------------------------------------------------------
    # Fit single global conformal threshold
    # --------------------------------------------------------

    q = fit_split_cp(
        cal_probs,
        cal_labels,
        alpha=ALPHA
    )

    print("\n" + "=" * 70)
    print("CALIBRATION RESULTS")
    print("=" * 70)

    print(
        f"Target coverage : {1 - ALPHA:.2f}"
    )

    print(
        f"Conformal q     : {q:.6f}"
    )

    # ========================================================
    # EVALUATION
    # ========================================================

    datasets = [

        (
            "Custom (held-out)",
            test_loader
        ),

        (
            "GramBeddings (zero-shot)",
            gram_loader
        ),

        (
            "PhiUSIIL (zero-shot)",
            phi_loader
        ),

        (
            "LegitPhish (zero-shot)",
            legit_loader
        ),
    ]

    for name, loader in datasets:

        probs, labels = get_probs_labels(
            model,
            loader
        )

        result = evaluate_split_cp(
            probs,
            labels,
            q
        )

        print("\n" + "=" * 70)
        print(name)
        print("=" * 70)

        print(
            f"Coverage              : "
            f"{result['coverage']:.4f}"
        )

        print(
            f"Average set size      : "
            f"{result['avg_set_size']:.4f}"
        )

        print(
            f"Singleton rate        : "
            f"{result['singleton_rate']:.4f}"
        )

        print(
            f"Abstention rate       : "
            f"{result['abstention_rate']:.4f}"
        )

        print(
            f"Ambiguity rate        : "
            f"{result['ambiguity_rate']:.4f}"
        )

        print(
            f"Empty rate            : "
            f"{result['empty_rate']:.4f}"
        )

        print(
            f"Accuracy on singleton : "
            f"{result['accuracy_on_singleton']:.4f}"
        )

        print(
            f"Accepted              : "
            f"{result['accepted']}"
        )

        print(
            f"Abstained             : "
            f"{result['abstained']}"
        )

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)