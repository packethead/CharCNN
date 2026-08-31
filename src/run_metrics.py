# ============================================================
# run_metrics.py
# Evaluate an already-trained CharCNN
# ============================================================

import torch
import pandas as pd
from sklearn.model_selection import train_test_split

from src.char_cnn import (
    CharCNN,
    get_probs_labels,
    make_loader,
    CUSTOM_CSV,
    GRAM_CSV,
    PHI_CSV,
    LEGITPHISH_CSV,
    LABEL_COL,
    MODEL_DIR,
    DEVICE,
)

from src.metrics import (
    classification_metrics,
    print_classification_metrics,
)


def main():

    print(f"Using device: {DEVICE}")
    print("Loading datasets...")

    # --------------------------------------------------------
    # 1. Load datasets
    # --------------------------------------------------------

    df_custom = pd.read_csv(CUSTOM_CSV)
    df_gram = pd.read_csv(GRAM_CSV)
    df_phi = pd.read_csv(PHI_CSV)
    df_legit = pd.read_csv(LEGITPHISH_CSV)

    # --------------------------------------------------------
    # 2. Recreate the EXACT Custom split
    # --------------------------------------------------------

    _, rest_df = train_test_split(
        df_custom,
        test_size=0.30,
        stratify=df_custom[LABEL_COL],
        random_state=42
    )

    _, test_df = train_test_split(
        rest_df,
        test_size=0.50,
        stratify=rest_df[LABEL_COL],
        random_state=42
    )

    # --------------------------------------------------------
    # 3. Create DataLoaders
    # --------------------------------------------------------

    test_loader = make_loader(test_df)
    gram_loader = make_loader(df_gram)
    phi_loader = make_loader(df_phi)
    legit_loader = make_loader(df_legit)

    # --------------------------------------------------------
    # 4. Load the already-trained model
    # --------------------------------------------------------

    model_path = MODEL_DIR / "char_cnn.pt"

    print(f"Loading model from: {model_path}")

    model = CharCNN()

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=DEVICE
        )
    )

    model.to(DEVICE)
    model.eval()

    print("✓ Model loaded successfully")
    print()

    # --------------------------------------------------------
    # 5. Get predictions
    # --------------------------------------------------------

    print("Generating predictions...")

    custom_probs, custom_labels = get_probs_labels(
        model,
        test_loader
    )

    gram_probs, gram_labels = get_probs_labels(
        model,
        gram_loader
    )

    phi_probs, phi_labels = get_probs_labels(
        model,
        phi_loader
    )

    legit_probs, legit_labels = get_probs_labels(
        model,
        legit_loader
    )

    print("✓ Predictions generated")
    print()

    # --------------------------------------------------------
    # 6. Calculate metrics
    # --------------------------------------------------------

    datasets = [
        (
            "Custom (held-out)",
            custom_probs,
            custom_labels
        ),
        (
            "GramBeddings (zero-shot)",
            gram_probs,
            gram_labels
        ),
        (
            "PhiUSIIL (zero-shot)",
            phi_probs,
            phi_labels
        ),
        (
            "LegitPhish (zero-shot)",
            legit_probs,
            legit_labels
        ),
    ]

    all_results = {}

    for name, probs, labels in datasets:

        results = classification_metrics(
            probs,
            labels,
            threshold=0.5
        )

        print_classification_metrics(
            name,
            results
        )

        all_results[name] = results

    # --------------------------------------------------------
    # 7. Final compact table
    # --------------------------------------------------------

    print()
    print("=" * 85)
    print("FINAL CLASSIFICATION RESULTS")
    print("=" * 85)

    print(
        f"{'Dataset':25s}"
        f"{'Accuracy':>12s}"
        f"{'Precision':>12s}"
        f"{'Recall':>12s}"
        f"{'F1':>12s}"
        f"{'ROC-AUC':>12s}"
    )

    print("-" * 85)

    for name, results in all_results.items():

        print(
            f"{name:25s}"
            f"{results['accuracy']:12.4f}"
            f"{results['precision']:12.4f}"
            f"{results['recall']:12.4f}"
            f"{results['f1']:12.4f}"
            f"{results['roc_auc']:12.4f}"
        )


if __name__ == "__main__":
    main()