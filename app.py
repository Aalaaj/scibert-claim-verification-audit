"""Streamlit demo for the SciBERT claim-typing and claim-verification models.

Run from the repository root:  streamlit run app.py

It loads two trained models from the models/ folder:
  - BertClaimDetector        (claim typing; training/train_claim_detector.py,
                              continued fine-tuning in training/finetune_claim_detector.py)
  - EntailmentSupportChecker (claim-evidence verification; training/train_verifier.py)
"""

import json
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from src.models.claim_detector import BertClaimDetector
from src.models.verifier import EntailmentSupportChecker

# Page configuration
st.set_page_config(
    page_title="SciBERT Claim Typing & Verification",
    page_icon="🤖",
    layout="wide",
)

CLAIM_TYPES = ["Method", "Background", "Result"]
VERIFIER_LABELS = ["SUPPORT", "CONTRADICT", "NEI"]

# ============================================
# CACHED RESOURCES
# ============================================


@st.cache_resource
def get_claim_detector():
    # Prefer the continued-fine-tuned typing model (reported in the paper) when it is available.
    import os

    finetuned = "./models/claim_detector_finetuned"
    return BertClaimDetector(model_path=finetuned if os.path.exists(finetuned) else None)


@st.cache_resource
def get_verifier():
    return EntailmentSupportChecker()


@st.cache_data
def load_scicite_test_split():
    """Load the SciCite test CSV directly (text, label columns, label as 0/1/2)."""
    import os

    path = "data/annotations/scicite_test.csv"
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path).dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)
    df["label_name"] = df["label"].map(dict(enumerate(CLAIM_TYPES)))
    return df


@st.cache_data
def load_verifier_test_split():
    """
    Reproduce the same held-out test split used for verifier evaluation
    (train/dev/test three-way split of the paired SciFact data) -- see
    training/dataset.py's prepare_verifier_data for the exact split
    logic and the random_negative rebalancing applied to train only.
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from training.dataset import prepare_verifier_data

    dataset = prepare_verifier_data(
        train_path="data/annotations/verifier_pairs_train.csv",
        dev_path="data/annotations/verifier_pairs_dev.csv",
    )
    test_df = dataset["test"].to_pandas()
    test_df["label_name"] = test_df["label"].map(dict(enumerate(VERIFIER_LABELS)))
    return test_df


# ============================================
# EVALUATION FUNCTIONS
# ============================================


def evaluate_typing(detector, test_df):
    """Evaluate BertClaimDetector on the SciCite test split."""
    from collections import defaultdict

    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    y_true, y_pred = [], []
    progress = st.progress(0.0, text="Running BertClaimDetector...")
    total = len(test_df)
    for i, row in enumerate(test_df.itertuples(index=False)):
        pred_type, _confidence = detector.detect_claims(row.text, {})
        y_true.append(row.label_name)
        y_pred.append(pred_type)
        if i % max(1, total // 20) == 0:
            progress.progress(min((i + 1) / total, 1.0))
    progress.empty()

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=CLAIM_TYPES, zero_division=0
    )

    per_class = {
        ct: {
            "precision": precision[i],
            "recall": recall[i],
            "f1": f1[i],
            "support": int(support[i]),
        }
        for i, ct in enumerate(CLAIM_TYPES)
    }

    return {
        "accuracy": accuracy,
        "macro_f1": float(np.mean(f1)),
        "per_class": per_class,
        "total": total,
    }


def evaluate_verification(checker, test_df):
    """Evaluate EntailmentSupportChecker on the held-out verifier test split."""
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    y_true = test_df["label_name"].tolist()
    y_pred = []

    progress = st.progress(0.0, text="Running EntailmentSupportChecker...")
    total = len(test_df)
    for i, row in enumerate(test_df.itertuples(index=False)):
        pred_label, _confidence = checker.classify(row.claim, row.evidence)
        y_pred.append(pred_label)
        if i % max(1, total // 20) == 0:
            progress.progress(min((i + 1) / total, 1.0))
    progress.empty()

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=VERIFIER_LABELS, zero_division=0
    )

    per_class = {
        label: {
            "precision": precision[i],
            "recall": recall[i],
            "f1": f1[i],
            "support": int(support[i]),
        }
        for i, label in enumerate(VERIFIER_LABELS)
    }

    return {
        "accuracy": accuracy,
        "macro_f1": float(np.mean(f1)),
        "per_class": per_class,
        "total": total,
    }


def _per_class_dataframe(per_class: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Class": label,
                "Precision": f"{m['precision']:.2f}",
                "Recall": f"{m['recall']:.2f}",
                "F1": f"{m['f1']:.2f}",
                "Support": m["support"],
            }
            for label, m in per_class.items()
        ]
    )


# ============================================
# HEADER
# ============================================

st.title("🤖 SciBERT Claim Typing & Verification")
st.caption(
    "Fine-tuned SciBERT for claim typing (SciCite) " "and entailment-based verification (SciFact)."
)

detector = get_claim_detector()
verifier = get_verifier()

status_col1, status_col2 = st.columns(2)
with status_col1:
    if detector.is_available:
        st.success(f"✅ Claim typing model loaded from `{detector.model_path}`")
    else:
        st.warning(
            f"⚠️ No claim typing model found at `{detector.model_path}`. "
            f"Train it with `python -m training.train_claim_detector`."
        )
with status_col2:
    if verifier.is_available:
        st.success(f"✅ Verifier model loaded from `{verifier.model_path}`")
    else:
        st.warning(
            f"⚠️ No verifier model found at `{verifier.model_path}`. "
            f"Train it with `python -m training.train_verifier`."
        )

tab1, tab2 = st.tabs(["🔍 Try It", "📊 Model Evaluation"])

# ============================================
# TAB 1: TRY IT (manual single-example demo)
# ============================================

with tab1:
    st.subheader("Claim Typing")
    st.markdown("Classify a single sentence as **Method**, **Background**, or **Result**.")
    claim_text = st.text_area(
        "Sentence",
        value="Our model achieves 92.3% accuracy on the held-out test set.",
        key="typing_input",
    )
    if st.button("Classify Sentence", key="run_typing"):
        if not detector.is_available:
            st.error("Claim typing model isn't trained/loaded yet -- see status above.")
        else:
            claim_type, confidence = detector.detect_claims(claim_text, {})
            st.metric("Predicted Type", claim_type, delta=f"{confidence:.1%} confidence")

    st.divider()

    st.subheader("Claim Verification")
    st.markdown(
        "Given a claim and a candidate evidence passage, classify the relationship as "
        "**SUPPORT**, **CONTRADICT**, or **NEI** (not enough info)."
    )
    v_claim = st.text_area(
        "Claim",
        value="Vaccination reduces the risk of severe COVID-19 outcomes.",
        key="verify_claim_input",
    )
    v_evidence = st.text_area(
        "Evidence passage",
        value=(
            "In a cohort of 10,000 patients, vaccinated individuals showed a "
            "significantly lower rate of hospitalization compared to unvaccinated "
            "individuals."
        ),
        key="verify_evidence_input",
    )
    if st.button("Classify Claim-Evidence Pair", key="run_verify"):
        if not verifier.is_available:
            st.error("Verifier model isn't trained/loaded yet -- see status above.")
        else:
            label, confidence = verifier.classify(v_claim, v_evidence)
            st.metric("Predicted Label", label, delta=f"{confidence:.1%} confidence")

# ============================================
# TAB 2: MODEL EVALUATION
# ============================================

with tab2:
    st.subheader("📝 Claim Typing -- SciCite Test Set")
    scicite_test = load_scicite_test_split()

    if scicite_test is None:
        st.warning(
            "⚠️ `data/annotations/scicite_test.csv` not found. Generate it with "
            "`python scripts/prepare_scicite_data.py`."
        )
    elif not detector.is_available:
        st.info("Train the claim typing model first to enable this evaluation.")
    else:
        st.caption(f"Test set: {len(scicite_test)} SciCite sentences")
        if st.button("▶️ Run Claim Typing Evaluation", key="run_typing_eval"):
            typing_results = evaluate_typing(detector, scicite_test)
            st.session_state["typing_results"] = typing_results

        if "typing_results" in st.session_state:
            results = st.session_state["typing_results"]
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Accuracy", f"{results['accuracy']:.1%}")
            with col2:
                st.metric("Macro F1", f"{results['macro_f1']:.2f}")
            with col3:
                st.metric("Total Sentences", results["total"])
            st.dataframe(
                _per_class_dataframe(results["per_class"]), width="stretch", hide_index=True
            )

    st.divider()

    st.subheader("🔬 Verification -- Held-Out SciFact Pairs")
    st.markdown(
        "Evaluated on the held-out test split of paired (claim, evidence) data, "
        "with the same `random_negative` rebalancing applied at load time as "
        "training (see `training/dataset.py: prepare_verifier_data`)."
    )

    try:
        verifier_test = load_verifier_test_split()
    except FileNotFoundError as e:
        verifier_test = None
        st.warning(f"⚠️ {e}")

    if verifier_test is not None:
        if not verifier.is_available:
            st.info("Train the verifier model first to enable this evaluation.")
        else:
            st.caption(
                f"Test set: {len(verifier_test)} claim-evidence pairs "
                f"(label breakdown: {dict(verifier_test['label_name'].value_counts())})"
            )
            if st.button("▶️ Run Verification Evaluation", key="run_verify_eval"):
                verify_results = evaluate_verification(verifier, verifier_test)
                st.session_state["verify_results"] = verify_results

            if "verify_results" in st.session_state:
                results = st.session_state["verify_results"]
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Accuracy", f"{results['accuracy']:.1%}")
                with col2:
                    st.metric("Macro F1", f"{results['macro_f1']:.2f}")
                with col3:
                    st.metric("Total Pairs", results["total"])
                st.dataframe(
                    _per_class_dataframe(results["per_class"]), width="stretch", hide_index=True
                )
                st.caption(
                    "💡 If NEI still looks suspiciously perfect, cross-check with "
                    "`scripts/diagnose_verifier.py`'s per-source-type breakdown "
                    "(random_negative vs. cited_no_evidence) before trusting the "
                    "aggregate score."
                )

    st.divider()
    st.subheader("💾 Export Results")
    export_results = {}
    if "typing_results" in st.session_state:
        export_results["typing"] = st.session_state["typing_results"]
    if "verify_results" in st.session_state:
        export_results["verification"] = st.session_state["verify_results"]
    if export_results:
        export_results["timestamp"] = datetime.now().isoformat()
        st.download_button(
            "📥 Download Evaluation Results (JSON)",
            json.dumps(export_results, indent=2),
            "paper2_evaluation_results.json",
            "application/json",
        )
    else:
        st.caption("Run at least one evaluation above to enable export.")

# ============================================
# FOOTER
# ============================================

st.markdown("---")
st.caption("(SciBERT) evaluation dashboard")
