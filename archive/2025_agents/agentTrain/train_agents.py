#!/usr/bin/env python3
"""
NASA Exoplanet Agents - Unified Training Script
Automatically trains all 8 expert agents using LightGBM with optimal hyperparameters.

Usage:
    python3 train_agents.py        # Train all agents automatically
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)
import pickle
import json
import time
from datetime import datetime
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)


def find_repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "case_studies").is_dir() and (parent / "agents").is_dir():
            return parent
    raise RuntimeError("Repository root could not be located.")


# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = find_repo_root()
AGENTS_DIR = BASE_DIR / "agents"
RESULTS_DIR = AGENTS_DIR / "results"

# Agent configurations
AGENT_CONFIGS = {
    "agent_1_orbital_periodicity": {
        "name": "Yörüngesel Periyodiklik Uzmanı",
        "features": [
            "period",
            "period_error",
            "duration",
            "semi_major_axis",
            "eccentricity",
            "eccentricity_available",
        ],
        "color": "#1f77b4",
    },
    "agent_2_transit_photometry": {
        "name": "Geçiş Fotometri Uzmanı",
        "features": [
            "depth",
            "impact_parameter",
            "rp_rs_ratio",
            "a_rs_ratio",
            "impact_parameter_available",
            "rp_rs_ratio_available",
            "a_rs_ratio_available",
        ],
        "color": "#ff7f0e",
    },
    "agent_3_host_star": {
        "name": "Ev Sahibi Yıldız Uzmanı",
        "features": [
            "star_temp",
            "star_radius",
            "star_logg",
            "star_mass",
            "star_density",
            "star_metallicity",
            "star_mass_available",
            "star_metallicity_available",
            "star_density_available",
        ],
        "color": "#2ca02c",
    },
    "agent_4_planet_plausibility": {
        "name": "Gezegen Olanaklılık Uzmanı",
        "features": ["planet_radius", "equilibrium_temp", "insolation_flux"],
        "color": "#d62728",
    },
    "agent_5_contamination": {
        "name": "Kirlenme Analisti",
        "features": [
            "g_magnitude",
            "r_magnitude",
            "j_magnitude",
            "h_magnitude",
            "k_magnitude",
            "g_minus_r",
            "j_minus_h",
            "h_minus_k",
            "distance",
        ],
        "color": "#9467bd",
    },
    "agent_6_multi_system": {
        "name": "Çoklu Sistem Uzmanı",
        "features": ["num_planets_in_system", "ttv_flag", "ttv_flag_available"],
        "color": "#8c564b",
    },
    "agent_7_signal_quality": {
        "name": "Sinyal Kalitesi Uzmanı",
        "features": ["snr", "snr_available", "period_error"],
        "color": "#e377c2",
    },
    "agent_8_false_positive": {
        "name": "Yanlış Pozitif Kontrolcüsü",
        "features": [
            "fp_flag_co",
            "fp_flag_ss",
            "fp_flag_co_available",
            "fp_flag_ss_available",
            "source_mission",
        ],
        "color": "#7f7f7f",
    },
}

# Production-Quality Hyperparameters - Optimized for Better Performance
HYPERPARAMETERS = {
    # Boosting settings
    "boosting_type": "gbdt",  # Gradient Boosting Decision Tree
    "n_estimators": 2000,  # Daha fazla ağaç (early stopping ile durur)
    "learning_rate": 0.01,  # Daha yavaş ama stabil öğrenme
    # Tree structure
    "max_depth": 12,  # Daha derin ağaçlar (daha karmaşık patterns)
    "num_leaves": 100,  # Daha fazla yaprak (daha detaylı öğrenme)
    "min_child_samples": 15,  # Minimum sample sayısı
    "min_child_weight": 0.001,  # Ağaç bölünme minimum ağırlığı
    "min_split_gain": 0.01,  # Bölünme için minimum kazanç
    # Sampling (overfitting önleme)
    "subsample": 0.85,  # Her iterasyonda %85 satır kullan
    "subsample_freq": 1,  # Her iterasyonda subsample yap
    "colsample_bytree": 0.85,  # Her ağaçta %85 feature kullan
    # Regularization (overfitting önleme)
    "reg_alpha": 0.1,  # L1 regularization
    "reg_lambda": 0.1,  # L2 regularization
    # Class imbalance handling
    "scale_pos_weight": 1.64,  # 6089/3720 = 1.64 (class weight)
    "is_unbalance": False,  # scale_pos_weight kullandığımız için False
    # Performance
    "n_jobs": -1,  # Tüm CPU core'ları kullan
    "random_state": 42,
    "verbose": -1,
}

# Early stopping parameters
EARLY_STOPPING_ROUNDS = 100  # 100 round boyunca iyileşme yoksa dur


# ============================================================================
# TRAINING FUNCTION
# ============================================================================


def train_agent(agent_name, config, agent_num, total_agents):
    """Train a single agent and save model + metrics"""

    start_time = time.time()

    print("\n" + "=" * 80)
    print(f"[{agent_num}/{total_agents}] TRAINING: {config['name']}")
    print("=" * 80)

    # Paths
    agent_dir = AGENTS_DIR / agent_name
    csv_path = agent_dir / f"{agent_name}_data.csv"
    models_dir = agent_dir / "models"
    plots_dir = agent_dir / "plots"

    # Create directories
    models_dir.mkdir(exist_ok=True)
    plots_dir.mkdir(exist_ok=True)

    # Load data
    print(f"\n📊 Loading data...")
    df = pd.read_csv(csv_path)
    print(f"   Total samples: {len(df):,}")
    print(f"   Features: {len(config['features'])}")
    print(f"   Target distribution: {df['target'].value_counts().to_dict()}")

    # Prepare features and target
    X = df[config["features"]].copy()
    y = df["target"].copy()

    # Handle categorical variables
    if "source_mission" in X.columns:
        X["source_mission"] = X["source_mission"].astype("category").cat.codes

    # Train/test split
    print(f"\n✂️  Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    train_pos = y_train.sum()
    train_neg = len(y_train) - train_pos
    test_pos = y_test.sum()
    test_neg = len(y_test) - test_pos

    print(
        f"   Train: {len(X_train):,} samples ({train_pos:,} confirmed / {train_neg:,} false positive)"
    )
    print(
        f"   Test:  {len(X_test):,} samples ({test_pos:,} confirmed / {test_neg:,} false positive)"
    )

    # Train model
    print(f"\n🤖 Training LightGBM model...")
    print(f"   Hyperparameters:")
    for key, value in HYPERPARAMETERS.items():
        if key != "verbose":
            print(f"      {key}: {value}")

    model = LGBMClassifier(**HYPERPARAMETERS)

    train_start = time.time()

    # Callbacks for early stopping and progress
    from lightgbm import early_stopping, log_evaluation

    callbacks = [
        early_stopping(stopping_rounds=EARLY_STOPPING_ROUNDS, verbose=False),
        log_evaluation(period=0),  # Silent mode
    ]

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        eval_names=["train", "test"],
        eval_metric=["auc", "binary_logloss"],
        callbacks=callbacks,
    )
    train_time = time.time() - train_start

    # Get best iteration info
    best_iteration = model.best_iteration_
    print(f"   ✓ Training completed in {train_time:.2f}s")
    print(
        f"   ✓ Best iteration: {best_iteration}/{HYPERPARAMETERS['n_estimators']} (early stopped)"
    )

    # Predictions
    print(f"\n📈 Evaluating model...")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # Metrics
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    # ROC/AUC
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)

    # Precision-Recall
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    avg_precision = average_precision_score(y_test, y_proba)

    # Cross-validation
    print(f"   Running 5-fold cross-validation...")
    cv_scores = cross_val_score(
        model, X_train, y_train, cv=5, scoring="roc_auc", n_jobs=-1
    )

    metrics = {
        "agent_name": agent_name,
        "display_name": config["name"],
        "accuracy": report["accuracy"],
        "precision": report["1"]["precision"],
        "recall": report["1"]["recall"],
        "f1_score": report["1"]["f1-score"],
        "roc_auc": roc_auc,
        "avg_precision": avg_precision,
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std(),
        "confusion_matrix": cm.tolist(),
        "n_train_samples": len(X_train),
        "n_test_samples": len(X_test),
        "n_features": len(config["features"]),
        "train_time_seconds": train_time,
        "training_date": datetime.now().isoformat(),
        "hyperparameters": HYPERPARAMETERS.copy(),
    }

    # Print metrics
    print(f"\n   📊 Results:")
    print(f"      Accuracy:       {metrics['accuracy']:.4f}")
    print(f"      Precision:      {metrics['precision']:.4f}")
    print(f"      Recall:         {metrics['recall']:.4f}")
    print(f"      F1 Score:       {metrics['f1_score']:.4f}")
    print(f"      ROC AUC:        {metrics['roc_auc']:.4f}")
    print(f"      Avg Precision:  {metrics['avg_precision']:.4f}")
    print(f"      CV AUC:         {metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}")

    print(f"\n   Confusion Matrix:")
    print(f"      [[TN={cm[0, 0]:4d}  FP={cm[0, 1]:4d}]")
    print(f"       [FN={cm[1, 0]:4d}  TP={cm[1, 1]:4d}]]")

    # Save model
    print(f"\n💾 Saving outputs...")
    model_path = models_dir / "lightgbm_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"   ✓ Model saved")

    # Save metrics
    metrics_path = models_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"   ✓ Metrics saved")

    # Save feature importance
    feature_importance = pd.DataFrame(
        {"feature": config["features"], "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)
    feature_importance.to_csv(models_dir / "feature_importance.csv", index=False)
    print(f"   ✓ Feature importance saved")

    # Generate plots
    print(f"   📊 Generating plots...")
    color = config["color"]

    # 1. Confusion Matrix
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar_kws={"label": "Count"}
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(f"{config['name']}\nConfusion Matrix", fontsize=14, fontweight="bold")
    ax.set_xticklabels(["False Positive (0)", "Confirmed (1)"])
    ax.set_yticklabels(["False Positive (0)", "Confirmed (1)"])
    plt.tight_layout()
    plt.savefig(plots_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. ROC Curve
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color=color, lw=2.5, label=f"ROC Curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, alpha=0.5, label="Random Classifier")
    ax.fill_between(fpr, tpr, alpha=0.2, color=color)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(f"{config['name']}\nROC Curve", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(plots_dir / "roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Precision-Recall Curve
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(
        recall,
        precision,
        color=color,
        lw=2.5,
        label=f"PR Curve (AP = {avg_precision:.4f})",
    )
    ax.fill_between(recall, precision, alpha=0.2, color=color)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(
        f"{config['name']}\nPrecision-Recall Curve", fontsize=14, fontweight="bold"
    )
    ax.legend(loc="lower left", fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(plots_dir / "precision_recall_curve.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 4. Feature Importance
    top_n = min(15, len(feature_importance))
    feature_importance_top = feature_importance.head(top_n)

    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.4)))
    bars = ax.barh(
        range(len(feature_importance_top)),
        feature_importance_top["importance"],
        color=color,
    )
    ax.set_yticks(range(len(feature_importance_top)))
    ax.set_yticklabels(feature_importance_top["feature"])
    ax.set_xlabel("Importance", fontsize=12)
    ax.set_title(
        f"{config['name']}\nTop {top_n} Feature Importance",
        fontsize=14,
        fontweight="bold",
    )
    ax.invert_yaxis()

    # Add value labels
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax.text(
            width,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.3f}",
            ha="left",
            va="center",
            fontsize=9,
            color="black",
        )

    plt.tight_layout()
    plt.savefig(plots_dir / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"   ✓ All plots saved")

    total_time = time.time() - start_time
    print(f"\n⏱️  Total time: {total_time:.2f}s")
    print(f"✅ Training completed for {config['name']}")
    print("=" * 80)

    return metrics


# ============================================================================
# MAIN FUNCTION
# ============================================================================


def main():
    """Main training pipeline"""

    start_time = time.time()

    print("\n" + "=" * 80)
    print("🚀 NASA EXOPLANET AGENTS - AUTOMATIC TRAINING PIPELINE")
    print("=" * 80)
    print(f"\nTraining Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total Agents: {len(AGENT_CONFIGS)}")
    print(f"\nHyperparameters:")
    for key, value in HYPERPARAMETERS.items():
        if key != "verbose":
            print(f"  {key}: {value}")
    print()

    # Train all agents
    all_metrics = {}
    failed_agents = []

    for i, (agent_name, config) in enumerate(AGENT_CONFIGS.items(), 1):
        try:
            metrics = train_agent(agent_name, config, i, len(AGENT_CONFIGS))
            all_metrics[agent_name] = metrics
        except Exception as e:
            print(f"\n❌ ERROR training {agent_name}: {e}")
            import traceback

            traceback.print_exc()
            failed_agents.append(agent_name)
            continue

    # Training summary
    total_time = time.time() - start_time

    print("\n" + "=" * 80)
    print("📋 TRAINING SUMMARY")
    print("=" * 80)
    print(f"\nTotal training time: {total_time / 60:.2f} minutes")
    print(f"Successfully trained: {len(all_metrics)}/{len(AGENT_CONFIGS)} agents")

    if failed_agents:
        print(f"\n❌ Failed agents: {', '.join(failed_agents)}")

    # Create summary table
    if all_metrics:
        print("\n" + "=" * 80)
        print("PERFORMANCE METRICS")
        print("=" * 80 + "\n")

        summary_data = []
        for agent_name, metrics in all_metrics.items():
            summary_data.append(
                {
                    "Agent": metrics["display_name"],
                    "Accuracy": f"{metrics['accuracy']:.4f}",
                    "Precision": f"{metrics['precision']:.4f}",
                    "Recall": f"{metrics['recall']:.4f}",
                    "F1": f"{metrics['f1_score']:.4f}",
                    "ROC AUC": f"{metrics['roc_auc']:.4f}",
                    "Features": metrics["n_features"],
                    "Train Time": f"{metrics['train_time_seconds']:.1f}s",
                }
            )

        summary_df = pd.DataFrame(summary_data)
        print(summary_df.to_string(index=False))

        # Save CSV summary
        RESULTS_DIR.mkdir(exist_ok=True)  # Create directory if it doesn't exist
        csv_path = RESULTS_DIR / "training_summary.csv"
        summary_df.to_csv(csv_path, index=False)
        print(f"\n✓ Summary saved to: {csv_path}")

        # Create detailed text summary
        summary_txt_path = RESULTS_DIR / "training_summary.txt"
        with open(summary_txt_path, "w", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write("NASA EXOPLANET AGENTS - TRAINING SUMMARY\n")
            f.write("=" * 80 + "\n\n")

            f.write(f"Training Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Training Time: {total_time / 60:.2f} minutes\n")
            f.write(
                f"Successfully Trained: {len(all_metrics)}/{len(AGENT_CONFIGS)} agents\n\n"
            )

            f.write("=" * 80 + "\n")
            f.write("HYPERPARAMETERS\n")
            f.write("=" * 80 + "\n\n")
            for key, value in HYPERPARAMETERS.items():
                if key != "verbose":
                    f.write(f"  {key}: {value}\n")

            f.write("\n" + "=" * 80 + "\n")
            f.write("DATA STATISTICS\n")
            f.write("=" * 80 + "\n\n")

            # Load first agent to get overall stats
            first_agent = list(AGENT_CONFIGS.keys())[0]
            first_csv = AGENTS_DIR / first_agent / f"{first_agent}_data.csv"
            first_df = pd.read_csv(first_csv)

            f.write(f"Total Dataset Size: {len(first_df):,} samples\n")
            f.write(f"Target Distribution:\n")
            f.write(
                f"  Confirmed Planets (1): {first_df['target'].sum():,} ({first_df['target'].mean() * 100:.1f}%)\n"
            )
            f.write(
                f"  False Positives (0): {(first_df['target'] == 0).sum():,} ({(1 - first_df['target'].mean()) * 100:.1f}%)\n"
            )
            f.write(f"\nTrain/Test Split: 80% / 20%\n")

            f.write("\n" + "=" * 80 + "\n")
            f.write("AGENT PERFORMANCE METRICS\n")
            f.write("=" * 80 + "\n\n")

            for agent_name, metrics in all_metrics.items():
                f.write(f"\n{'─' * 80}\n")
                f.write(f"Agent: {metrics['display_name']}\n")
                f.write(f"{'─' * 80}\n\n")

                f.write(f"Features Used: {metrics['n_features']}\n")
                f.write(f"Training Samples: {metrics['n_train_samples']:,}\n")
                f.write(f"Testing Samples: {metrics['n_test_samples']:,}\n")
                f.write(
                    f"Training Time: {metrics['train_time_seconds']:.2f} seconds\n\n"
                )

                f.write("Performance Metrics:\n")
                f.write(f"  Accuracy:           {metrics['accuracy']:.4f}\n")
                f.write(f"  Precision:          {metrics['precision']:.4f}\n")
                f.write(f"  Recall:             {metrics['recall']:.4f}\n")
                f.write(f"  F1 Score:           {metrics['f1_score']:.4f}\n")
                f.write(f"  ROC AUC:            {metrics['roc_auc']:.4f}\n")
                f.write(f"  Average Precision:  {metrics['avg_precision']:.4f}\n")
                f.write(
                    f"  CV AUC (mean±std):  {metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}\n\n"
                )

                cm = metrics["confusion_matrix"]
                f.write("Confusion Matrix:\n")
                f.write(f"  [[TN={cm[0][0]:4d}  FP={cm[0][1]:4d}]\n")
                f.write(f"   [FN={cm[1][0]:4d}  TP={cm[1][1]:4d}]]\n")

            f.write("\n" + "=" * 80 + "\n")
            f.write("MODEL FILES LOCATION\n")
            f.write("=" * 80 + "\n\n")
            f.write("Each agent's outputs are saved in:\n")
            f.write("  agents/agent_X_name/\n")
            f.write("    ├── models/\n")
            f.write("    │   ├── lightgbm_model.pkl\n")
            f.write("    │   ├── metrics.json\n")
            f.write("    │   └── feature_importance.csv\n")
            f.write("    └── plots/\n")
            f.write("        ├── confusion_matrix.png\n")
            f.write("        ├── roc_curve.png\n")
            f.write("        ├── precision_recall_curve.png\n")
            f.write("        └── feature_importance.png\n")

            f.write("\n" + "=" * 80 + "\n")
            f.write("END OF SUMMARY\n")
            f.write("=" * 80 + "\n")

        print(f"✓ Detailed summary saved to: {summary_txt_path}")

    print("\n" + "=" * 80)
    print("✅ ALL TRAINING COMPLETED!")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
