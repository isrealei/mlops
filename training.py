"""
=============================================================
MLOps Project — Phase 3: Model Training & Experiment Tracking
=============================================================
Author: Isreal
Dataset: data/processed/demand_features.csv (output of Phase 2)

What this script does:
  1. Loads the clean processed dataset
  2. Creates a proper time-series train/validation/test split
  3. Trains 3 models in order of complexity:
       - Baseline: Linear Regression (the floor to beat)
       - Model 2:  XGBoost (strong tree-based forecaster)
       - Model 3:  LightGBM + Optuna hyperparameter tuning
  4. Logs EVERYTHING to MLflow:
       - Parameters, metrics, plots, model artefacts
       - Dataset version info and Git commit SHA
  5. Registers the best model to the MLflow Model Registry
  6. Promotes best model from Staging → Production

How to run:
  1. Start MLflow tracking server first:
       mlflow server --host 0.0.0.0 --port 5000

  2. In a new terminal, run:
       python train.py

  3. View results at: http://localhost:5000

=============================================================
"""

import os
import subprocess
import warnings
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import mlflow.lightgbm
import optuna
from mlflow.models import infer_signature
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)


# ── Config ─────────────────────────────────────────────────────────────────────

PROCESSED_DATA_PATH = "data/processed/demand_features.csv"

# MLflow settings
MLFLOW_TRACKING_URI = "http://localhost:5000"
EXPERIMENT_NAME     = "gb-energy-demand-forecasting"
MODEL_NAME          = "energy-demand-forecaster"   # Name in Model Registry

# Feature columns — inputs to the model
FEATURE_COLS = [
    "TSD",
    "ENGLAND_WALES_DEMAND",
    "EMBEDDED_WIND_GENERATION",
    "EMBEDDED_SOLAR_GENERATION",
    "hour",
    "day_of_week",
    "month",
    "is_uk_holiday",
]

# Target column — what we're predicting
TARGET_COL = "ND"

# Optuna trials for LightGBM hyperparameter search
OPTUNA_TRIALS = 30

# Directory to save plots before logging to MLflow
PLOTS_DIR = "outputs/plots"


# ── Step 1: Load data ──────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    """Loads the processed dataset from Phase 2."""
    log.info(f"Loading dataset from {PROCESSED_DATA_PATH}...")
    df = pd.read_csv(PROCESSED_DATA_PATH, parse_dates=["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)
    log.info(f"  → Shape: {df.shape}")
    log.info(f"  → Date range: {df['datetime'].min()} → {df['datetime'].max()}")
    return df


# ── Step 2: Time-series train/val/test split ───────────────────────────────────

def split_data(df: pd.DataFrame):
    """
    Splits data chronologically — NEVER randomly for time series.
    Random splits cause data leakage (future data leaks into training).

    Split:
      Train      → 2020-01-01 to 2022-12-31  (3 years, ~60%)
      Validation → 2023-01-01 to 2023-12-31  (1 year,  ~20%)
      Test       → 2024-01-01 to 2024-12-31  (1 year,  ~20%)

    Validation is used during training to tune hyperparameters.
    Test is held back completely — only used for final evaluation.
    """
    log.info("Splitting data chronologically...")

    train = df[df["datetime"] < "2023-01-01"].copy()
    val   = df[(df["datetime"] >= "2023-01-01") & (df["datetime"] < "2024-01-01")].copy()
    test  = df[df["datetime"] >= "2024-01-01"].copy()

    log.info(f"  → Train:      {len(train):,} rows ({train['datetime'].min().date()} → {train['datetime'].max().date()})")
    log.info(f"  → Validation: {len(val):,} rows ({val['datetime'].min().date()} → {val['datetime'].max().date()})")
    log.info(f"  → Test:       {len(test):,} rows ({test['datetime'].min().date()} → {test['datetime'].max().date()})")

    X_train = train[FEATURE_COLS]
    y_train = train[TARGET_COL]
    X_val   = val[FEATURE_COLS]
    y_val   = val[TARGET_COL]
    X_test  = test[FEATURE_COLS]
    y_test  = test[TARGET_COL]

    return X_train, y_train, X_val, y_val, X_test, y_test, train, val, test


# ── Step 3: Metrics ────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred) -> dict:
    """
    Computes the three standard forecasting metrics:

    MAE  — Mean Absolute Error. Average MW difference between
            predicted and actual. Easy to explain: 'off by X MW on average.'

    RMSE — Root Mean Squared Error. Penalises large errors more than MAE.
            Important for grid stability — big misses are more costly.

    MAPE — Mean Absolute Percentage Error. Error as a percentage.
            Easy for non-technical stakeholders: 'off by X% on average.'
    """
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return {"mae": round(mae, 2), "rmse": round(rmse, 2), "mape": round(mape, 4)}


# ── Step 4: Plots ──────────────────────────────────────────────────────────────

def plot_predictions(y_true, y_pred, title: str, filename: str) -> str:
    """
    Plots actual vs predicted demand for a 2-week window.
    Saves to disk so MLflow can log it as an artefact.
    """
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # Show 2 weeks of predictions — enough to see daily patterns
    n = min(336, len(y_true))  # 336 = 14 days × 24 hours
    y_true_sample = np.array(y_true)[:n]
    y_pred_sample = np.array(y_pred)[:n]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(y_true_sample, label="Actual",    color="#2196F3", linewidth=1.5)
    ax.plot(y_pred_sample, label="Predicted", color="#FF5722",
            linewidth=1.5, linestyle="--", alpha=0.85)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Hour")
    ax.set_ylabel("National Demand (MW)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    filepath = os.path.join(PLOTS_DIR, filename)
    plt.savefig(filepath, dpi=120)
    plt.close()
    return filepath


def plot_feature_importance(model, feature_names: list, title: str, filename: str) -> str:
    """Plots feature importance for tree-based models."""
    os.makedirs(PLOTS_DIR, exist_ok=True)

    importance = model.feature_importances_
    indices    = np.argsort(importance)[::-1]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(range(len(feature_names)),
                  importance[indices],
                  color="#4CAF50", alpha=0.85)
    ax.set_xticks(range(len(feature_names)))
    ax.set_xticklabels([feature_names[i] for i in indices], rotation=30, ha="right")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel("Importance Score")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()

    filepath = os.path.join(PLOTS_DIR, filename)
    plt.savefig(filepath, dpi=120)
    plt.close()
    return filepath


# ── Helper: get current git commit SHA ────────────────────────────────────────

def get_git_sha() -> str:
    """Gets the current Git commit SHA to tag MLflow runs with."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"]
        ).decode().strip()
        return sha
    except Exception:
        return "unknown"


# ── Model 1: Baseline — Linear Regression ─────────────────────────────────────

def train_baseline(X_train, y_train, X_val, y_val, X_test, y_test) -> dict:
    """
    Linear Regression with StandardScaler.
    This is your baseline — the floor every other model must beat.
    Simple, fast, and fully interpretable.
    """
    log.info("\n" + "─" * 50)
    log.info("Training Model 1: Linear Regression (Baseline)")
    log.info("─" * 50)

    with mlflow.start_run(run_name="baseline-linear-regression") as run:

        # Tag this run with metadata
        mlflow.set_tags({
            "model_type":    "linear_regression",
            "phase":         "3-training",
            "git_sha":       get_git_sha(),
            "dataset_path":  PROCESSED_DATA_PATH,
            "is_baseline":   "true",
        })

        # Build pipeline: scale features → fit linear model
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model",  LinearRegression())
        ])

        # Log hyperparameters (minimal for linear regression)
        mlflow.log_params({
            "model":       "LinearRegression",
            "scaler":      "StandardScaler",
            "features":    str(FEATURE_COLS),
            "train_years": "2020-2022",
        })

        # Train
        pipeline.fit(X_train, y_train)

        # Predict on validation and test sets
        val_preds  = pipeline.predict(X_val)
        test_preds = pipeline.predict(X_test)

        # Compute metrics
        val_metrics  = compute_metrics(y_val,  val_preds)
        test_metrics = compute_metrics(y_test, test_preds)

        # Log metrics to MLflow
        mlflow.log_metrics({
            "val_mae":   val_metrics["mae"],
            "val_rmse":  val_metrics["rmse"],
            "val_mape":  val_metrics["mape"],
            "test_mae":  test_metrics["mae"],
            "test_rmse": test_metrics["rmse"],
            "test_mape": test_metrics["mape"],
        })

        # Save and log prediction plot
        plot_path = plot_predictions(
            y_val.values, val_preds,
            "Linear Regression — Actual vs Predicted (Validation)",
            "baseline_predictions.png"
        )
        mlflow.log_artifact(plot_path, artifact_path="plots")

        # Log the model itself
        signature = infer_signature(X_train, pipeline.predict(X_train))
        mlflow.sklearn.log_model(
            pipeline,
            artifact_path="model",
            signature=signature,
            registered_model_name=None,  # Don't register baseline
        )

        run_id = run.info.run_id

    log.info(f"  ✓ Val  MAE={val_metrics['mae']:.0f} MW  RMSE={val_metrics['rmse']:.0f} MW  MAPE={val_metrics['mape']:.2f}%")
    log.info(f"  ✓ Test MAE={test_metrics['mae']:.0f} MW  RMSE={test_metrics['rmse']:.0f} MW  MAPE={test_metrics['mape']:.2f}%")
    log.info(f"  ✓ MLflow run ID: {run_id}")

    return {
        "run_id":       run_id,
        "model":        pipeline,
        "val_metrics":  val_metrics,
        "test_metrics": test_metrics,
        "val_preds":    val_preds,
        "test_preds":   test_preds,
    }


# ── Model 2: XGBoost ───────────────────────────────────────────────────────────

def train_xgboost(X_train, y_train, X_val, y_val, X_test, y_test) -> dict:
    """
    XGBoost gradient boosted trees.
    Much better than linear regression at capturing non-linear patterns
    like the interaction between hour, season, and solar generation.
    """
    log.info("\n" + "─" * 50)
    log.info("Training Model 2: XGBoost")
    log.info("─" * 50)

    params = {
        "n_estimators":      500,
        "max_depth":         6,
        "learning_rate":     0.05,
        "subsample":         0.8,
        "colsample_bytree":  0.8,
        "min_child_weight":  3,
        "reg_alpha":         0.1,   # L1 regularisation
        "reg_lambda":        1.0,   # L2 regularisation
        "random_state":      42,
        "n_jobs":            -1,
    }

    with mlflow.start_run(run_name="xgboost") as run:

        mlflow.set_tags({
            "model_type":   "xgboost",
            "phase":        "3-training",
            "git_sha":      get_git_sha(),
            "dataset_path": PROCESSED_DATA_PATH,
        })

        mlflow.log_params(params)

        # Train with early stopping on validation set
        model = xgb.XGBRegressor(**params, early_stopping_rounds=30, verbosity=0)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )

        actual_trees = model.best_iteration + 1
        mlflow.log_param("best_n_estimators", actual_trees)
        log.info(f"  → Best iteration: {actual_trees} trees")

        # Predict
        val_preds  = model.predict(X_val)
        test_preds = model.predict(X_test)

        # Metrics
        val_metrics  = compute_metrics(y_val,  val_preds)
        test_metrics = compute_metrics(y_test, test_preds)

        mlflow.log_metrics({
            "val_mae":   val_metrics["mae"],
            "val_rmse":  val_metrics["rmse"],
            "val_mape":  val_metrics["mape"],
            "test_mae":  test_metrics["mae"],
            "test_rmse": test_metrics["rmse"],
            "test_mape": test_metrics["mape"],
        })

        # Plots
        pred_plot = plot_predictions(
            y_val.values, val_preds,
            "XGBoost — Actual vs Predicted (Validation)",
            "xgboost_predictions.png"
        )
        fi_plot = plot_feature_importance(
            model, FEATURE_COLS,
            "XGBoost — Feature Importance",
            "xgboost_feature_importance.png"
        )
        mlflow.log_artifact(pred_plot, artifact_path="plots")
        mlflow.log_artifact(fi_plot,   artifact_path="plots")

        # Log model
        signature = infer_signature(X_train, model.predict(X_train))
        mlflow.xgboost.log_model(
            model,
            artifact_path="model",
            signature=signature,
        )

        run_id = run.info.run_id

    log.info(f"  ✓ Val  MAE={val_metrics['mae']:.0f} MW  RMSE={val_metrics['rmse']:.0f} MW  MAPE={val_metrics['mape']:.2f}%")
    log.info(f"  ✓ Test MAE={test_metrics['mae']:.0f} MW  RMSE={test_metrics['rmse']:.0f} MW  MAPE={test_metrics['mape']:.2f}%")
    log.info(f"  ✓ MLflow run ID: {run_id}")

    return {
        "run_id":       run_id,
        "model":        model,
        "val_metrics":  val_metrics,
        "test_metrics": test_metrics,
        "val_preds":    val_preds,
        "test_preds":   test_preds,
    }


# ── Model 3: LightGBM + Optuna hyperparameter tuning ──────────────────────────

def train_lightgbm_optuna(X_train, y_train, X_val, y_val, X_test, y_test) -> dict:
    """
    LightGBM with Optuna hyperparameter optimisation.

    Optuna runs OPTUNA_TRIALS experiments, each time trying different
    hyperparameter combinations. It uses Bayesian optimisation — smarter
    than random search, it learns which areas of the parameter space
    look promising and focuses there.

    Each Optuna trial is logged as a nested MLflow run so you can
    inspect every combination that was tried.
    """
    log.info("\n" + "─" * 50)
    log.info(f"Training Model 3: LightGBM + Optuna ({OPTUNA_TRIALS} trials)")
    log.info("─" * 50)

    with mlflow.start_run(run_name="lightgbm-optuna") as parent_run:

        mlflow.set_tags({
            "model_type":    "lightgbm",
            "phase":         "3-training",
            "git_sha":       get_git_sha(),
            "dataset_path":  PROCESSED_DATA_PATH,
            "tuning_method": "optuna-bayesian",
            "optuna_trials": str(OPTUNA_TRIALS),
        })

        # ── Optuna objective function ──────────────────────────────────────
        def objective(trial):
            """
            Optuna calls this function OPTUNA_TRIALS times.
            Each call tries a different set of hyperparameters and
            returns the validation RMSE — Optuna tries to minimise this.
            """
            params = {
                "n_estimators":      trial.suggest_int("n_estimators", 200, 1000),
                "max_depth":         trial.suggest_int("max_depth", 3, 8),
                "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "num_leaves":        trial.suggest_int("num_leaves", 20, 150),
                "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
                "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
                "reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 1.0, log=True),
                "random_state":      42,
                "n_jobs":            -1,
                "verbose":           -1,
            }

            # Log each trial as a nested run inside the parent
            with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
                mlflow.log_params(params)

                model = lgb.LGBMRegressor(**params)
                model.fit(
                    X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    callbacks=[lgb.early_stopping(30, verbose=False),
                               lgb.log_evaluation(period=-1)]
                )

                val_preds   = model.predict(X_val)
                val_metrics = compute_metrics(y_val, val_preds)

                mlflow.log_metrics({
                    "val_mae":  val_metrics["mae"],
                    "val_rmse": val_metrics["rmse"],
                    "val_mape": val_metrics["mape"],
                })

            return val_metrics["rmse"]

        # ── Run the Optuna study ───────────────────────────────────────────
        log.info(f"  Running {OPTUNA_TRIALS} Optuna trials — this takes a few minutes...")
        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=OPTUNA_TRIALS, show_progress_bar=False)

        best_params = study.best_params
        best_params.update({"random_state": 42, "n_jobs": -1, "verbose": -1})

        log.info(f"  → Best trial RMSE: {study.best_value:.2f} MW")
        log.info(f"  → Best params: {best_params}")

        # ── Train final model with best params ─────────────────────────────
        log.info("  Training final LightGBM with best params...")
        final_model = lgb.LGBMRegressor(**best_params)
        final_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(30, verbose=False),
                       lgb.log_evaluation(period=-1)]
        )

        # Predict
        val_preds  = final_model.predict(X_val)
        test_preds = final_model.predict(X_test)

        # Metrics
        val_metrics  = compute_metrics(y_val,  val_preds)
        test_metrics = compute_metrics(y_test, test_preds)

        # Log best params and final metrics to parent run
        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_metrics({
            "val_mae":   val_metrics["mae"],
            "val_rmse":  val_metrics["rmse"],
            "val_mape":  val_metrics["mape"],
            "test_mae":  test_metrics["mae"],
            "test_rmse": test_metrics["rmse"],
            "test_mape": test_metrics["mape"],
            "optuna_best_val_rmse": study.best_value,
            "optuna_n_trials":      OPTUNA_TRIALS,
        })

        # Plots
        pred_plot = plot_predictions(
            y_val.values, val_preds,
            "LightGBM + Optuna — Actual vs Predicted (Validation)",
            "lgbm_predictions.png"
        )
        fi_plot = plot_feature_importance(
            final_model, FEATURE_COLS,
            "LightGBM — Feature Importance",
            "lgbm_feature_importance.png"
        )
        mlflow.log_artifact(pred_plot, artifact_path="plots")
        mlflow.log_artifact(fi_plot,   artifact_path="plots")

        # Log model
        signature = infer_signature(X_train, final_model.predict(X_train))
        mlflow.lightgbm.log_model(
            final_model,
            artifact_path="model",
            signature=signature,
        )

        run_id = parent_run.info.run_id

    log.info(f"  ✓ Val  MAE={val_metrics['mae']:.0f} MW  RMSE={val_metrics['rmse']:.0f} MW  MAPE={val_metrics['mape']:.2f}%")
    log.info(f"  ✓ Test MAE={test_metrics['mae']:.0f} MW  RMSE={test_metrics['rmse']:.0f} MW  MAPE={test_metrics['mape']:.2f}%")
    log.info(f"  ✓ MLflow run ID: {run_id}")

    return {
        "run_id":       run_id,
        "model":        final_model,
        "val_metrics":  val_metrics,
        "test_metrics": test_metrics,
        "val_preds":    val_preds,
        "test_preds":   test_preds,
        "best_params":  best_params,
    }


# ── Step 5: Compare models and register the best one ──────────────────────────

def register_best_model(results: dict) -> None:
    """
    Compares all three models by test RMSE.
    Registers the best performing model to the MLflow Model Registry
    and promotes it to Production.

    The Model Registry is the source of truth for your serving layer —
    Phase 5 (KServe) will pull the Production model from here.
    """
    log.info("\n" + "─" * 50)
    log.info("Comparing models and registering best to Model Registry")
    log.info("─" * 50)

    # Print comparison table
    log.info(f"\n{'Model':<30} {'Val RMSE':>10} {'Test RMSE':>10} {'Test MAPE':>10}")
    log.info("─" * 65)
    for name, result in results.items():
        log.info(
            f"{name:<30} "
            f"{result['val_metrics']['rmse']:>10.0f} "
            f"{result['test_metrics']['rmse']:>10.0f} "
            f"{result['test_metrics']['mape']:>9.2f}%"
        )

    # Find best model by test RMSE (lower is better)
    best_name = min(results, key=lambda k: results[k]["test_metrics"]["rmse"])
    best      = results[best_name]

    log.info(f"\n  🏆 Best model: {best_name}")
    log.info(f"     Test RMSE: {best['test_metrics']['rmse']:.0f} MW")
    log.info(f"     Test MAPE: {best['test_metrics']['mape']:.2f}%")

    # Register the best model
    model_uri = f"runs:/{best['run_id']}/model"
    log.info(f"\n  Registering {best_name} to Model Registry as '{MODEL_NAME}'...")

    registered = mlflow.register_model(
        model_uri=model_uri,
        name=MODEL_NAME,
    )

    log.info(f"  ✓ Registered as version: {registered.version}")

    # Transition to Production
    client = mlflow.tracking.MlflowClient()
    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=registered.version,
        stage="Production",
        archive_existing_versions=True,  # Move old Production to Archived
    )

    log.info(f"  ✓ Model version {registered.version} promoted to Production")
    log.info(f"  ✓ Previous Production versions archived automatically")
    log.info(f"\n  View in MLflow UI → http://localhost:5000/#/models/{MODEL_NAME}")


# ── Main pipeline ──────────────────────────────────────────────────────────────

def run_pipeline():
    log.info("=" * 60)
    log.info("MLOps Phase 3 — Model Training & Experiment Tracking")
    log.info("=" * 60)

    # Connect to MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    log.info(f"MLflow tracking URI: {MLFLOW_TRACKING_URI}")
    log.info(f"Experiment: {EXPERIMENT_NAME}")

    # Load and split data
    df = load_data()
    X_train, y_train, X_val, y_val, X_test, y_test, train, val, test = split_data(df)

    # Train all three models
    baseline_result = train_baseline(X_train, y_train, X_val, y_val, X_test, y_test)
    xgb_result      = train_xgboost(X_train, y_train, X_val, y_val, X_test, y_test)
    lgbm_result     = train_lightgbm_optuna(X_train, y_train, X_val, y_val, X_test, y_test)

    # Compare and register best
    results = {
        "baseline-linear-regression": baseline_result,
        "xgboost":                    xgb_result,
        "lightgbm-optuna":            lgbm_result,
    }
    register_best_model(results)

    log.info("\n" + "=" * 60)
    log.info("✅ Phase 3 complete.")
    log.info("   Open MLflow UI at http://localhost:5000")
    log.info("   → Experiments tab: compare all runs side by side")
    log.info("   → Models tab: see your registered Production model")
    log.info("=" * 60)
    log.info("Next: Phase 4 — Kubeflow Pipelines to orchestrate this workflow")


if __name__ == "__main__":
    run_pipeline()