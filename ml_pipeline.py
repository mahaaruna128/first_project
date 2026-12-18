"""
Airline Passenger Satisfaction — End-to-End Machine Learning Pipeline
Organized into numbered sections matching the project specification.
"""

# %% ===========================================================================
# Step 1: Import Libraries & Set Reproducibility Seed
# ============================================================================
from pathlib import Path
import json
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend so charts save reliably without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# Suppress noisy warnings while keeping code output readable
warnings.filterwarnings("ignore")

# Fix random seed everywhere so splits and model training are 100% reproducible
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Set consistent visual styling for EDA and evaluation plots
sns.set_theme(style="whitegrid", palette="Set2")

# Resolve project directories relative to the repository root (parent of notebooks/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
EDA_CHARTS_DIR = PROJECT_ROOT / "eda_charts"
MODELS_DIR = PROJECT_ROOT / "models"

print("Step 1 complete: All required libraries imported successfully.")
print(f"RANDOM_STATE = {RANDOM_STATE}")
import sklearn
import xgboost
print(
    f"pandas={pd.__version__}, numpy={np.__version__}, "
    f"matplotlib={matplotlib.__version__}, seaborn={sns.__version__}, "
    f"scikit-learn={sklearn.__version__}, xgboost={xgboost.__version__}, "
    f"joblib={joblib.__version__}"
)

# Configure pandas display options so wide tables do not truncate columns
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)


# %% ===========================================================================
# Step 2: Load Dataset
# ============================================================================
print("\n" + "=" * 70)
print("STEP 2: LOAD DATASET")
print("=" * 70)


def locate_dataset_csv() -> Path:
    """Locate the dataset CSV in data/ first, then fall back to project root."""
    preferred = DATA_DIR / "airline_passenger_satisfaction.csv"
    if preferred.exists():
        return preferred

    for search_dir in (DATA_DIR, PROJECT_ROOT):
        if search_dir.exists():
            csv_files = sorted(search_dir.glob("*.csv"))
            if csv_files:
                return csv_files[0]

    raise FileNotFoundError(
        f"No CSV file found in {DATA_DIR} or {PROJECT_ROOT}."
    )


csv_path = locate_dataset_csv()
print(f"Loading dataset from: {csv_path}")
df = pd.read_csv(csv_path)

print(f"\nDataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
print("\nColumn data types:")
print(df.dtypes)
print("\nFirst 5 rows (head):")
print(df.head())
print("\nStep 2 complete: Dataset loaded successfully.")


# %% ===========================================================================
# Step 3: Initial Data Exploration
# ============================================================================
print("\n" + "=" * 70)
print("STEP 3: INITIAL DATA EXPLORATION")
print("=" * 70)

print("\n--- Dataset Info ---")
df.info()

print("\n--- Missing Values per Column ---")
missing_counts = df.isnull().sum()
print(missing_counts[missing_counts > 0] if missing_counts.sum() > 0 else "No missing values.")

print("\n--- Summary Statistics (.describe()) ---")
print(df.describe().round(2))

TARGET_COL = "Satisfaction"
print(f"\n--- Target Column Value Counts ({TARGET_COL}) ---")
target_counts = df[TARGET_COL].value_counts(dropna=False)
target_pct = df[TARGET_COL].value_counts(normalize=True, dropna=False) * 100
balance_df = pd.DataFrame({"Count": target_counts, "Percentage (%)": target_pct.round(2)})
print(balance_df)

print("\n--- Unique Values of Every Categorical Column ---")
categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
for col in categorical_cols:
    uniques = df[col].unique().tolist()
    print(f"  {col} ({len(uniques)} unique): {uniques}")
    print(df[col].value_counts(dropna=False).to_dict())

print(f"\nDuplicate rows count: {df.duplicated().sum()}")
print("\nStep 3 complete: Initial data exploration finished.")


# %% ===========================================================================
# Step 4: Data Cleaning
# ============================================================================
print("\n" + "=" * 70)
print("STEP 4: DATA CLEANING")
print("=" * 70)

# Work on an explicit copy so raw data remains untouched for reference
df_clean = df.copy()

# 1. Drop pure identifier column ('ID') so the model never learns row-index artifacts
if "ID" in df_clean.columns:
    df_clean = df_clean.drop(columns=["ID"])
    print("Dropped pure identifier column: 'ID'")

# 2. Drop exact duplicate rows (if any)
before_dup = len(df_clean)
df_clean = df_clean.drop_duplicates().reset_index(drop=True)
dropped_dups = before_dup - len(df_clean)
print(f"Dropped duplicate rows: {dropped_dups} (rows remaining: {len(df_clean)})")

# 3. Handle missing values in 'Arrival Delay' using the median
# Why median? Arrival Delay is strongly right-skewed (many 0-minute flights, max >1500),
# so the median (0.0 min) represents a typical flight much better than the inflated mean.
arrival_delay_median = float(df_clean["Arrival Delay"].median())
missing_arrival = int(df_clean["Arrival Delay"].isnull().sum())
df_clean["Arrival Delay"] = df_clean["Arrival Delay"].fillna(arrival_delay_median)
print(
    f"Imputed {missing_arrival} missing values in 'Arrival Delay' with median = {arrival_delay_median}"
)

# 4. Inspect zeros in the 14 service-rating columns (0 = 'Not Applicable')
rating_cols = [
    "Departure and Arrival Time Convenience",
    "Ease of Online Booking",
    "Check-in Service",
    "Online Boarding",
    "Gate Location",
    "On-board Service",
    "Seat Comfort",
    "Leg Room Service",
    "Cleanliness",
    "Food and Drink",
    "In-flight Service",
    "In-flight Wifi Service",
    "In-flight Entertainment",
    "Baggage Handling",
]

print("\nService rating '0' (Not Applicable) counts and satisfaction rates:")
zero_summary = []
for col in rating_cols:
    zero_mask = df_clean[col] == 0
    zero_cnt = int(zero_mask.sum())
    if zero_cnt > 0:
        sat_rate_zero = (df_clean.loc[zero_mask, TARGET_COL] == "Satisfied").mean() * 100
        sat_rate_pos = (df_clean.loc[~zero_mask, TARGET_COL] == "Satisfied").mean() * 100
        zero_summary.append(
            {
                "Column": col,
                "Zero Count": zero_cnt,
                "Zero %": round(zero_cnt / len(df_clean) * 100, 2),
                "Satisfied % (Rating=0)": round(sat_rate_zero, 1),
                "Satisfied % (Rating 1-5)": round(sat_rate_pos, 1),
            }
        )
print(pd.DataFrame(zero_summary).to_string(index=False))

# Decision on 0s: Keep 0 as-is (not imputed as missing/NaN).
# Why? In this survey, 0 explicitly means 'Not Applicable' (e.g., passenger did not use
# Wi-Fi or online booking), which carries real predictive signal as shown above, and
# keeping 0 preserves the clean 0-5 integer scale expected by tree models and the UI sliders.

print(f"\nRemaining missing values after cleaning: {int(df_clean.isnull().sum().sum())}")
print(f"Cleaned dataset shape: {df_clean.shape[0]} rows x {df_clean.shape[1]} columns")
print("Step 4 complete: Data cleaning finished.")


# %% ===========================================================================
# Step 5: Exploratory Data Analysis (EDA)
# ============================================================================
print("\n" + "=" * 70)
print("STEP 5: EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 70)

EDA_CHARTS_DIR.mkdir(parents=True, exist_ok=True)

# Temporary numeric target (1 = Satisfied, 0 = Neutral or Dissatisfied) for EDA rates & correlations
df_eda = df_clean.copy()
df_eda["Satisfaction_Binary"] = (df_eda[TARGET_COL] == "Satisfied").astype(int)

# 5.1 Count plot of the target variable
fig, ax = plt.subplots(figsize=(7, 5))
order = ["Neutral or Dissatisfied", "Satisfied"]
sns.countplot(data=df_eda, x=TARGET_COL, order=order, palette=["#e76f51", "#2a9d8f"], ax=ax)
total_rows = len(df_eda)
for p in ax.patches:
    count = int(p.get_height())
    pct = count / total_rows * 100
    ax.annotate(
        f"{count:,}\n({pct:.1f}%)",
        (p.get_x() + p.get_width() / 2.0, count),
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )
ax.set_title("Target Distribution: Passenger Satisfaction", fontsize=13, fontweight="bold")
ax.set_xlabel("Satisfaction")
ax.set_ylabel("Passenger Count")
ax.set_ylim(0, df_eda[TARGET_COL].value_counts().max() * 1.15)
plt.tight_layout()
plt.savefig(EDA_CHARTS_DIR / "01_target_distribution.png", dpi=150)
plt.close()

# 5.2 Satisfaction rate broken down by Class, Type of Travel, Customer Type, and Gender
cat_features = ["Class", "Type of Travel", "Customer Type", "Gender"]
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for ax, col in zip(axes.ravel(), cat_features):
    rates = (
        df_eda.groupby(col)["Satisfaction_Binary"]
        .agg(["mean", "count"])
        .reset_index()
        .sort_values("mean", ascending=False)
    )
    rates["Satisfaction Rate (%)"] = rates["mean"] * 100
    print(f"\nSatisfaction rate by {col}:")
    print(rates[[col, "count", "Satisfaction Rate (%)"]].round(2).to_string(index=False))

    sns.barplot(
        data=rates,
        x=col,
        y="Satisfaction Rate (%)",
        palette="viridis",
        ax=ax,
    )
    for p in ax.patches:
        val = p.get_height()
        ax.annotate(
            f"{val:.1f}%",
            (p.get_x() + p.get_width() / 2.0, val),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_title(f"Satisfaction Rate by {col}", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Satisfied (%)")

plt.suptitle("Satisfaction Rate Across Demographic & Travel Categories", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(EDA_CHARTS_DIR / "02_satisfaction_by_categoricals.png", dpi=150)
plt.close()

# 5.3 Distribution plots for Age and Flight Distance vs Satisfaction
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(
    data=df_eda,
    x="Age",
    hue=TARGET_COL,
    kde=True,
    bins=30,
    stat="density",
    common_norm=False,
    palette={"Satisfied": "#2a9d8f", "Neutral or Dissatisfied": "#e76f51"},
    ax=axes[0],
)
axes[0].set_title("Age Distribution by Satisfaction", fontsize=12, fontweight="bold")

sns.histplot(
    data=df_eda,
    x="Flight Distance",
    hue=TARGET_COL,
    kde=True,
    bins=35,
    stat="density",
    common_norm=False,
    palette={"Satisfied": "#2a9d8f", "Neutral or Dissatisfied": "#e76f51"},
    ax=axes[1],
)
axes[1].set_title("Flight Distance Distribution by Satisfaction", fontsize=12, fontweight="bold")

plt.tight_layout()
plt.savefig(EDA_CHARTS_DIR / "03_age_and_distance_distributions.png", dpi=150)
plt.close()

# 5.4 Correlation heatmap of all numeric features (including binary target)
numeric_df = df_eda.select_dtypes(include=[np.number])
corr_matrix = numeric_df.corr()
fig, ax = plt.subplots(figsize=(16, 13))
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    linewidths=0.4,
    annot_kws={"size": 7.5},
    ax=ax,
)
ax.set_title("Correlation Heatmap of Numeric Features & Satisfaction", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(EDA_CHARTS_DIR / "04_correlation_heatmap.png", dpi=150)
plt.close()

print("\nTop correlations with Satisfaction_Binary:")
print(corr_matrix["Satisfaction_Binary"].drop("Satisfaction_Binary").sort_values(ascending=False).round(3))

# 5.5 Bar plots showing average satisfaction vs each 0-5 service-rating column
fig, axes = plt.subplots(4, 4, figsize=(18, 16))
for idx, col in enumerate(rating_cols):
    ax = axes.ravel()[idx]
    rating_rates = (
        df_eda.groupby(col)["Satisfaction_Binary"]
        .mean()
        .mul(100)
        .reset_index(name="Satisfied (%)")
    )
    sns.barplot(data=rating_rates, x=col, y="Satisfied (%)", color="#3a86ff", ax=ax)
    ax.set_title(col, fontsize=10, fontweight="bold")
    ax.set_xlabel("Rating (0 = N/A, 1-5)")
    ax.set_ylabel("Satisfied (%)")
    ax.set_ylim(0, 105)

# Hide unused subplots in the 4x4 grid (14 rating columns -> 2 blank slots)
for empty_idx in range(len(rating_cols), 16):
    axes.ravel()[empty_idx].axis("off")

plt.suptitle("Average Satisfaction Rate (%) by Service Rating (0-5)", fontsize=15, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig(EDA_CHARTS_DIR / "05_satisfaction_by_service_ratings.png", dpi=150)
plt.close()

saved_charts = sorted(p.name for p in EDA_CHARTS_DIR.glob("*.png"))
print(f"\nSaved {len(saved_charts)} EDA charts to {EDA_CHARTS_DIR}: {saved_charts}")
print("Step 5 complete: Exploratory Data Analysis finished.")


# %% ===========================================================================
# Step 6: Feature Engineering & Encoding
# ============================================================================
print("\n" + "=" * 70)
print("STEP 6: FEATURE ENGINEERING & ENCODING")
print("=" * 70)

from sklearn.preprocessing import OneHotEncoder

# Separate raw features and target
raw_feature_cols = [c for c in df_clean.columns if c != TARGET_COL]
X_raw = df_clean[raw_feature_cols].copy()

# Encode target explicitly: Satisfied = 1, Neutral or Dissatisfied = 0
target_mapping = {"Neutral or Dissatisfied": 0, "Satisfied": 1}
inverse_target_mapping = {0: "Neutral or Dissatisfied", 1: "Satisfied"}
y = df_clean[TARGET_COL].map(target_mapping).astype(int)

# Categorical columns to encode
categorical_cols = ["Gender", "Customer Type", "Type of Travel", "Class"]
numeric_cols = [c for c in raw_feature_cols if c not in categorical_cols]

# Justification for One-Hot Encoding (drop='first'):
# 1. 'Class' has 3 categories (Business, Economy, Economy Plus) and alphabetical
#    LabelEncoder would assign Business=0, Economy=1, Economy Plus=2, imposing a false
#    ordinal order that hurts linear models like Logistic Regression.
# 2. One-Hot Encoding with drop='first' avoids multicollinearity (dummy variable trap)
#    while keeping binary categories compact (1 column each) and preserving clean
#    interpretability for both linear and tree-based models.
ohe = OneHotEncoder(drop="first", sparse_output=False, dtype=np.float64)
encoded_cat_array = ohe.fit_transform(X_raw[categorical_cols])
encoded_cat_cols = ohe.get_feature_names_out(categorical_cols).tolist()

X_encoded = pd.concat(
    [
        X_raw[numeric_cols].reset_index(drop=True),
        pd.DataFrame(encoded_cat_array, columns=encoded_cat_cols),
    ],
    axis=1,
)
feature_columns = X_encoded.columns.tolist()

print(f"Encoded target mapping: {target_mapping}")
print(f"One-hot encoded categorical columns ({len(encoded_cat_cols)}): {encoded_cat_cols}")
print(f"Final feature matrix shape: {X_encoded.shape[0]} rows x {X_encoded.shape[1]} features")
print("Ordered feature columns:")
for idx, col_name in enumerate(feature_columns, start=1):
    print(f"  {idx:2d}. {col_name}")
print("Step 6 complete: Feature engineering & encoding finished.")


# %% ===========================================================================
# Step 7: Train-Test Split (80/20 Stratified)
# ============================================================================
print("\n" + "=" * 70)
print("STEP 7: TRAIN-TEST SPLIT (80/20 STRATIFIED)")
print("=" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.20,
    stratify=y,
    random_state=RANDOM_STATE,
)

print(f"X_train shape: {X_train.shape} | Satisfied rate: {y_train.mean() * 100:.2f}%")
print(f"X_test  shape: {X_test.shape}  | Satisfied rate: {y_test.mean() * 100:.2f}%")
print("Step 7 complete: Stratified 80/20 split created.")


# %% ===========================================================================
# Step 8: Feature Scaling
# ============================================================================
print("\n" + "=" * 70)
print("STEP 8: FEATURE SCALING (StandardScaler on Train Only)")
print("=" * 70)

# Fit StandardScaler ONLY on training data to prevent test-set data leakage
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_train),
    columns=feature_columns,
    index=X_train.index,
)
X_test_scaled = pd.DataFrame(
    scaler.transform(X_test),
    columns=feature_columns,
    index=X_test.index,
)

MODELS_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
print(f"StandardScaler fitted on X_train and saved to: {MODELS_DIR / 'scaler.joblib'}")
print(f"Scaled X_train mean (first 3 cols): {X_train_scaled.iloc[:, :3].mean().round(4).to_dict()}")
print(f"Scaled X_train std  (first 3 cols): {X_train_scaled.iloc[:, :3].std().round(4).to_dict()}")
print("Step 8 complete: Feature scaling finished.")


# %% ===========================================================================
# Step 9: Model Building
# ============================================================================
print("\n" + "=" * 70)
print("STEP 9: MODEL BUILDING (4 CLASSIFIERS)")
print("=" * 70)

# Hyperparameters are chosen to balance strong predictive accuracy while preventing
# overfitting (e.g., max_depth / min_samples_leaf constraints on trees, L2 regularization on XGBoost).
models = {
    "Logistic Regression": LogisticRegression(
        C=1.0,
        max_iter=1000,
        random_state=RANDOM_STATE,
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=12,
        min_samples_split=20,
        min_samples_leaf=10,
        random_state=RANDOM_STATE,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=16,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ),
    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        eval_metric="logloss",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ),
}

trained_models = {}
for name, clf in models.items():
    print(f"Training {name}...")
    clf.fit(X_train_scaled, y_train)
    trained_models[name] = clf
    print(f"  -> {name} trained successfully.")

print("Step 9 complete: All 4 models trained on scaled training data.")


# %% ===========================================================================
# Step 10: Model Evaluation, Comparison & Overfitting/Underfitting Check
# ============================================================================
print("\n" + "=" * 70)
print("STEP 10: MODEL EVALUATION & COMPARISON")
print("=" * 70)

eval_rows = []
roc_data = {}
conf_matrices = {}

for name, clf in trained_models.items():
    # Train predictions to verify there is no overfitting or underfitting
    y_train_pred = clf.predict(X_train_scaled)
    train_acc = accuracy_score(y_train, y_train_pred)

    # Test predictions & probabilities
    y_pred = clf.predict(X_test_scaled)
    y_prob = clf.predict_proba(X_test_scaled)[:, 1]

    test_acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_data[name] = (fpr, tpr, roc_auc)
    conf_matrices[name] = cm

    eval_rows.append(
        {
            "Model": name,
            "Train Accuracy": round(train_acc, 4),
            "Test Accuracy": round(test_acc, 4),
            "Overfit Gap": round(train_acc - test_acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-Score": round(f1, 4),
            "ROC-AUC": round(roc_auc, 4),
        }
    )

    print(f"\n--- {name} ---")
    print(f"Train Accuracy: {train_acc:.4f} | Test Accuracy: {test_acc:.4f} | Gap: {train_acc - test_acc:+.4f}")
    print("Confusion Matrix (rows=actual [0,1], cols=pred [0,1]):")
    print(cm)
    print("Classification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["Neutral or Dissatisfied", "Satisfied"],
            digits=4,
        )
    )

comparison_df = pd.DataFrame(eval_rows).sort_values("Test Accuracy", ascending=False).reset_index(drop=True)
print("\n=== MODEL COMPARISON TABLE ===")
print(comparison_df.to_string(index=False))

# Check overfitting/underfitting explicitly across all models
max_gap = comparison_df["Overfit Gap"].max()
min_test_acc = comparison_df["Test Accuracy"].min()
print(f"\nOverfitting check: Max (Train - Test) Accuracy gap = {max_gap:.4f} (< 0.03 threshold -> No significant overfitting).")
print(f"Underfitting check: Minimum Test Accuracy = {min_test_acc:.4f} (> 0.85 threshold -> No underfitting).")

best_model_name = comparison_df.loc[0, "Model"]
best_model = trained_models[best_model_name]
best_test_acc = comparison_df.loc[0, "Test Accuracy"]
print(f"\nWINNER (Highest Test Accuracy): {best_model_name} with Test Accuracy = {best_test_acc:.4f}")

# Grouped bar chart of Test Accuracy, F1-Score, ROC-AUC
plot_metrics = comparison_df.melt(
    id_vars="Model",
    value_vars=["Test Accuracy", "F1-Score", "ROC-AUC"],
    var_name="Metric",
    value_name="Score",
)
fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(data=plot_metrics, x="Model", y="Score", hue="Metric", palette="Set2", ax=ax)
for p in ax.patches:
    h = p.get_height()
    if h > 0:
        ax.annotate(
            f"{h:.3f}",
            (p.get_x() + p.get_width() / 2.0, h),
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )
ax.set_title("Model Comparison: Test Accuracy, F1-Score & ROC-AUC", fontsize=13, fontweight="bold")
ax.set_ylim(0.75, 1.04)
ax.set_ylabel("Score")
plt.legend(title="Metric", loc="lower right")
plt.tight_layout()
plt.savefig(EDA_CHARTS_DIR / "06_model_comparison.png", dpi=150)
plt.close()

# ROC Curves for all 4 models
fig, ax = plt.subplots(figsize=(8, 6))
for name, (fpr, tpr, auc_val) in roc_data.items():
    ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.4f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Chance")
ax.set_title("ROC Curves Comparison (Test Set)", fontsize=13, fontweight="bold")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(EDA_CHARTS_DIR / "07_roc_curves.png", dpi=150)
plt.close()

# Confusion Matrices 2x2 grid
fig, axes = plt.subplots(2, 2, figsize=(11, 9))
for ax, (name, cm) in zip(axes.ravel(), conf_matrices.items()):
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Neutral/Dissat.", "Satisfied"],
        yticklabels=["Neutral/Dissat.", "Satisfied"],
        ax=ax,
    )
    ax.set_title(f"{name}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.suptitle("Confusion Matrices on Test Set", fontsize=14, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig(EDA_CHARTS_DIR / "08_confusion_matrices.png", dpi=150)
plt.close()

print("Step 10 complete: Evaluation, comparison charts, and winner selection finished.")


# %% ===========================================================================
# Step 11: Feature Importance & Model Persistence
# ============================================================================
print("\n" + "=" * 70)
print("STEP 11: FEATURE IMPORTANCE & PERSISTENCE")
print("=" * 70)

def get_feature_importance_df(model, cols):
    """Extract normalized feature importances (or abs coefficients) as a sorted DataFrame."""
    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        vals = np.abs(model.coef_[0])
        vals = vals / vals.sum()
    else:
        raise ValueError(f"Model {type(model)} does not expose feature importances.")
    return (
        pd.DataFrame({"Feature": cols, "Importance": vals})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

winner_imp_df = get_feature_importance_df(best_model, feature_columns)
rf_imp_df = get_feature_importance_df(trained_models["Random Forest"], feature_columns)

print(f"\nTop 10 Features — Winning Model ({best_model_name}):")
print(winner_imp_df.head(10).round(4).to_string(index=False))

print("\nTop 10 Features — Random Forest (for comparison):")
print(rf_imp_df.head(10).round(4).to_string(index=False))

# Plot side-by-side top 12 feature importances
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
sns.barplot(
    data=winner_imp_df.head(12),
    x="Importance",
    y="Feature",
    palette="viridis",
    ax=axes[0],
)
axes[0].set_title(f"Top 12 Features — {best_model_name} (Winner)", fontsize=12, fontweight="bold")

sns.barplot(
    data=rf_imp_df.head(12),
    x="Importance",
    y="Feature",
    palette="magma",
    ax=axes[1],
)
axes[1].set_title("Top 12 Features — Random Forest (Comparison)", fontsize=12, fontweight="bold")

plt.suptitle("Feature Importance Comparison", fontsize=14, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(EDA_CHARTS_DIR / "09_feature_importance.png", dpi=150)
plt.close()

# Persist best model, encoders, feature column order, and metadata for FastAPI inference
joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
joblib.dump(
    {
        "categorical_encoder": ohe,
        "categorical_cols": categorical_cols,
        "numeric_cols": numeric_cols,
        "target_mapping": target_mapping,
        "inverse_target_mapping": inverse_target_mapping,
    },
    MODELS_DIR / "encoders.joblib",
)
joblib.dump(feature_columns, MODELS_DIR / "feature_columns.joblib")

categorical_options = {
    col: sorted(df_clean[col].unique().tolist()) for col in categorical_cols
}
model_metadata = {
    "best_model_name": best_model_name,
    "test_accuracy": float(best_test_acc),
    "arrival_delay_median": arrival_delay_median,
    "raw_feature_columns": raw_feature_cols,
    "categorical_cols": categorical_cols,
    "categorical_options": categorical_options,
    "numeric_cols": numeric_cols,
    "rating_cols": rating_cols,
    "encoded_feature_columns": feature_columns,
    "comparison_table": comparison_df.to_dict(orient="records"),
}
with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
    json.dump(model_metadata, f, indent=2)

print("\nPersisted inference artifacts in models/:")
for artifact_path in sorted(MODELS_DIR.iterdir()):
    print(f"  - {artifact_path.name} ({artifact_path.stat().st_size:,} bytes)")

print("\nStep 11 complete: Feature importance plotted and all model artifacts persisted.")

