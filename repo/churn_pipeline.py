"""
CM2604 Machine Learning - Individual Coursework Part 01
Telco Customer Churn: binary classification with KNN, Logistic Regression
and Random Forest.

Run:  python churn_pipeline.py
Output: figures in ./figures, metrics in ./results/*.csv|json
"""
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve, ConfusionMatrixDisplay)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
PAL = {"No": "#4C72B0", "Yes": "#C44E52"}

# ----------------------------------------------------------------------------
# 1. LOAD AND INSPECT
# ----------------------------------------------------------------------------
df = pd.read_csv("telco.csv")
print("Shape:", df.shape)
info = {
    "rows": int(df.shape[0]),
    "columns": int(df.shape[1]),
    "duplicates": int(df.duplicated().sum()),
    "duplicate_ids": int(df["customerID"].duplicated().sum()),
}

# TotalCharges is stored as text because 11 rows contain a blank string.
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
info["missing_totalcharges"] = int(df["TotalCharges"].isna().sum())
info["missing_rows_tenure"] = df.loc[df["TotalCharges"].isna(), "tenure"].tolist()
# These 11 customers all have tenure == 0 (brand-new, not yet billed), so
# TotalCharges = 0 is the logically correct value rather than a statistical guess.
df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

df = df.drop(columns=["customerID"])
df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
df["y"] = (df["Churn"] == "Yes").astype(int)

churn_rate = df["y"].mean()
info["churn_rate"] = float(churn_rate)
print(info)

# ----------------------------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS
# ----------------------------------------------------------------------------
num_cols_raw = ["tenure", "MonthlyCharges", "TotalCharges"]
cat_cols_raw = [c for c in df.columns if c not in num_cols_raw + ["Churn", "y"]]

# 2.1 Class balance
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
counts = df["Churn"].value_counts()
ax[0].bar(counts.index, counts.values, color=[PAL[i] for i in counts.index])
for i, v in enumerate(counts.values):
    ax[0].text(i, v + 60, f"{v} ({v / len(df):.1%})", ha="center")
ax[0].set_title("Class distribution"); ax[0].set_ylabel("Customers")
ax[1].pie(counts.values, labels=counts.index, autopct="%1.1f%%",
          colors=[PAL[i] for i in counts.index], startangle=90)
ax[1].set_title("Churn share")
plt.tight_layout(); plt.savefig("figures/01_class_distribution.png", dpi=160); plt.close()

# 2.2 Numeric distributions by churn
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for a, c in zip(axes, num_cols_raw):
    sns.histplot(data=df, x=c, hue="Churn", kde=True, stat="density",
                 common_norm=False, palette=PAL, ax=a, element="step")
    a.set_title(f"{c} by churn")
plt.tight_layout(); plt.savefig("figures/02_numeric_distributions.png", dpi=160); plt.close()

# 2.3 Boxplots (outlier check)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
for a, c in zip(axes, num_cols_raw):
    sns.boxplot(data=df, x="Churn", y=c, palette=PAL, ax=a)
    a.set_title(f"{c} boxplot")
plt.tight_layout(); plt.savefig("figures/03_boxplots.png", dpi=160); plt.close()

# 2.4 Churn rate by key categorical variables
key_cats = ["Contract", "InternetService", "PaymentMethod", "TechSupport",
            "OnlineSecurity", "PaperlessBilling", "SeniorCitizen", "Partner"]
fig, axes = plt.subplots(2, 4, figsize=(17, 7))
for a, c in zip(axes.ravel(), key_cats):
    rate = df.groupby(c)["y"].mean().sort_values(ascending=False)
    sns.barplot(x=rate.index, y=rate.values, ax=a, color="#C44E52")
    a.axhline(churn_rate, ls="--", color="k", lw=1)
    a.set_title(f"Churn rate by {c}"); a.set_ylabel("Churn rate"); a.set_xlabel("")
    a.tick_params(axis="x", rotation=25, labelsize=8)
plt.tight_layout(); plt.savefig("figures/04_churn_by_category.png", dpi=160); plt.close()

# 2.5 Tenure vs monthly charges
plt.figure(figsize=(7, 4.5))
sns.scatterplot(data=df.sample(2500, random_state=SEED), x="tenure", y="MonthlyCharges",
                hue="Churn", palette=PAL, alpha=0.55, s=20)
plt.title("Tenure vs MonthlyCharges"); plt.tight_layout()
plt.savefig("figures/05_tenure_vs_charges.png", dpi=160); plt.close()

# 2.6 Correlation heat-map (numeric + target)
plt.figure(figsize=(5.5, 4.5))
sns.heatmap(df[num_cols_raw + ["y"]].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation matrix"); plt.tight_layout()
plt.savefig("figures/06_correlation.png", dpi=160); plt.close()

# 2.7 Statistical association (chi-square, Cramer's V) of categoricals with churn
rows = []
for c in cat_cols_raw:
    ct = pd.crosstab(df[c], df["Churn"])
    chi2, p, _, _ = chi2_contingency(ct)
    v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
    rows.append((c, chi2, p, v))
assoc = pd.DataFrame(rows, columns=["feature", "chi2", "p_value", "cramers_v"]).sort_values("cramers_v", ascending=False)
assoc.to_csv("results/chi_square_association.csv", index=False)
plt.figure(figsize=(7, 5))
sns.barplot(data=assoc, y="feature", x="cramers_v", color="#4C72B0")
plt.title("Association with churn (Cramér's V)"); plt.tight_layout()
plt.savefig("figures/07_cramers_v.png", dpi=160); plt.close()

# numeric summary statistics for the report
df[num_cols_raw].describe().round(2).to_csv("results/numeric_summary.csv")
eda_facts = {
    "churn_by_contract": df.groupby("Contract")["y"].mean().round(3).to_dict(),
    "churn_by_internet": df.groupby("InternetService")["y"].mean().round(3).to_dict(),
    "churn_by_payment": df.groupby("PaymentMethod")["y"].mean().round(3).to_dict(),
    "churn_by_senior": df.groupby("SeniorCitizen")["y"].mean().round(3).to_dict(),
    "churn_by_techsupport": df.groupby("TechSupport")["y"].mean().round(3).to_dict(),
    "churn_by_gender": df.groupby("gender")["y"].mean().round(3).to_dict(),
    "median_tenure": df.groupby("Churn")["tenure"].median().to_dict(),
    "mean_monthly": df.groupby("Churn")["MonthlyCharges"].mean().round(2).to_dict(),
    "corr_with_target": df[num_cols_raw + ["y"]].corr()["y"].round(3).to_dict(),
}

# ----------------------------------------------------------------------------
# 3. FEATURE ENGINEERING AND PREPROCESSING
# ----------------------------------------------------------------------------
addons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
          "StreamingTV", "StreamingMovies"]
df["n_addon_services"] = (df[addons] == "Yes").sum(axis=1)
df["auto_pay"] = df["PaymentMethod"].str.contains("automatic").map({True: "Yes", False: "No"})
df["tenure_group"] = pd.cut(df["tenure"], [-1, 12, 24, 48, 72],
                            labels=["0-12", "13-24", "25-48", "49-72"]).astype(str)

num_features = ["tenure", "MonthlyCharges", "TotalCharges", "n_addon_services"]
cat_features = [c for c in df.columns if c not in num_features + ["Churn", "y"]]
X = df[num_features + cat_features]
y = df["y"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED)
print("Train/test:", X_train.shape, X_test.shape, y_train.mean().round(3), y_test.mean().round(3))

# Fitted inside each pipeline so scaling/encoding statistics come ONLY from training folds.
def make_pre():
    return ColumnTransformer([
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), cat_features),
    ])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# ----------------------------------------------------------------------------
# 4. EXPERIMENT SETTING 1: baseline (default hyper-parameters, no imbalance handling)
# ----------------------------------------------------------------------------
baselines = {
    "KNN": Pipeline([("pre", make_pre()), ("clf", KNeighborsClassifier())]),
    "Logistic Regression": Pipeline([("pre", make_pre()),
                                     ("clf", LogisticRegression(max_iter=2000, random_state=SEED))]),
    "Random Forest": Pipeline([("pre", make_pre()),
                               ("clf", RandomForestClassifier(random_state=SEED, n_jobs=-1))]),
}

def evaluate(model, Xt, yt, thr=0.5):
    prob = model.predict_proba(Xt)[:, 1]
    pred = (prob >= thr).astype(int)
    return {
        "Accuracy": accuracy_score(yt, pred),
        "Precision": precision_score(yt, pred),
        "Recall": recall_score(yt, pred),
        "F1": f1_score(yt, pred),
        "ROC-AUC": roc_auc_score(yt, prob),
        "PR-AUC": average_precision_score(yt, prob),
    }, prob, pred

scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
           "f1": "f1", "roc_auc": "roc_auc", "pr_auc": "average_precision"}

res_rows, cv_rows, probs_s1 = [], [], {}
for name, m in baselines.items():
    cvr = cross_validate(m, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
    cv_rows.append({"Setting": "1 Baseline", "Model": name,
                    **{f"CV {k}": f"{cvr['test_' + k].mean():.3f} ± {cvr['test_' + k].std():.3f}" for k in scoring}})
    m.fit(X_train, y_train)
    met, prob, _ = evaluate(m, X_test, y_test)
    probs_s1[name] = prob
    res_rows.append({"Setting": "1 Baseline", "Model": name, **met})
    print("S1", name, {k: round(v, 3) for k, v in met.items()})

# ----------------------------------------------------------------------------
# 5. EXPERIMENT SETTING 2: hyper-parameter tuning + class-imbalance handling
# ----------------------------------------------------------------------------
# Tuning metric = F1 of the churn class (accuracy is misleading at ~26.5 % churn).
tuned = {}
searches = {
    "KNN": GridSearchCV(
        ImbPipeline([("pre", make_pre()), ("smote", SMOTE(random_state=SEED)),
                     ("clf", KNeighborsClassifier())]),
        {"clf__n_neighbors": [5, 9, 15, 21, 31, 41],
         "clf__weights": ["uniform", "distance"],
         "clf__metric": ["euclidean", "manhattan"]},
        scoring="f1", cv=cv, n_jobs=1, refit=True),
    "Logistic Regression": GridSearchCV(
        Pipeline([("pre", make_pre()),
                  ("clf", LogisticRegression(max_iter=5000, solver="liblinear",
                                             class_weight="balanced", random_state=SEED))]),
        {"clf__C": [0.001, 0.01, 0.05, 0.1, 0.5, 1, 5, 10],
         "clf__penalty": ["l1", "l2"]},
        scoring="f1", cv=cv, n_jobs=1, refit=True),
    "Random Forest": RandomizedSearchCV(
        Pipeline([("pre", make_pre()),
                  ("clf", RandomForestClassifier(class_weight="balanced_subsample",
                                                 random_state=SEED, n_jobs=-1))]),
        {"clf__n_estimators": [200, 400],
         "clf__max_depth": [4, 6, 8, 12, None],
         "clf__min_samples_leaf": [1, 3, 5, 10, 20],
         "clf__min_samples_split": [2, 10, 20],
         "clf__max_features": ["sqrt", "log2", 0.5]},
        n_iter=25, scoring="f1", cv=cv, n_jobs=1, refit=True, random_state=SEED),
}

best_params, probs_s2, preds_s2 = {}, {}, {}
for name, s in searches.items():
    s.fit(X_train, y_train)
    tuned[name] = s.best_estimator_
    best_params[name] = {k.replace("clf__", ""): (v if not isinstance(v, (np.floating, np.integer)) else v.item())
                         for k, v in s.best_params_.items()}
    best_params[name]["best_cv_f1"] = round(float(s.best_score_), 4)
    cvr = cross_validate(s.best_estimator_, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
    cv_rows.append({"Setting": "2 Tuned", "Model": name,
                    **{f"CV {k}": f"{cvr['test_' + k].mean():.3f} ± {cvr['test_' + k].std():.3f}" for k in scoring}})
    met, prob, pred = evaluate(s.best_estimator_, X_test, y_test)
    probs_s2[name], preds_s2[name] = prob, pred
    res_rows.append({"Setting": "2 Tuned", "Model": name, **met})
    print("S2", name, best_params[name], {k: round(v, 3) for k, v in met.items()})

results = pd.DataFrame(res_rows)
results.round(4).to_csv("results/test_metrics.csv", index=False)
pd.DataFrame(cv_rows).to_csv("results/cv_metrics.csv", index=False)
json.dump(best_params, open("results/best_params.json", "w"), indent=2)

# ----------------------------------------------------------------------------
# 6. EVALUATION FIGURES
# ----------------------------------------------------------------------------
# 6.1 ROC and PR curves (tuned)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for name, p in probs_s2.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    ax[0].plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_test, p):.3f})")
    pr, rc, _ = precision_recall_curve(y_test, p)
    ax[1].plot(rc, pr, label=f"{name} (AP {average_precision_score(y_test, p):.3f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=1); ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate")
ax[0].set_title("ROC curves (tuned models, test set)"); ax[0].legend()
ax[1].axhline(y_test.mean(), color="k", ls="--", lw=1); ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision")
ax[1].set_title("Precision-Recall curves (tuned models)"); ax[1].legend()
plt.tight_layout(); plt.savefig("figures/08_roc_pr_curves.png", dpi=160); plt.close()

# 6.2 Confusion matrices (tuned)
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for a, (name, pred) in zip(axes, preds_s2.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_test, pred), display_labels=["Stay", "Churn"]).plot(
        ax=a, cmap="Blues", colorbar=False)
    a.set_title(name)
plt.tight_layout(); plt.savefig("figures/09_confusion_matrices.png", dpi=160); plt.close()

# 6.3 Baseline vs tuned bar chart
plot_df = results.melt(id_vars=["Setting", "Model"], value_vars=["Recall", "F1", "ROC-AUC", "PR-AUC"])
g = sns.catplot(data=plot_df, x="Model", y="value", hue="Setting", col="variable",
                kind="bar", height=3.6, aspect=0.9, palette=["#8C8C8C", "#C44E52"])
g.set_titles("{col_name}"); g.set_axis_labels("", "Score")
for a in g.axes.flat: a.tick_params(axis="x", rotation=20); a.set_ylim(0, 1)
plt.savefig("figures/10_baseline_vs_tuned.png", dpi=160, bbox_inches="tight"); plt.close()

# ----------------------------------------------------------------------------
# 7. BEST MODEL: THRESHOLD SELECTION (on out-of-fold TRAIN predictions only)
# ----------------------------------------------------------------------------
best_name = results[results.Setting == "2 Tuned"].sort_values("ROC-AUC", ascending=False).iloc[0]["Model"]
best_model = tuned[best_name]
oof = cross_val_predict(best_model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
thr_grid = np.linspace(0.2, 0.8, 61)
f1s = [f1_score(y_train, (oof >= t).astype(int)) for t in thr_grid]
best_thr = float(thr_grid[int(np.argmax(f1s))])
met_thr, prob_best, pred_best = evaluate(best_model, X_test, y_test, thr=best_thr)
met_thr = {k: round(float(v), 4) for k, v in met_thr.items()}
print("Best model:", best_name, "threshold", best_thr, met_thr)

plt.figure(figsize=(6, 3.8))
plt.plot(thr_grid, f1s); plt.axvline(best_thr, color="r", ls="--", label=f"chosen = {best_thr:.2f}")
plt.xlabel("Decision threshold"); plt.ylabel("F1 (churn), out-of-fold train")
plt.title(f"Threshold selection: {best_name}"); plt.legend(); plt.tight_layout()
plt.savefig("figures/11_threshold.png", dpi=160); plt.close()

# ----------------------------------------------------------------------------
# 8. INTERPRETABILITY
# ----------------------------------------------------------------------------
def feat_names(pipe):
    return list(pipe.named_steps["pre"].get_feature_names_out())

rf = tuned["Random Forest"]
imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=feat_names(rf)).sort_values(ascending=False)
imp.head(12).to_csv("results/rf_importance_top12.csv")
plt.figure(figsize=(7, 4.5))
imp.head(12)[::-1].plot.barh(color="#4C72B0"); plt.title("Random Forest: top 12 feature importances")
plt.tight_layout(); plt.savefig("figures/12_rf_importance.png", dpi=160); plt.close()

lr = tuned["Logistic Regression"]
coef = pd.Series(lr.named_steps["clf"].coef_[0], index=feat_names(lr)).sort_values()
coef_top = pd.concat([coef.head(7), coef.tail(7)])
coef_top.to_csv("results/lr_coef_top14.csv")
plt.figure(figsize=(7, 5))
coef_top.plot.barh(color=["#4C72B0" if v < 0 else "#C44E52" for v in coef_top])
plt.title("Logistic Regression: strongest coefficients (standardised)")
plt.tight_layout(); plt.savefig("figures/13_lr_coefficients.png", dpi=160); plt.close()

# ----------------------------------------------------------------------------
# 9. FAIRNESS AUDIT (AI ethics) on the final model
# ----------------------------------------------------------------------------
audit_rows = []
test_df = X_test.copy(); test_df["y"] = y_test.values; test_df["pred"] = pred_best
for attr in ["gender", "SeniorCitizen", "Partner"]:
    for grp, g_ in test_df.groupby(attr):
        tn, fp, fn, tp = confusion_matrix(g_["y"], g_["pred"], labels=[0, 1]).ravel()
        audit_rows.append({"Attribute": attr, "Group": grp, "n": len(g_),
                           "Flag rate": (tp + fp) / len(g_),
                           "TPR (recall)": tp / (tp + fn) if (tp + fn) else np.nan,
                           "FPR": fp / (fp + tn) if (fp + tn) else np.nan,
                           "Precision": tp / (tp + fp) if (tp + fp) else np.nan})
audit = pd.DataFrame(audit_rows).round(3)
audit.to_csv("results/fairness_audit.csv", index=False)
print(audit)

# ----------------------------------------------------------------------------
# 10. SAVE SUMMARY
# ----------------------------------------------------------------------------
summary = {"info": info, "eda": eda_facts, "best_model": best_name,
           "best_threshold": best_thr, "final_metrics_at_threshold": met_thr,
           "best_params": best_params,
           "train_size": int(len(X_train)), "test_size": int(len(X_test)),
           "confusion_best": confusion_matrix(y_test, pred_best).tolist()}
json.dump(summary, open("results/summary.json", "w"), indent=2, default=str)
print("DONE")
