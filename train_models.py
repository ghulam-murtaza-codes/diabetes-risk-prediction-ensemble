"""
=============================================================================
SMART HEALTHCARE PREDICTION SYSTEM — DIABETES RISK ASSESSMENT
FILE 2/3: train_models.py  (FIXED VERSION)
Run: python train_models.py
=============================================================================
"""
import os, warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
warnings.filterwarnings('ignore')

from sklearn.model_selection  import train_test_split
from sklearn.preprocessing    import StandardScaler
from sklearn.ensemble         import (RandomForestClassifier,
                                      GradientBoostingClassifier,
                                      AdaBoostClassifier,
                                      VotingClassifier,
                                      StackingClassifier)
from sklearn.linear_model     import LogisticRegression
from sklearn.metrics          import (classification_report, confusion_matrix,
                                      accuracy_score, f1_score,
                                      precision_score, recall_score)
from imblearn.over_sampling   import SMOTE

os.makedirs('models', exist_ok=True)
BG, TEXT, GRID = '#0F1117', '#EAECEF', '#2C2F36'
CLASS_NAMES    = ['Non-Diabetic', 'Pre-Diabetic', 'Diabetic']
PALETTE        = {0: '#2ECC71', 1: '#F39C12', 2: '#E74C3C'}

plt.rcParams.update({
    'figure.facecolor': BG, 'axes.facecolor': BG,
    'axes.edgecolor': GRID, 'axes.labelcolor': TEXT,
    'text.color': TEXT, 'xtick.color': TEXT, 'ytick.color': TEXT,
    'grid.color': GRID, 'font.family': 'DejaVu Sans',
    'axes.spines.top': False, 'axes.spines.right': False,
})

print("=" * 65)
print("  SMART HEALTHCARE — MODEL TRAINING PIPELINE")
print("=" * 65)

# ── 1. Load ───────────────────────────────────────────────────────────────────
df = pd.read_csv('diabetes_012_health_indicators_BRFSS2015.csv')
X  = df.drop('Diabetes_012', axis=1)
y  = df['Diabetes_012'].astype(int)
FEATURE_NAMES = X.columns.tolist()
print(f"\n✅ Loaded: {df.shape[0]:,} rows | Features: {len(FEATURE_NAMES)}")

# ── 2. Train/Test Split ───────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\n── Train/Test Split ─────────────────────────────────────────")
print(f"   Train: {X_train.shape[0]:,}  |  Test: {X_test.shape[0]:,}")
print(f"   Train class distribution: {dict(pd.Series(y_train).value_counts().sort_index())}")

# ── 3. Feature Scaling ────────────────────────────────────────────────────────
scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
joblib.dump(scaler,       'models/scaler.pkl')
joblib.dump(FEATURE_NAMES,'models/feature_names.pkl')
print("\n✅ StandardScaler fitted → models/scaler.pkl")

# ── 4. SMOTE — balanced 3-class oversampling ──────────────────────────────────
#
#  WHY plain SMOTE instead of SMOTE-ENN:
#  SMOTE-ENN's ENN cleaning step was deleting almost all Diabetic (Class 2)
#  samples because they overlap with Class 0 in feature space, dropping
#  28,277 → 1,259 samples and causing 0% Diabetic recall.
#  We instead oversample all minority classes to 40,000 each so the model
#  learns all three classes equally.
#
print("\n── Class Balancing (SMOTE) ───────────────────────────────────")
print(f"   Before: {dict(pd.Series(y_train).value_counts().sort_index())}")

smote = SMOTE(
    sampling_strategy={1: 50000, 2: 50000},# Pre-Diabetic pushed higher
    k_neighbors=5,
    random_state=42
)
X_train_res, y_train_res = smote.fit_resample(X_train_sc, y_train)
print(f"   After : {dict(pd.Series(y_train_res).value_counts().sort_index())}")
print(f"   Resampled size: {len(X_train_res):,}")

# ── 5. Define Models ──────────────────────────────────────────────────────────
print("\n── Defining 5 Ensemble Models ───────────────────────────────")

rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight={0: 1.0, 1: 6.0, 2: 3.0},  # much stronger Pre-Diabetic weight
    n_jobs=-1,
    random_state=42
)

gb = GradientBoostingClassifier(
    n_estimators=150,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    min_samples_split=20,
    random_state=42
)

ada = AdaBoostClassifier(
    n_estimators=150,
    learning_rate=0.5,
    random_state=42          # 'algorithm' param removed — deprecated in sklearn 1.6
)

voting = VotingClassifier(
    estimators=[('rf', rf), ('gb', gb), ('ada', ada)],
    voting='soft'
)

stacking = StackingClassifier(
    estimators=[
        ('rf', RandomForestClassifier(
            n_estimators=150, max_depth=15,
            class_weight={0:1.0, 1:12.0, 2:2.0},
            n_jobs=-1, random_state=42)),
        ('gb', GradientBoostingClassifier(
            n_estimators=100, max_depth=5,
            learning_rate=0.1, random_state=42)),
        ('ada', AdaBoostClassifier(
            n_estimators=100, learning_rate=0.5, random_state=42)),
    ],
    final_estimator=LogisticRegression(C=1.0, max_iter=1000, random_state=42),
    cv=3,
    n_jobs=-1
)

models = {
    'Random Forest':            rf,
    'Gradient Boosting':        gb,
    'AdaBoost':                 ada,
    'Voting Classifier (Soft)': voting,
    'Stacking Classifier':      stacking,
}

# ── 6. Train & Evaluate All Models ───────────────────────────────────────────
results = {}

def evaluate(model, name, X_tr, y_tr, X_te, y_te):
    print(f"\n  ▶ Training: {name} ...")
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)

    acc      = accuracy_score(y_te, y_pred)
    f1       = f1_score(y_te, y_pred, average='weighted')
    rec_cls  = recall_score(y_te, y_pred, average=None, zero_division=0)
    prec_cls = precision_score(y_te, y_pred, average=None, zero_division=0)
    f1_cls   = f1_score(y_te, y_pred, average=None, zero_division=0)

    # Guard for cases where a class has zero predictions
    pre_rec  = rec_cls[1]  if len(rec_cls)  > 1 else 0.0
    pre_f1   = f1_cls[1]   if len(f1_cls)   > 1 else 0.0
    pre_prec = prec_cls[1] if len(prec_cls) > 1 else 0.0
    dia_rec  = rec_cls[2]  if len(rec_cls)  > 2 else 0.0

    print(f"  ✅ {name}")
    print(f"     Accuracy        : {acc*100:.2f}%")
    print(f"     Weighted F1     : {f1*100:.2f}%")
    print(f"     Pre-Diab Recall : {pre_rec*100:.2f}%")
    print(f"     Diabetic Recall : {dia_rec*100:.2f}%")
    print(classification_report(y_te, y_pred, target_names=CLASS_NAMES, zero_division=0))

    return {
        'model':           model,
        'accuracy':        acc,
        'f1_weighted':     f1,
        'prediab_recall':  pre_rec,
        'prediab_f1':      pre_f1,
        'prediab_prec':    pre_prec,
        'diabetic_recall': dia_rec,
        'rec_cls':         rec_cls,
        'prec_cls':        prec_cls,
        'f1_cls':          f1_cls,
        'confusion_matrix': confusion_matrix(y_te, y_pred),
        'y_pred':           y_pred,
    }

print("\n" + "=" * 65)
print("  TRAINING ALL 5 MODELS")
print("=" * 65)

for name, model in models.items():
    results[name] = evaluate(model, name, X_train_res, y_train_res, X_test_sc, y_test)

# ── 7. Best Model Selection ───────────────────────────────────────────────────
#  Score = average of Pre-Diabetic recall and Diabetic recall
#  This ensures the winner must perform well on BOTH minority classes,
#  not just sacrifice one to boost the other.
best_name = max(
    results.keys(),
    key=lambda name: (results[name]['prediab_recall'] + results[name]['diabetic_recall']) / 2
)
best_model = results[best_name]['model']

print("\n── Composite Scores (avg Pre-D + Diabetic recall) ───────────")
for name, res in results.items():
    score = (res['prediab_recall'] + res['diabetic_recall']) / 2
    marker = "  ← BEST" if name == best_name else ""
    print(f"   {name:35s}: {score*100:.2f}%{marker}")

print(f"\n🏆 Best Model (avg minority-class recall): {best_name}")
print(f"   Pre-Diabetic Recall : {results[best_name]['prediab_recall']*100:.2f}%")
print(f"   Diabetic Recall     : {results[best_name]['diabetic_recall']*100:.2f}%")
print(f"   Overall Accuracy    : {results[best_name]['accuracy']*100:.2f}%")

joblib.dump(best_model,    'models/best_model.pkl')
joblib.dump(FEATURE_NAMES, 'models/feature_names.pkl')
print("✅ Saved: models/best_model.pkl")

# ── 8. Feature Importance ─────────────────────────────────────────────────────
rf_imp = pd.Series(
    results['Random Forest']['model'].feature_importances_,
    index=FEATURE_NAMES
).sort_values(ascending=False)
rf_imp.to_csv('models/feature_importance.csv', header=['importance'])
print("✅ Saved: models/feature_importance.csv")
print("\n  Top 10 Feature Importances:")
print(rf_imp.head(10).to_string())

# ── 9. Comparison Table ───────────────────────────────────────────────────────
comp_rows = []
for name, res in results.items():
    comp_rows.append({
        'Model':                 name,
        'Accuracy (%)':          round(res['accuracy']*100, 2),
        'F1 Weighted (%)':       round(res['f1_weighted']*100, 2),
        'Pre-Diab Recall (%)':   round(res['prediab_recall']*100, 2),
        'Diabetic Recall (%)':   round(res['diabetic_recall']*100, 2),
        'Pre-Diab F1 (%)':       round(res['prediab_f1']*100, 2),
        'Pre-Diab Prec (%)':     round(res['prediab_prec']*100, 2),
    })
comp_df = pd.DataFrame(comp_rows)
comp_df.to_csv('models/model_comparison.csv', index=False)
print(f"\n── Model Comparison Table ───────────────────────────────────")
print(comp_df.to_string(index=False))
print("\n✅ Saved: models/model_comparison.csv")

# ══════════════════════════════════════════════════════════════════════════════
# VISUALIZATIONS
# ══════════════════════════════════════════════════════════════════════════════

# ── Confusion Matrices ────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(20, 12), facecolor=BG)
fig.suptitle('Confusion Matrices — All Ensemble Models',
             fontsize=16, fontweight='bold', color=TEXT, y=0.98)
axes = axes.flatten()
for i, (name, res) in enumerate(results.items()):
    cm     = res['confusion_matrix']
    ax     = axes[i]
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    sns.heatmap(cm_pct, annot=cm, fmt='d', ax=ax,
                cmap='Blues', linewidths=0.5, linecolor=BG,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                cbar=False, annot_kws={'size': 9, 'color': TEXT})
    ax.set_title(
        f'{name}\n'
        f'Acc={res["accuracy"]*100:.1f}%  '
        f'PreD-Rec={res["prediab_recall"]*100:.1f}%  '
        f'Diab-Rec={res["diabetic_recall"]*100:.1f}%',
        fontsize=8, fontweight='bold'
    )
    ax.set_xlabel('Predicted', fontsize=8)
    ax.set_ylabel('Actual',    fontsize=8)
    ax.tick_params(labelsize=8)
axes[-1].set_visible(False)
plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=130, bbox_inches='tight', facecolor=BG)
plt.close()
print("\n✅ Saved: confusion_matrices.png")

# ── Model Comparison Bar Chart ────────────────────────────────────────────────
mnames = list(results.keys())
acc_v  = [results[k]['accuracy']*100        for k in mnames]
f1_v   = [results[k]['f1_weighted']*100     for k in mnames]
pre_v  = [results[k]['prediab_recall']*100  for k in mnames]
dia_v  = [results[k]['diabetic_recall']*100 for k in mnames]

x, w   = np.arange(len(mnames)), 0.20
fig, ax = plt.subplots(figsize=(16, 7), facecolor=BG)
b1 = ax.bar(x - 1.5*w, acc_v, w, label='Overall Accuracy (%)',    color='#3498DB', edgecolor='none')
b2 = ax.bar(x - 0.5*w, f1_v,  w, label='Weighted F1 (%)',          color='#9B59B6', edgecolor='none')
b3 = ax.bar(x + 0.5*w, pre_v, w, label='Pre-Diabetic Recall (%)',  color='#F39C12', edgecolor='none')
b4 = ax.bar(x + 1.5*w, dia_v, w, label='Diabetic Recall (%)',       color='#E74C3C', edgecolor='none')

for bar_group in [b1, b2, b3, b4]:
    for rect in bar_group:
        h = rect.get_height()
        if h > 1.0:
            ax.text(rect.get_x() + rect.get_width()/2, h + 0.6,
                    f'{h:.1f}', ha='center', fontsize=7, color=TEXT)

ax.set_xticks(x)
ax.set_xticklabels([n.replace(' (', '\n(') for n in mnames], fontsize=9)
ax.set_ylabel('Score (%)', fontsize=11)
ax.set_title('Ensemble Model Comparison — All Key Metrics',
             fontweight='bold', fontsize=14)
ax.legend(facecolor='#1C1E26', edgecolor=GRID, fontsize=9)
ax.set_ylim(0, max(max(acc_v), max(f1_v), max(pre_v), max(dia_v)) + 16)
ax.grid(axis='y', alpha=0.25)
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=130, bbox_inches='tight', facecolor=BG)
plt.close()
print("✅ Saved: model_comparison.png")

# ── Feature Importance Chart ──────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 8), facecolor=BG)
top15   = rf_imp.head(15)
colors  = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(top15)))[::-1]
bars    = ax.barh(range(len(top15)), top15.values[::-1],
                  color=colors[::-1], edgecolor='none', height=0.7)
ax.set_yticks(range(len(top15)))
ax.set_yticklabels(top15.index[::-1], fontsize=10)
ax.set_xlabel('Feature Importance Score')
ax.set_title('Top 15 Feature Importances (Random Forest)',
             fontweight='bold', fontsize=14)
for bar, val in zip(bars, top15.values[::-1]):
    ax.text(val + 0.001, bar.get_y() + bar.get_height()/2,
            f'{val:.4f}', va='center', fontsize=8, color=TEXT)
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=130, bbox_inches='tight', facecolor=BG)
plt.close()
print("✅ Saved: feature_importance.png")

print(f"\n🎉 Training complete!  Best model: {best_name}")
print(f"   → Now run:  streamlit run app.py\n")