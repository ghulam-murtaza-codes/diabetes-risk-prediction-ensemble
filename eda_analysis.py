"""
=============================================================================
SMART HEALTHCARE PREDICTION SYSTEM — DIABETES RISK ASSESSMENT
FILE 1/3: eda_analysis.py
Run: python eda_analysis.py
=============================================================================
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

PALETTE = {0: '#2ECC71', 1: '#F39C12', 2: '#E74C3C'}
LABELS  = {0: 'Non-Diabetic', 1: 'Pre-Diabetic', 2: 'Diabetic'}
BG, TEXT, GRID = '#0F1117', '#EAECEF', '#2C2F36'

plt.rcParams.update({
    'figure.facecolor': BG, 'axes.facecolor': BG,
    'axes.edgecolor': GRID, 'axes.labelcolor': TEXT,
    'text.color': TEXT, 'xtick.color': TEXT, 'ytick.color': TEXT,
    'grid.color': GRID, 'font.family': 'DejaVu Sans',
    'axes.spines.top': False, 'axes.spines.right': False,
})

print("=" * 65)
print("  SMART HEALTHCARE — EXPLORATORY DATA ANALYSIS")
print("=" * 65)

df     = pd.read_csv('diabetes_012_health_indicators_BRFSS2015.csv')
counts = df['Diabetes_012'].value_counts().sort_index()
total  = len(df)
print(f"\n✅ Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"   Missing values: {df.isnull().sum().sum()}  ✅")

print("\n── Class Distribution ─────────────────────────────────────")
for cls, cnt in counts.items():
    bar = '█' * int(cnt / total * 40)
    print(f"  {int(cls)} {LABELS[int(cls)]:>14}: {cnt:>7,} ({cnt/total*100:.2f}%) {bar}")
print(f"\n  ⚠  Imbalance ratio ≈ {counts[0]//counts[1]}:1 → SMOTE-ENN required")

corr_target = df.corr()['Diabetes_012'].drop('Diabetes_012').sort_values(ascending=False)
print("\n── Pearson Correlations with Target ───────────────────────")
print(corr_target.round(4).to_string())
print("\n── Statistical Summary ────────────────────────────────────")
print(df.describe().round(2).to_string())

# ── FIGURE 1: Main Dashboard ──────────────────────────────────────────────────
fig = plt.figure(figsize=(20, 15), facecolor=BG)
fig.suptitle('Diabetes Risk Assessment — EDA\nCDC BRFSS 2015  |  253,680 Records  |  21 Features',
             fontsize=17, fontweight='bold', color=TEXT, y=0.99)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.50, wspace=0.38)

# Bar chart
ax1 = fig.add_subplot(gs[0, 0])
bars = ax1.bar([LABELS[i] for i in [0,1,2]], [counts[i] for i in [0,1,2]],
               color=[PALETTE[i] for i in [0,1,2]], edgecolor='none', width=0.55)
ax1.set_title('Class Distribution', fontweight='bold')
ax1.set_ylabel('Records')
for b, cnt in zip(bars, [counts[i] for i in [0,1,2]]):
    ax1.text(b.get_x()+b.get_width()/2, b.get_height()+1200,
             f'{cnt:,}', ha='center', fontsize=8, color=TEXT)
ax1.tick_params(axis='x', rotation=12); ax1.grid(axis='y', alpha=0.2)

# Pie chart
ax2 = fig.add_subplot(gs[0, 1])
wedges, texts, autotexts = ax2.pie(
    [counts[i] for i in [0,1,2]], labels=[LABELS[i] for i in [0,1,2]],
    colors=[PALETTE[i] for i in [0,1,2]], autopct='%1.1f%%', startangle=140,
    wedgeprops={'edgecolor': BG, 'linewidth': 2.5})
for at in autotexts:
    at.set_color('white'); at.set_fontweight('bold')
ax2.set_title('Class Proportions', fontweight='bold')

# Heatmap
ax3 = fig.add_subplot(gs[0, 2])
top_feats = corr_target.abs().nlargest(10).index.tolist()
corr_sub  = df[top_feats + ['Diabetes_012']].corr()
mask      = np.triu(np.ones_like(corr_sub, dtype=bool))
sns.heatmap(corr_sub, mask=mask, ax=ax3, cmap='RdYlGn', center=0,
            annot=True, fmt='.2f', annot_kws={'size': 6},
            linewidths=0.3, linecolor=BG, cbar_kws={'shrink': 0.75})
ax3.set_title('Top-10 Correlations', fontweight='bold')
ax3.tick_params(axis='x', rotation=45, labelsize=7)
ax3.tick_params(axis='y', rotation=0,  labelsize=7)

# BMI histogram
ax4 = fig.add_subplot(gs[1, :2])
for cls in [0, 1, 2]:
    ax4.hist(df[df['Diabetes_012'] == cls]['BMI'], bins=55, alpha=0.65,
             label=LABELS[cls], color=PALETTE[cls], density=True, edgecolor='none')
ax4.set_xlabel('BMI'); ax4.set_ylabel('Density')
ax4.set_title('BMI Distribution by Class', fontweight='bold')
ax4.legend(facecolor=BG, edgecolor=GRID); ax4.grid(axis='y', alpha=0.2); ax4.set_xlim(10, 70)

# Age stacked bar
ax5 = fig.add_subplot(gs[1, 2])
age_pct = (df.groupby(['Age', 'Diabetes_012']).size().unstack(fill_value=0)
             .pipe(lambda x: x.div(x.sum(axis=1), axis=0) * 100))
age_pct.plot(kind='bar', stacked=True, ax=ax5,
             color=[PALETTE[i] for i in [0,1,2]], edgecolor='none', width=0.85, legend=False)
ax5.set_xlabel('Age Group (1=18-24 → 13=80+)', fontsize=8); ax5.set_ylabel('%')
ax5.set_title('Age vs Class', fontweight='bold')
ax5.tick_params(axis='x', rotation=0, labelsize=7); ax5.grid(axis='y', alpha=0.2)

# Correlation bars
ax6 = fig.add_subplot(gs[2, :])
top15      = corr_target.abs().nlargest(15)
bar_colors = ['#E74C3C' if corr_target[f] > 0 else '#3498DB' for f in top15.index]
ax6.barh(range(len(top15)), top15.values, color=bar_colors, edgecolor='none', height=0.6)
ax6.set_yticks(range(len(top15))); ax6.set_yticklabels(top15.index, fontsize=10)
ax6.set_xlabel('|Pearson Correlation with Target|')
ax6.set_title('Feature Importance by Correlation  (Red=positive, Blue=negative)', fontweight='bold')
ax6.grid(axis='x', alpha=0.22); ax6.invert_yaxis()
for i, val in enumerate(top15.values):
    ax6.text(val+0.002, i, f'{val:.3f}', va='center', fontsize=8, color=TEXT)

plt.savefig('eda_comprehensive.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close(); print("\n✅ Saved: eda_comprehensive.png")

# ── FIGURE 2: Boxplots ────────────────────────────────────────────────────────
key_feats = ['BMI', 'GenHlth', 'MentHlth', 'PhysHlth', 'Age', 'Income']
fig2, axes2 = plt.subplots(1, 6, figsize=(20, 5), facecolor=BG)
fig2.suptitle('Key Indicators by Diabetes Class — Boxplots', fontsize=14, fontweight='bold', color=TEXT)
for ax, feat in zip(axes2, key_feats):
    data = [df[df['Diabetes_012'] == c][feat].values for c in [0, 1, 2]]
    bp   = ax.boxplot(data, patch_artist=True,
                      medianprops={'color': 'white', 'linewidth': 2.2},
                      whiskerprops={'color': GRID}, capprops={'color': GRID},
                      flierprops={'marker': 'o', 'markersize': 1.5, 'alpha': 0.15})
    for patch, cls in zip(bp['boxes'], [0, 1, 2]):
        patch.set_facecolor(PALETTE[cls]); patch.set_alpha(0.82)
    ax.set_xticks([1,2,3]); ax.set_xticklabels(['Non-D','Pre-D','Diab'], fontsize=9)
    ax.set_title(feat, fontweight='bold'); ax.grid(axis='y', alpha=0.2)
plt.tight_layout()
plt.savefig('eda_boxplots.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close(); print("✅ Saved: eda_boxplots.png")

# ── FIGURE 3: Binary feature prevalence ───────────────────────────────────────
binary_cols = ['HighBP','HighChol','Smoker','Stroke','HeartDiseaseorAttack',
               'PhysActivity','Fruits','Veggies','HvyAlcoholConsump',
               'AnyHealthcare','DiffWalk','CholCheck']
fig3, axes3 = plt.subplots(3, 4, figsize=(18, 12), facecolor=BG)
fig3.suptitle('Binary Feature Prevalence (% Yes) by Class',
              fontsize=14, fontweight='bold', color=TEXT, y=1.01)
axes3 = axes3.flatten()
for ax, col in zip(axes3, binary_cols):
    rates = [df[df['Diabetes_012']==c][col].mean()*100 for c in [0,1,2]]
    bars  = ax.bar([LABELS[i] for i in [0,1,2]], rates,
                   color=[PALETTE[i] for i in [0,1,2]], edgecolor='none', width=0.55)
    ax.set_title(col, fontweight='bold', fontsize=9); ax.set_ylabel('% Yes', fontsize=8)
    ax.set_ylim(0, 110); ax.tick_params(axis='x', rotation=12, labelsize=7)
    ax.grid(axis='y', alpha=0.2)
    for b, rate in zip(bars, rates):
        ax.text(b.get_x()+b.get_width()/2, rate+1.5, f'{rate:.0f}%',
                ha='center', fontsize=7, color=TEXT)
plt.tight_layout()
plt.savefig('eda_binary_features.png', dpi=140, bbox_inches='tight', facecolor=BG)
plt.close(); print("✅ Saved: eda_binary_features.png")

print("\n" + "=" * 65)
print("  EDA COMPLETE — KEY INSIGHTS")
print("=" * 65)
print(f"  Dataset : {df.shape[0]:,} records | {df.shape[1]} features | 0 missing")
print(f"  Imbalance ratio ≈ {counts[0]//counts[1]}:1 → SMOTE-ENN required")
print("  Top 5 features:")
for i, (feat, val) in enumerate(corr_target.abs().nlargest(5).items(), 1):
    direction = '+' if corr_target[feat] > 0 else '-'
    print(f"    {i}. {feat:28s}  r = {direction}{val:.4f}")
print("\n  → Next: python train_models.py\n")