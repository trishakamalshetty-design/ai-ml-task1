# ============================================================
# Task 1: Data Cleaning & Preprocessing - Titanic Dataset
# AI & ML Internship | ElevateLabs
# ============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("   TASK 1: DATA CLEANING & PREPROCESSING")
print("   Titanic Dataset | AI & ML Internship")
print("=" * 60)

# ─────────────────────────────────────────────────────────────
# STEP 1: Load & Explore Dataset
# ─────────────────────────────────────────────────────────────
print("\n[STEP 1] Loading Dataset & Basic Exploration")
print("-" * 50)

df = pd.read_csv("Titanic-Dataset.csv")

print(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
print("\nFirst 5 rows:")
print(df.head())
print("\nData Types:")
print(df.dtypes)
print("\nBasic Statistics:")
print(df.describe())

# ─────────────────────────────────────────────────────────────
# STEP 2: Check Missing Values
# ─────────────────────────────────────────────────────────────
print("\n[STEP 2] Missing Values Analysis")
print("-" * 50)

missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing Count': missing,
    'Missing %': missing_pct.round(2)
}).query('`Missing Count` > 0')

print(missing_df)

# Visualize missing values
plt.figure(figsize=(10, 5))
sns.heatmap(df.isnull(), cbar=True, cmap='viridis', yticklabels=False)
plt.title('Missing Values Heatmap (Yellow = Missing)', fontsize=14)
plt.tight_layout()
plt.savefig('plots/missing_values_heatmap.png', dpi=150)
plt.close()
print("  → Saved: plots/missing_values_heatmap.png")

# ─────────────────────────────────────────────────────────────
# STEP 3: Handle Missing Values
# ─────────────────────────────────────────────────────────────
print("\n[STEP 3] Handling Missing Values")
print("-" * 50)

# Age: fill with median (robust to skew)
age_median = df['Age'].median()
df['Age'].fillna(age_median, inplace=True)
print(f"  Age: filled {missing['Age']} nulls with median = {age_median:.1f}")

# Embarked: fill with mode (most frequent port)
embarked_mode = df['Embarked'].mode()[0]
df['Embarked'].fillna(embarked_mode, inplace=True)
print(f"  Embarked: filled {missing['Embarked']} nulls with mode = '{embarked_mode}'")

# Cabin: too many nulls (77%) → drop the column
df.drop(columns=['Cabin'], inplace=True)
print(f"  Cabin: dropped (77% missing — not useful)")

# Drop other irrelevant columns for ML
df.drop(columns=['PassengerId', 'Name', 'Ticket'], inplace=True)
print(f"  Dropped: PassengerId, Name, Ticket (non-informative for ML)")

print(f"\n  Remaining nulls: {df.isnull().sum().sum()}")

# ─────────────────────────────────────────────────────────────
# STEP 4: Encode Categorical Variables
# ─────────────────────────────────────────────────────────────
print("\n[STEP 4] Encoding Categorical Features")
print("-" * 50)

# Label Encoding: Sex (binary → 0/1)
le = LabelEncoder()
df['Sex'] = le.fit_transform(df['Sex'])   # male=1, female=0
print(f"  Sex → Label Encoded: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# One-Hot Encoding: Embarked (3 categories → 3 binary columns)
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)
print(f"  Embarked → One-Hot Encoded: Embarked_Q, Embarked_S added")

print("\n  Dataset after encoding:")
print(df.head(3))

# ─────────────────────────────────────────────────────────────
# STEP 5: Visualize Outliers with Boxplots
# ─────────────────────────────────────────────────────────────
print("\n[STEP 5] Outlier Detection with Boxplots")
print("-" * 50)

numeric_cols = ['Age', 'Fare', 'SibSp', 'Parch']

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes = axes.flatten()
for i, col in enumerate(numeric_cols):
    sns.boxplot(y=df[col], ax=axes[i], color='skyblue')
    axes[i].set_title(f'Boxplot: {col}')
plt.suptitle('Outlier Detection - Before Removal', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('plots/boxplots_before.png', dpi=150, bbox_inches='tight')
plt.close()
print("  → Saved: plots/boxplots_before.png")

# ─────────────────────────────────────────────────────────────
# STEP 6: Remove Outliers using IQR Method
# ─────────────────────────────────────────────────────────────
print("\n[STEP 6] Removing Outliers (IQR Method)")
print("-" * 50)

rows_before = len(df)

for col in ['Age', 'Fare']:   # SibSp/Parch are discrete, skip
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = df[(df[col] < lower) | (df[col] > upper)].shape[0]
    df = df[(df[col] >= lower) & (df[col] <= upper)]
    print(f"  {col}: Q1={Q1:.2f}, Q3={Q3:.2f}, IQR={IQR:.2f} | Removed {outliers} outliers")

rows_after = len(df)
print(f"\n  Rows before: {rows_before} → Rows after: {rows_after} (removed {rows_before - rows_after})")

# Boxplots after removal
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
for i, col in enumerate(['Age', 'Fare']):
    sns.boxplot(y=df[col], ax=axes[i], color='lightgreen')
    axes[i].set_title(f'Boxplot: {col} (After Removal)')
plt.suptitle('Outlier Detection - After Removal', fontsize=14)
plt.tight_layout()
plt.savefig('plots/boxplots_after.png', dpi=150)
plt.close()
print("  → Saved: plots/boxplots_after.png")

# ─────────────────────────────────────────────────────────────
# STEP 7: Normalize & Standardize Features
# ─────────────────────────────────────────────────────────────
print("\n[STEP 7] Feature Scaling")
print("-" * 50)

scale_cols = ['Age', 'Fare', 'SibSp', 'Parch']

# MinMax Normalization (scales to [0, 1])
df_normalized = df.copy()
minmax = MinMaxScaler()
df_normalized[scale_cols] = minmax.fit_transform(df[scale_cols])

# Standard Scaling (mean=0, std=1)
df_standardized = df.copy()
scaler = StandardScaler()
df_standardized[scale_cols] = scaler.fit_transform(df[scale_cols])

print("  MinMax Normalization sample (Age, Fare):")
print(df_normalized[['Age', 'Fare']].describe().round(3))

print("\n  Standard Scaling sample (Age, Fare):")
print(df_standardized[['Age', 'Fare']].describe().round(3))

# ─────────────────────────────────────────────────────────────
# STEP 8: Correlation Heatmap (Bonus Visualization)
# ─────────────────────────────────────────────────────────────
print("\n[STEP 8] Correlation Heatmap (Bonus)")
print("-" * 50)

plt.figure(figsize=(10, 7))
corr = df_standardized.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            mask=mask, vmin=-1, vmax=1, linewidths=0.5)
plt.title('Feature Correlation Heatmap (After Preprocessing)', fontsize=13)
plt.tight_layout()
plt.savefig('plots/correlation_heatmap.png', dpi=150)
plt.close()
print("  → Saved: plots/correlation_heatmap.png")

# ─────────────────────────────────────────────────────────────
# STEP 9: Save Cleaned Dataset
# ─────────────────────────────────────────────────────────────
print("\n[STEP 9] Saving Cleaned Dataset")
print("-" * 50)

df_standardized.to_csv('titanic_cleaned.csv', index=False)
print("  → Saved: titanic_cleaned.csv")
print(f"  Final shape: {df_standardized.shape[0]} rows × {df_standardized.shape[1]} columns")
print(f"  Columns: {list(df_standardized.columns)}")
