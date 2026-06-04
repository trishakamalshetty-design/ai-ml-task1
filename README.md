# Task 1: Data Cleaning & Preprocessing
## AI & ML Internship | ElevateLabs

---

## 📌 Objective
Learn how to clean and prepare raw data for Machine Learning using the **Titanic Dataset**.

---

## 🛠 Tools & Libraries
| Tool | Purpose |
|------|---------|
| Python 3 | Core language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Plotting |
| Seaborn | Statistical visualizations |
| Scikit-learn | Encoding & Scaling |

---

## 📁 Project Structure
```
titanic_preprocessing/
│
├── preprocessing.py          ← Main script (all steps)
├── Titanic-Dataset.csv       ← Raw dataset
├── titanic_cleaned.csv       ← Final cleaned dataset
├── README.md                 ← This file
│
└── plots/
    ├── missing_values_heatmap.png
    ├── boxplots_before.png
    ├── boxplots_after.png
    └── correlation_heatmap.png
```

---

## 🔄 Steps Performed

### Step 1 — Load & Explore Dataset
- Loaded CSV using `pd.read_csv()`
- Checked shape, data types, `.describe()` statistics

### Step 2 — Missing Value Analysis
- Found: **Age (19.9%)**, **Cabin (77.1%)**, **Embarked (0.2%)** missing
- Visualized with a heatmap

### Step 3 — Handle Missing Values
| Column | Strategy | Reason |
|--------|----------|--------|
| Age | Fill with **median** | Skewed distribution; median is robust |
| Embarked | Fill with **mode** | Only 2 missing; most common port used |
| Cabin | **Dropped** | 77% missing — not recoverable |
| PassengerId, Name, Ticket | **Dropped** | No predictive value for ML |

### Step 4 — Encode Categorical Variables
- **Label Encoding** → `Sex` column (binary: female=0, male=1)
- **One-Hot Encoding** → `Embarked` column (3 categories → 2 dummy columns with `drop_first=True`)

### Step 5 & 6 — Outlier Detection & Removal
- Visualized outliers using **boxplots** (before and after)
- Removed outliers using **IQR method**:
  - `Age`: Removed 11 outliers
  - `Fare`: Removed 96 outliers
- Rows: 891 → 607 after cleaning

### Step 7 — Feature Scaling
- **MinMax Normalization** → scales all values to `[0, 1]`
- **StandardScaler** → transforms to mean=0, std=1
- Applied to: `Age`, `Fare`, `SibSp`, `Parch`

### Step 8 — Correlation Heatmap (Bonus)
- Visualized feature relationships after preprocessing

---

## 📊 Output
- Final cleaned dataset: `titanic_cleaned.csv`
- Shape: **607 rows × 9 columns**
- Columns: `Survived, Pclass, Sex, Age, SibSp, Parch, Fare, Embarked_Q, Embarked_S`

---

## 💡 Interview Questions — Quick Answers

**1. Types of missing data?**
- MCAR (Missing Completely At Random), MAR (Missing At Random), MNAR (Missing Not At Random)

**2. How to handle categorical variables?**
- Label Encoding (ordinal/binary), One-Hot Encoding (nominal), Target Encoding

**3. Normalization vs Standardization?**
- Normalization: scales to [0,1] using MinMax. Best when distribution unknown.
- Standardization: mean=0, std=1 using Z-score. Best for Gaussian-distributed data.

**4. How to detect outliers?**
- IQR method, Z-score method, Boxplots, Scatter plots

**5. Why is preprocessing important?**
- ML models assume clean, numeric, scaled data. Raw data causes poor accuracy, errors, and bias.

**6. One-Hot vs Label Encoding?**
- Label: assigns integers (0,1,2...) — good for ordinal/binary
- One-Hot: creates binary columns — good for nominal (no order)

**7. Handle data imbalance?**
- SMOTE (oversampling), undersampling, class_weight parameter, ensemble methods

**8. Can preprocessing affect accuracy?**
- Yes! Proper scaling, encoding, and outlier removal can significantly improve accuracy.

---

## ▶️ How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python preprocessing.py
```

---

*Submitted as part of AI & ML Internship — Task 1*
