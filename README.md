# 📚 Reading Renaissance — Founder War Room Dashboard

A Streamlit-based analytics dashboard for the **Reading Renaissance** consumer survey dataset (2,500 respondents).

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Re-generate synthetic data — skip if using the provided CSV
python data_creation.py

# 3. Run the dashboard
streamlit run app.py
```

> **Note:** The app expects `reading_renaissance_data.csv` in the same folder as `app.py`.

---

## 📁 File Structure

```
├── app.py                          # Main Streamlit dashboard
├── data_creation.py                # Synthetic data generator
├── reading_renaissance_data.csv    # Survey dataset (2,500 rows, 33 columns)
├── requirements.txt                # Python dependencies
└── README.md
```

---

## 📊 Dashboard Modules

| Module | What it does |
|---|---|
| **Market Overview** | KPIs, age/format breakdowns, intent distribution |
| **Customer Segments** | K-Means clustering (2–6 clusters), 3D scatter, silhouette score |
| **Product Affinity** | Apriori association rules for companion & inventory items |
| **Growth ML** | Random Forest classifier for purchase intent prediction |
| **Lead Predictor** | Upload new respondent CSV → get scored predictions + download |

---

## 🧹 Data Quality Notes

The dataset (`reading_renaissance_data.csv`) has been cleaned:
- `Annotation_Style`: 598 missing values filled with `"None"`
- `Monthly_Reading_Hours`: 56 rows had value `100` (likely a survey cap) → capped at `60`
- `Monthly_Lifestyle_Spend`: 126 extreme outliers (up to ₹1.99L/month) → capped at 99th percentile
- `Gifting_Frequency`: `"0"` label standardised to `"Never"`

---

## 📦 Dependencies

- `streamlit` — dashboard framework  
- `pandas`, `numpy` — data wrangling  
- `scikit-learn` — clustering & classification  
- `plotly` — interactive charts  
- `mlxtend` — association rule mining  
