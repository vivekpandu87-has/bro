import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, classification_report
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from mlxtend.frequent_patterns import apriori, association_rules

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Reading Renaissance | Founder War Room",
    page_icon="📚",
    layout="wide",
)

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv('reading_renaissance_data.csv')

try:
    df = load_data()
except FileNotFoundError:
    st.error("❌ Data file not found. Please run `data_creation.py` first to generate `reading_renaissance_data.csv`.")
    st.stop()

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("📚 Reading Renaissance")
st.sidebar.markdown("**Founder War Room**")
menu = ["Market Overview", "Customer Segments", "Product Affinity", "Growth ML", "Lead Predictor"]
choice = st.sidebar.radio("Navigate", menu)

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Dataset:** {len(df):,} respondents")
st.sidebar.markdown(f"**Columns:** {df.shape[1]}")

# ── Preprocessing helper ──────────────────────────────────────────────────────
@st.cache_data
def preprocess(dataframe):
    df_ml = dataframe.copy()
    for col in df_ml.select_dtypes(include=['object']).columns:
        if col != 'Respondent_ID':
            df_ml[col] = LabelEncoder().fit_transform(df_ml[col].astype(str))
    return df_ml

df_ml = preprocess(df)

# ══════════════════════════════════════════════════════════════════════════════
# 1. MARKET OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if choice == "Market Overview":
    st.title("📊 Market Overview")
    st.markdown("High-level snapshot of survey respondents and their reading habits.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Respondents", f"{len(df):,}")
    c2.metric("Avg Reading Hrs/Month", f"{df['Monthly_Reading_Hours'].mean():.1f}")
    c3.metric("Avg Lifestyle Spend (₹)", f"{df['Monthly_Lifestyle_Spend'].mean():,.0f}")
    c4.metric("Intent: Yes %", f"{(df['Final_Intent']=='Yes').mean()*100:.1f}%")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Age Group × Primary Format")
        fig = px.histogram(df, x="Age_Group", color="Primary_Format", barmode="group",
                           color_discrete_sequence=px.colors.qualitative.Vivid)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("City Tier Distribution")
        fig2 = px.pie(df, names="City_Tier", hole=0.4,
                      color_discrete_sequence=px.colors.qualitative.Pastel)
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Reading Motivation")
        fig3 = px.histogram(df, x="Reading_Motivation", color="Age_Group",
                            color_discrete_sequence=px.colors.qualitative.Safe)
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.subheader("Purchase Intent")
        fig4 = px.pie(df, names="Final_Intent",
                      color_discrete_sequence=["#2ecc71","#e74c3c","#f39c12"])
        st.plotly_chart(fig4, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# 2. CUSTOMER SEGMENTS
# ══════════════════════════════════════════════════════════════════════════════
elif choice == "Customer Segments":
    st.title("🎯 Customer Segmentation (K-Means)")

    features = ['Aesthetic_Importance', 'Monthly_Reading_Hours', 'Monthly_Lifestyle_Spend',
                'Eco_Importance']
    X = StandardScaler().fit_transform(df_ml[features])

    k = st.slider("Number of Clusters", min_value=2, max_value=6, value=4)

    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    df['Cluster'] = kmeans.labels_ if hasattr(kmeans, 'labels_') else kmeans.fit_predict(X)
    df['Cluster'] = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)

    sil = silhouette_score(X, df['Cluster'])
    st.metric("Silhouette Score", f"{sil:.3f}", help="Closer to 1.0 = better-defined clusters")

    col1, col2 = st.columns(2)
    with col1:
        fig = px.scatter_3d(df,
                            x='Monthly_Reading_Hours',
                            y='Monthly_Lifestyle_Spend',
                            z='Aesthetic_Importance',
                            color=df['Cluster'].astype(str),
                            title="3D Cluster View",
                            labels={"color": "Cluster"},
                            color_discrete_sequence=px.colors.qualitative.Bold)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Cluster Profiles")
        profile = df.groupby('Cluster')[features].mean().round(2)
        st.dataframe(profile, use_container_width=True)

        fig2 = px.bar(profile.reset_index().melt(id_vars='Cluster'),
                      x='Cluster', y='value', color='variable', barmode='group',
                      title="Cluster Feature Means")
        st.plotly_chart(fig2, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# 3. PRODUCT AFFINITY (Association Rules)
# ══════════════════════════════════════════════════════════════════════════════
elif choice == "Product Affinity":
    st.title("🛒 Product Affinity — Association Rules")
    st.markdown("Discover which companion products are bought/used together.")

    tab1, tab2 = st.tabs(["Companion Items", "Inventory Items"])

    def run_apriori(basket_df, min_sup, min_conf, min_lift):
        # Ensure boolean dtype for mlxtend
        basket_bool = basket_df.astype(bool)
        freq = apriori(basket_bool, min_support=min_sup, use_colnames=True)
        if freq.empty:
            return pd.DataFrame(), pd.DataFrame()
        # mlxtend ≥ 0.23 uses num_itemsets parameter
        try:
            rules = association_rules(freq, metric="lift", min_threshold=min_lift,
                                      num_itemsets=len(freq))
        except TypeError:
            rules = association_rules(freq, metric="lift", min_threshold=min_lift)
        rules = rules[rules['confidence'] >= min_conf]
        rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
        rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))
        return freq, rules

    with tab1:
        comp_cols = ['Comp_Tea_Coffee', 'Comp_Scented_Candle', 'Comp_Music', 'Comp_Snacks']
        min_sup = st.slider("Min Support (Companions)", 0.05, 0.5, 0.1, key="cs")
        min_conf = st.slider("Min Confidence (Companions)", 0.1, 1.0, 0.3, key="cc")
        min_lift = st.slider("Min Lift (Companions)", 0.5, 3.0, 1.0, key="cl")
        freq, rules = run_apriori(df[comp_cols], min_sup, min_conf, min_lift)
        if rules.empty:
            st.warning("No rules found. Try lowering the thresholds.")
        else:
            st.success(f"{len(rules)} rules found.")
            st.dataframe(rules[['antecedents','consequents','support','confidence','lift']].sort_values('lift', ascending=False),
                         use_container_width=True)
            fig = px.scatter(rules, x='support', y='confidence', size='lift',
                             color='lift', hover_data=['antecedents','consequents'],
                             title="Support vs Confidence (bubble = lift)")
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        inv_cols = ['Inv_Kindle','Inv_Reading_Light','Inv_Bookmarks','Inv_Scented_Candles','Inv_Planner']
        min_sup2 = st.slider("Min Support (Inventory)", 0.05, 0.5, 0.1, key="is")
        min_conf2 = st.slider("Min Confidence (Inventory)", 0.1, 1.0, 0.3, key="ic")
        min_lift2 = st.slider("Min Lift (Inventory)", 0.5, 3.0, 1.0, key="il")
        freq2, rules2 = run_apriori(df[inv_cols], min_sup2, min_conf2, min_lift2)
        if rules2.empty:
            st.warning("No rules found. Try lowering the thresholds.")
        else:
            st.success(f"{len(rules2)} rules found.")
            st.dataframe(rules2[['antecedents','consequents','support','confidence','lift']].sort_values('lift', ascending=False),
                         use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# 4. GROWTH ML
# ══════════════════════════════════════════════════════════════════════════════
elif choice == "Growth ML":
    st.title("🤖 Growth ML — Purchase Intent Classifier")

    feature_cols = [c for c in df_ml.columns if c not in ['Final_Intent', 'Respondent_ID']]
    X = df_ml[feature_cols]
    y = df_ml['Final_Intent']

    test_size = st.slider("Test Split %", 10, 40, 20) / 100
    n_estimators = st.slider("Number of Trees", 50, 300, 100, step=50)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    st.subheader("Classification Report")
    report = classification_report(y_test, y_pred, output_dict=True)
    st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)

    st.subheader("Feature Importances")
    imp = pd.DataFrame({'Feature': feature_cols, 'Importance': model.feature_importances_})
    imp = imp.sort_values('Importance', ascending=False).head(15)
    fig = px.bar(imp, x='Importance', y='Feature', orientation='h',
                 color='Importance', color_continuous_scale='Teal',
                 title="Top 15 Predictive Features")
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# 5. LEAD PREDICTOR
# ══════════════════════════════════════════════════════════════════════════════
elif choice == "Lead Predictor":
    st.title("📈 Lead Predictor — Score New Respondents")
    st.markdown("Upload a CSV with the same columns as the training data (minus `Final_Intent`) to score new leads.")

    up = st.file_uploader("Upload New Respondent CSV", type=["csv"])

    if up:
        new_df = pd.read_csv(up)
        st.subheader("Preview of Uploaded Data")
        st.dataframe(new_df.head(), use_container_width=True)

        # Preprocess uploaded data
        new_ml = new_df.copy()
        for col in new_ml.select_dtypes(include=['object']).columns:
            if col != 'Respondent_ID':
                new_ml[col] = LabelEncoder().fit_transform(new_ml[col].astype(str))

        # Train model on full dataset
        feature_cols = [c for c in df_ml.columns if c not in ['Final_Intent', 'Respondent_ID']]
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(df_ml[feature_cols], df_ml['Final_Intent'])

        try:
            common_cols = [c for c in feature_cols if c in new_ml.columns]
            preds = model.predict(new_ml[common_cols])
            proba = model.predict_proba(new_ml[common_cols])

            new_df['Predicted_Intent'] = preds
            classes = model.classes_
            for i, cls in enumerate(classes):
                new_df[f'Prob_{cls}'] = proba[:, i]

            st.success(f"✅ Scored {len(new_df)} leads!")
            st.dataframe(new_df, use_container_width=True)

            fig = px.pie(new_df, names='Predicted_Intent',
                         title="Predicted Intent Distribution",
                         color_discrete_sequence=["#2ecc71","#e74c3c","#f39c12"])
            st.plotly_chart(fig, use_container_width=True)

            csv_out = new_df.to_csv(index=False).encode('utf-8')
            st.download_button("⬇️ Download Scored CSV", csv_out,
                               file_name="scored_leads.csv", mime="text/csv")

        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.info("Make sure your uploaded CSV has the same feature columns as the training data.")
    else:
        st.info("👆 Upload a CSV file to get started. The file should have the same columns as `reading_renaissance_data.csv` (excluding `Final_Intent`).")
        st.markdown("**Expected columns include:** Age_Group, City_Tier, Occupation, Monthly_Reading_Hours, Primary_Format, Reading_Motivation, Attention_Span, Aesthetic_Importance, Comp_*, Inv_*, Monthly_Lifestyle_Spend, Eco_Importance")
