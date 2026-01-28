import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# =========================
# 1️⃣ App Title & Description
# =========================
st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")

st.title("🟢 Customer Segmentation Dashboard")
st.write(
    "This system uses **K-Means Clustering** to group customers based on their "
    "purchasing behavior and similarities."
)

# =========================
# Load Dataset
# =========================
@st.cache_data
def load_data():
    return pd.read_csv("Wholesale customers data.csv")

df = load_data()

numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()

# =========================
# 2️⃣ Input Section (Sidebar)
# =========================
st.sidebar.header("🔧 Clustering Controls")

feature_1 = st.sidebar.selectbox("Select Feature 1", numeric_cols, index=2)
feature_2 = st.sidebar.selectbox("Select Feature 2", numeric_cols, index=3)

k = st.sidebar.slider(
    "Select Number of Clusters (K)",
    min_value=2,
    max_value=10,
    value=4
)

random_state = st.sidebar.number_input(
    "Random State (Optional)",
    min_value=0,
    value=42
)

run_button = st.sidebar.button("🟦 Run Clustering")

# =========================
# Validation
# =========================
if feature_1 == feature_2:
    st.warning("⚠️ Please select two different features.")
    st.stop()

# =========================
# 3️⃣ Clustering Control
# =========================
if run_button:

    # Prepare data
    X = df[[feature_1, feature_2]]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # KMeans
    kmeans = KMeans(n_clusters=k, random_state=random_state)
    clusters = kmeans.fit_predict(X_scaled)

    df["Cluster"] = clusters
    centers = scaler.inverse_transform(kmeans.cluster_centers_)

    # =========================
    # 4️⃣ Visualization Section
    # =========================
    st.subheader("📊 Cluster Visualization")

    fig, ax = plt.subplots()
    scatter = ax.scatter(
        df[feature_1],
        df[feature_2],
        c=df["Cluster"]
    )

    ax.scatter(
        centers[:, 0],
        centers[:, 1],
        s=300,
        marker="X"
    )

    ax.set_xlabel(feature_1)
    ax.set_ylabel(feature_2)
    ax.set_title("Customer Clusters")

    st.pyplot(fig)

    # =========================
    # 5️⃣ Cluster Summary Section
    # =========================
    st.subheader("📋 Cluster Summary")

    summary = (
        df.groupby("Cluster")
        .agg(
            Count=("Cluster", "count"),
            Avg_Feature_1=(feature_1, "mean"),
            Avg_Feature_2=(feature_2, "mean")
        )
        .reset_index()
    )

    st.dataframe(summary)

    # =========================
    # 6️⃣ Business Interpretation
    # =========================
    st.subheader("💡 Business Interpretation")

    for _, row in summary.iterrows():
        cid = int(row["Cluster"])
        count = row["Count"]

        if row["Avg_Feature_1"] > summary["Avg_Feature_1"].mean():
            insight = "High-spending customers"
        elif row["Avg_Feature_1"] < summary["Avg_Feature_1"].mean():
            insight = "Budget-conscious customers"
        else:
            insight = "Moderate spenders"

        st.write(f"🟢 **Cluster {cid}**: {insight} ({count} customers)")

    # =========================
    # 7️⃣ User Guidance / Insight Box
    # =========================
    st.info(
        "📌 Customers in the same cluster exhibit similar purchasing behaviour "
        "and can be targeted with similar business strategies."
    )

else:
    st.info("👈 Select features, choose K, and click **Run Clustering** to begin.")
