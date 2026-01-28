import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# =========================
# App Title
# =========================
st.title("Wholesale Customers Segmentation")
st.write("Customer grouping using K-Means clustering based on annual spending.")

# =========================
# Load Dataset
# =========================
@st.cache_data
def load_data():
    return pd.read_csv("Wholesale customers data.csv")

df = load_data()

st.subheader("Dataset Preview")
st.dataframe(df.head())

# =========================
# Feature Selection
# =========================
spending_features = [
    'Fresh', 'Milk', 'Grocery',
    'Frozen', 'Detergents_Paper', 'Delicassen'
]

X = df[spending_features]

# =========================
# Data Scaling
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# Sidebar - K Selection
# =========================
st.sidebar.header("Clustering Settings")
k = st.sidebar.slider("Select Number of Clusters (K)", 2, 10, 4)

# =========================
# Elbow Method
# =========================
st.subheader("Elbow Method")

inertia = []
K_range = range(1, 11)

for i in K_range:
    km = KMeans(n_clusters=i, random_state=42)
    km.fit(X_scaled)
    inertia.append(km.inertia_)

fig1, ax1 = plt.subplots()
ax1.plot(K_range, inertia, marker='o')
ax1.set_xlabel("Number of Clusters (K)")
ax1.set_ylabel("Inertia")
ax1.set_title("Elbow Method")
st.pyplot(fig1)

# =========================
# KMeans Model
# =========================
kmeans = KMeans(n_clusters=k, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)

st.subheader("Cluster Distribution")
st.bar_chart(df['Cluster'].value_counts())

# =========================
# PCA Visualization
# =========================
st.subheader("Customer Clusters Visualization")

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
centers_pca = pca.transform(kmeans.cluster_centers_)

fig2, ax2 = plt.subplots()
scatter = ax2.scatter(X_pca[:, 0], X_pca[:, 1], c=df['Cluster'])
ax2.scatter(
    centers_pca[:, 0], centers_pca[:, 1],
    marker='X', s=200
)
ax2.set_xlabel("PCA Component 1")
ax2.set_ylabel("PCA Component 2")
ax2.set_title("Customer Segments")
st.pyplot(fig2)

# =========================
# Cluster Profiling
# =========================
st.subheader("Cluster Profiling (Average Spending)")
cluster_profile = df.groupby('Cluster')[spending_features].mean()
st.dataframe(cluster_profile)

# =========================
# Business Insights
# =========================
st.subheader("Business Insights")

st.write("""
- **Cluster 0**: Retail-focused customers → Bundle grocery & milk products  
- **Cluster 1**: Premium customers → Priority supply & premium pricing  
- **Cluster 2**: Bulk buyers → Long-term wholesale contracts  
- **Cluster 3**: Low spenders → Promotional campaigns
""")

# =========================
# Final Dataset
# =========================
st.subheader("Final Dataset with Cluster Labels")
st.dataframe(df.head(20))
