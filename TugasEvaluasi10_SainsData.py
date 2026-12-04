#Persiapan
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

##Library Modelling
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans, AgglomerativeClustering
from scipy.cluster.hierarchy import linkage, dendrogram

# Load Data
path = "https://raw.githubusercontent.com/google/yggdrasil-decision-forests/main/yggdrasil_decision_forests/test_data/dataset/abalone.csv"
df_modelling = pd.read_csv(path)

# Pemeriksaan Data dan preprocessing data
df_modelling.describe()
df_modelling.dtypes
df_modelling.isna().sum()

##Height bernilai 0 tidak masuk akal (tinggi cangkang), dianggap data hilang
df_modelling["Height"] = df_modelling["Height"].replace(0, np.nan)
df_modelling.isna().sum()
df_modelling["Height"] = df_modelling["Height"].fillna(df_modelling["Height"].mean())
df_modelling.isna().sum()

#Kasus 3: Hierarchical clustering, segmentasi tipe abalon
fitur = ["LongestShell", "Diameter", "Height", "WholeWeight",
         "ShuckedWeight", "VisceraWeight", "ShellWeight", "Rings"]
list_fitur_HC = df_modelling[fitur]

##Splitting data (sama dengan splitting K-Means: 85% traine, 15% test)
traine_data_hc, test_data_hc = train_test_split(
    list_fitur_HC, test_size=0.15, train_size=0.85,
    random_state=42
)
len(traine_data_hc)
len(test_data_hc)

##Standardisasi
scaler_hc = StandardScaler()
scale_traine_hc = scaler_hc.fit_transform(traine_data_hc)
scale_test_hc = scaler_hc.transform(test_data_hc)
print(scaler_hc.mean_)
print(scaler_hc.scale_)
print(scaler_hc.var_)
len(scale_traine_hc)
len(scale_test_hc)

##Menentukan Linkage dan Dendogram
"""
linkage ialah aturan untuk mengukur jarak antar dua cluster saat hierarchical clustering memutuskan cluster mana yang digabung berikutnya. (ward, single, complete, dan average)
"""
linkage_hc = linkage(scale_traine_hc, method="ward")

"""
Dendrogram adalah diagram berbentuk pohon terbalik yang menunjukkan urutan penggabungan data dalam hierarchical clustering, beserta jarak saat penggabungan itu terjadi.
"""
fig, axes = plt.subplots(2, 2, figsize=(14, 8))

dendrogram(linkage_hc, truncate_mode="lastp", ax=axes[0, 0])
axes[0, 0].set_title("lastp (default p=30)")

dendrogram(linkage_hc, truncate_mode="lastp", p=7, ax=axes[0, 1])
axes[0, 1].set_title("lastp, p=7")

dendrogram(linkage_hc, truncate_mode="level", ax=axes[1, 0])
axes[1, 0].set_title("level (default p=30)")

dendrogram(linkage_hc, truncate_mode="level", p=3, ax=axes[1, 1])
axes[1, 1].set_title("level, p=3")

plt.tight_layout()
plt.show()

##Membuat Model
k_optimal1 = 2
k_optimal2 = 3

aggromerative_model1 = AgglomerativeClustering(
    n_clusters=k_optimal1, linkage="ward"
    ).fit_predict(scale_traine_hc)

aggromerative_model2 = AgglomerativeClustering(
    n_clusters=k_optimal2, linkage="ward"
    ).fit_predict(scale_traine_hc)

##Pembanding: K-Means k=3 pada data traine yang sama
kmeans_model = KMeans(n_clusters=3, n_init=10, random_state=42)
kmeans_model.fit(scale_traine_hc)
sil_traine = silhouette_score(scale_traine_hc, kmeans_model.labels_)

##Evaluasi Model
sil_hc1 = silhouette_score(scale_traine_hc, aggromerative_model1)
sil_hc2 = silhouette_score(scale_traine_hc, aggromerative_model2)
print(f"Silhouette Hierarchical k=2: {sil_hc1:.2f}")
print(f"Silhouette Hierarchical k=3: {sil_hc2:.2f}")
print(f"Silhouette K-Means k=3     : {sil_traine:.2f}")

##Interpretasi Model
hasil_clustering_hc = traine_data_hc.copy()
hasil_clustering_hc["Type"] = df_modelling.loc[hasil_clustering_hc.index, "Type"]
hasil_clustering_hc["clustering_hc_model1"] = aggromerative_model1
hasil_clustering_hc["clustering_hc_model2"] = aggromerative_model2

inter_cluster_hc1 = hasil_clustering_hc.groupby("clustering_hc_model1")[fitur].mean().round(2)
inter_cluster_hc2 = hasil_clustering_hc.groupby("clustering_hc_model2")[fitur].mean().round(2)
inter_cluster_hc1["jumlah"] = hasil_clustering_hc["clustering_hc_model1"].value_counts().sort_index()
inter_cluster_hc2["jumlah"] = hasil_clustering_hc["clustering_hc_model2"].value_counts().sort_index()
print(inter_cluster_hc1)
print(inter_cluster_hc2)

print("=== Pivot Table Hasil Clustering Hierarchy ===")
print(pd.crosstab(hasil_clustering_hc["clustering_hc_model1"], hasil_clustering_hc["Type"]))
print("-"*60)
print(pd.crosstab(hasil_clustering_hc["clustering_hc_model2"], hasil_clustering_hc["Type"]))