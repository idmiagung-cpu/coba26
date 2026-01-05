import streamlit as st
import math
import random
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# =====================================================
# SESSION STATE
# =====================================================
if "locked" not in st.session_state:
    st.session_state.locked = False
if "df" not in st.session_state:
    st.session_state.df = None
if "labels" not in st.session_state:
    st.session_state.labels = None
if "clusters" not in st.session_state:
    st.session_state.clusters = None
if "centroids" not in st.session_state:
    st.session_state.centroids = None
if "data_2d" not in st.session_state:
    st.session_state.data_2d = None
if "centroids_2d" not in st.session_state:
    st.session_state.centroids_2d = None

# =====================================================
# KONFIGURASI HALAMAN
# =====================================================
st.set_page_config(
    page_title="Prototipe Segmentasi Anak Putus Sekolah",
    layout="wide"
)

st.title("📊 Prototipe Segmentasi Anak Putus Sekolah")
st.markdown(
    "Aplikasi web interaktif untuk melakukan segmentasi anak putus sekolah "
    "menggunakan algoritma **K-Means Clustering**."
)
st.divider()

# =====================================================
# SIDEBAR
# =====================================================
st.sidebar.header("⚙️ Pengaturan")

uploaded_file = st.sidebar.file_uploader("Upload Dataset CSV", type=["csv"])

K = st.sidebar.slider(
    "Jumlah Cluster (K)",
    min_value=2,
    max_value=8,
    value=4,
    disabled=st.session_state.locked
)

MAX_ITER = 100

if st.session_state.locked:
    st.sidebar.warning("🔒 Hasil klaster sudah dikunci")

# =====================================================
# FUNGSI K-MEANS
# =====================================================
def euclidean(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(len(a))))

def init_centroids(data, k):
    return [data[i][:] for i in random.sample(range(len(data)), k)]

def assign_clusters(data, centroids):
    clusters = [[] for _ in centroids]
    labels = []
    for idx, point in enumerate(data):
        distances = [euclidean(point, c) for c in centroids]
        cidx = distances.index(min(distances))
        clusters[cidx].append((idx + 1, point))
        labels.append(cidx)
    return clusters, labels

def compute_centroids(clusters, dim):
    centroids = []
    for cluster in clusters:
        if not cluster:
            centroids.append([0] * dim)
        else:
            centroids.append(
                [sum(p[1][i] for p in cluster) / len(cluster) for i in range(dim)]
            )
    return centroids

# =====================================================
# FUNGSI ANALISIS
# =====================================================
def kategori_kerentanan(skor):
    if skor >= 0.60:
        return "Sangat Tinggi (Sangat Rentan)"
    elif skor >= 0.40:
        return "Tinggi (Rentan)"
    elif skor >= 0.30:
        return "Rendah (Sedikit Lebih Baik)"
    else:
        return "Sangat Rendah (Lebih Baik)"

def deskripsi_cluster(skor):
    if skor >= 0.60:
        return {
            "Karakteristik": "• Pendidikan rendah\n• Ekonomi sangat lemah",
            "Tingkat Kerentanan": f"{skor:.2f} → Sangat Tinggi",
            "Penyebab": "Faktor ekonomi & pendidikan orang tua",
            "Solusi": "Bantuan sosial, beasiswa, pendampingan intensif"
        }
    elif skor >= 0.40:
        return {
            "Karakteristik": "• Ekonomi rentan\n• Pendidikan rendah",
            "Tingkat Kerentanan": f"{skor:.2f} → Tinggi",
            "Penyebab": "Pendapatan tidak stabil",
            "Solusi": "Subsidi pendidikan & monitoring"
        }
    elif skor >= 0.30:
        return {
            "Karakteristik": "• Ekonomi cukup\n• Motivasi belajar lemah",
            "Tingkat Kerentanan": f"{skor:.2f} → Rendah",
            "Penyebab": "Kurang pendampingan keluarga",
            "Solusi": "Bimbingan & motivasi pendidikan"
        }
    else:
        return {
            "Karakteristik": "• Kondisi relatif stabil",
            "Tingkat Kerentanan": f"{skor:.2f} → Sangat Rendah",
            "Penyebab": "Lingkungan belajar",
            "Solusi": "Monitoring berkala"
        }

# =====================================================
# LOAD DATASET & K-MEANS
# =====================================================
if uploaded_file is not None:
    df_raw = pd.read_csv(uploaded_file, header=None)

    dataset = df_raw.astype(float).values.tolist()
    dim = len(dataset[0])
    df = pd.DataFrame(dataset)

    st.success(f"📁 Dataset dimuat: {len(df)} data, {dim} variabel")

    if not st.session_state.locked and st.button("🚀 Proses K-Means"):
        random.seed(42)
        centroids = init_centroids(dataset, K)

        for _ in range(MAX_ITER):
            clusters, labels = assign_clusters(dataset, centroids)
            new_centroids = compute_centroids(clusters, dim)
            if centroids == new_centroids:
                break
            centroids = new_centroids

        pca = PCA(n_components=2)
        data_2d = pca.fit_transform(dataset)
        centroids_2d = pca.transform(centroids)

        st.session_state.df = df
        st.session_state.labels = labels
        st.session_state.clusters = clusters
        st.session_state.centroids = centroids
        st.session_state.data_2d = data_2d
        st.session_state.centroids_2d = centroids_2d
        st.session_state.locked = True

        st.success("✅ Proses K-Means selesai dan hasil dikunci")

# =====================================================
# TAMPILKAN HASIL
# =====================================================
if st.session_state.locked:
    df = st.session_state.df
    labels = st.session_state.labels
    data_2d = st.session_state.data_2d
    centroids_2d = st.session_state.centroids_2d

    hasil = df.copy()
    hasil["Cluster"] = [l + 1 for l in labels]

    st.subheader("🎯 Analisis Cluster")

    cluster_idx = st.selectbox("Pilih Cluster", range(1, K + 1))
    df_cluster = hasil[hasil["Cluster"] == cluster_idx]

    skor = df_cluster.drop(columns=["Cluster"]).values.mean()
    kategori = kategori_kerentanan(skor)
    deskripsi = deskripsi_cluster(skor)

    st.markdown(f"""
**Jumlah Data** : {len(df_cluster)}  
**Skor Rata-rata** : {skor:.2f}  
**Kategori** : {kategori}
""")

    # ===========================
    # TABEL ANGGOTA CLUSTER FINAL
    # ===========================
    st.subheader("📋 Anggota Cluster (Lengkap)")

    st.dataframe(
        df_cluster.reset_index(drop=True),
        use_container_width=True,
        height=500
    )

    # ===========================
    # PCA
    # ===========================
    fig, ax = plt.subplots()
    for i in range(K):
        pts = data_2d[[j for j in range(len(labels)) if labels[j] == i]]
        ax.scatter(pts[:, 0], pts[:, 1], alpha=0.3, label=f"Cluster {i+1}")

    ax.scatter(
        centroids_2d[:, 0],
        centroids_2d[:, 1],
        marker="*",
        s=300,
        c="black",
        label="Centroid"
    )
    ax.legend()
    st.pyplot(fig)

    st.success("✅ Semua anggota cluster tampil penuh & konsisten dengan hasil penelitian")
