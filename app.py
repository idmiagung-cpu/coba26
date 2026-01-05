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

uploaded_file = st.sidebar.file_uploader(
    "Upload Dataset CSV",
    type=["csv"]
)

K = st.sidebar.slider(
    "Jumlah Cluster (K)",
    min_value=2,
    max_value=8,
    value=4,
    disabled=st.session_state.locked
)

MAX_ITER = 100

if st.session_state.locked:
    st.sidebar.warning("🔒 Hasil klaster telah dikunci")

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
        centroids.append(
            [sum(p[1][i] for p in cluster) / len(cluster) for i in range(dim)]
            if cluster else [0] * dim
        )
    return centroids

# =====================================================
# KATEGORI & DESKRIPSI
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
        tingkat = "Sangat Tinggi (Sangat Rentan)"
    elif skor >= 0.40:
        tingkat = "Tinggi (Rentan)"
    elif skor >= 0.30:
        tingkat = "Rendah (Sedikit Lebih Baik)"
    else:
        tingkat = "Sangat Rendah (Lebih Baik)"

    return {
        "Karakteristik": """
• Pendidikan orang tua rendah
• Pekerjaan tidak stabil
• Penghasilan rendah
• Jumlah tanggungan relatif besar
• Kondisi rumah kurang layak
""",
        "Tingkat": f"Skor Kerentanan {skor:.2f} → {tingkat}",
        "Solusi": """
• Bantuan sosial dan beasiswa pendidikan
• Pendampingan keluarga
• Monitoring sekolah secara berkala
• Program pemberdayaan ekonomi keluarga
"""
    }

# =====================================================
# LOAD DATASET & PROSES K-MEANS
# =====================================================
if uploaded_file is not None:
    try:
        df_raw = pd.read_csv(uploaded_file, header=None)
    except:
        st.error("❌ Gagal membaca file CSV")
        st.stop()

    dataset = []
    for _, row in df_raw.iterrows():
        try:
            dataset.append([float(x) for x in row.tolist()])
        except:
            continue

    if len(dataset) == 0:
        st.error("❌ Dataset tidak valid")
        st.stop()

    dim = len(dataset[0])
    dataset = [row for row in dataset if len(row) == dim]
    df = pd.DataFrame(dataset)

    st.success(f"📁 Dataset dimuat: {len(df)} data, {dim} variabel")

    if not st.session_state.locked:
        if st.button("🚀 Proses K-Means"):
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

            st.success("✅ Proses K-Means selesai dan dikunci")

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

    hasil.columns = [
        "Pendidikan_Ortu",
        "Pekerjaan_Ortu",
        "Penghasilan",
        "Jumlah_Tanggungan",
        "Kondisi_Rumah",
        "Cluster"
    ]

    st.divider()
    st.subheader("🎯 Analisis Cluster")

    # Skor cluster
    cluster_scores = []
    for i in range(1, K + 1):
        skor = hasil[hasil["Cluster"] == i].drop(columns=["Cluster"]).values.mean()
        cluster_scores.append(skor)

    fig, ax = plt.subplots()
    ax.bar(range(1, K + 1), cluster_scores)
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Skor Kerentanan")
    ax.set_title("Skor Kerentanan Tiap Cluster")
    st.pyplot(fig)

    # Pilih cluster
    cluster_idx = st.selectbox("Pilih Cluster:", range(1, K + 1))
    df_cluster = hasil[hasil["Cluster"] == cluster_idx]

    skor = df_cluster.drop(columns=["Cluster"]).values.mean()
    info = deskripsi_cluster(skor)

    st.markdown(f"""
### 📌 Ringkasan Cluster {cluster_idx}
- Jumlah Data : **{len(df_cluster)}**
- Skor Rata-rata : **{skor:.2f}**
- Tingkat Kerentanan : **{kategori_kerentanan(skor)}**
""")

    # PCA
    fig_pca, ax_pca = plt.subplots()
    for i in range(K):
        pts = data_2d[[j for j in range(len(labels)) if labels[j] == i]]
        ax_pca.scatter(pts[:, 0], pts[:, 1], alpha=0.3)
    ax_pca.scatter(
        centroids_2d[:, 0],
        centroids_2d[:, 1],
        marker="*",
        s=300,
        c="black"
    )
    ax_pca.set_title("PCA Scatter Plot")
    st.pyplot(fig_pca)

    # =========================
    # TABEL ANGGOTA CLUSTER
    # =========================
    st.subheader("📋 Anggota Cluster (Lengkap)")

    df_tampil = df_cluster.drop(columns=["Cluster"]).reset_index(drop=True)

    st.dataframe(
        df_tampil,
        use_container_width=True,
        height=400
    )

    # Deskripsi
    st.subheader("🧬 Karakteristik Cluster")
    st.markdown(info["Karakteristik"])

    st.subheader("⚠️ Tingkat Kerentanan")
    st.markdown(info["Tingkat"])

    st.subheader("💡 Rekomendasi")
    st.markdown(info["Solusi"])

    st.success("✅ Analisis siap digunakan untuk pengambilan kebijakan")
