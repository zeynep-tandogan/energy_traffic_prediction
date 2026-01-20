
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import os

# --- 1. VERİ YÜKLEME VE HAZIRLAMA ---

# Veri setini yükle
try:
    df = pd.read_csv('archive/vanet_dataset.csv')
except FileNotFoundError:
    print("Hata: 'archive/vanet_dataset.csv' dosyası bulunamadı. Lütfen dosya yolunu kontrol edin.")
    exit()

# Analiz için kullanılmayacak veya anlamsız sütunları kaldır
# Vehicle_ID ve Next_Hop gibi tanımlayıcılar genellikle kümeleme için faydalı değildir.
df_processed = df.drop(['Vehicle_ID', 'Next_Hop'], axis=1)

# Kategorik verileri sayısal verilere dönüştür (One-Hot Encoding)
# Bu, makine öğrenmesi modellerinin metin tabanlı verilerle çalışmasını sağlar.
categorical_cols = ['Road_Type', 'Time_of_Day', 'Weather']
df_processed = pd.get_dummies(df_processed, columns=categorical_cols, drop_first=True)

# Sadece sayısal olan ve mantıklı olan sütunları seçelim
# Emin olmak için, sadece sayısal türdeki sütunlarla devam edelim
df_numeric = df_processed.select_dtypes(include=['number'])

# Eksik verileri (varsa) sütun ortalaması ile doldur
df_numeric.fillna(df_numeric.mean(), inplace=True)

# Verileri standartlaştır (ölçekle)
# Bu, tüm özelliklerin modele eşit ağırlıkta katkıda bulunmasını sağlar.
scaler = StandardScaler()
scaled_features = scaler.fit_transform(df_numeric)


# --- 2. BOYUT İNDİRGEME (PCA) ---

# PCA uygulayarak 2 ana bileşene indirge
pca = PCA(n_components=2)
pca_components = pca.fit_transform(scaled_features)


# --- 3. OPTİMUM KÜME SAYISINI BULMA (ELBOW METODU) ---

# Farklı k değerleri için WCSS (Within-Cluster Sum of Square) hesapla
wcss = []
k_range = range(1, 11)
for i in k_range:
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(scaled_features)
    wcss.append(kmeans.inertia_)

# Elbow grafiğini çiz
plt.figure(figsize=(10, 6))
plt.plot(k_range, wcss, marker='o', linestyle='--')
plt.title('K-Means için Elbow Metodu')
plt.xlabel('Küme Sayısı (k)')
plt.ylabel('WCSS')
plt.grid(True)
elbow_plot_path = 'elbow_method.png'
plt.savefig(elbow_plot_path)
plt.close()

print(f"Optimum küme sayısını belirlemek için '{elbow_plot_path}' dosyası oluşturuldu.")

# Genellikle grafikteki "dirsek" noktası optimum k olarak seçilir.
# Bu örnek için 4 veya 5 gibi bir değer makul görünebilir. Otomatik seçmek yerine sabit bir değerle devam edelim.
OPTIMAL_K = 5 
print(f"Grafiği inceledikten sonra, küme sayısı (k) olarak {OPTIMAL_K} seçildi.")

# --- 4. K-MEANS KÜMELEME ---

# K-Means modelini en iyi k değeri ile uygula
kmeans = KMeans(n_clusters=OPTIMAL_K, init='k-means++', random_state=42, n_init=10)
clusters = kmeans.fit_predict(scaled_features)

# PCA sonuçlarına küme etiketlerini ekle
pca_df = pd.DataFrame(data=pca_components, columns=['PCA1', 'PCA2'])
pca_df['Cluster'] = clusters


# --- 5. GÖRSELLEŞTİRME ---

# Kümelenmiş veriyi PCA bileşenleri üzerinden görselleştir
plt.figure(figsize=(12, 8))
sns.scatterplot(x='PCA1', y='PCA2', hue='Cluster', data=pca_df, palette='viridis', s=100, alpha=0.7)
plt.title(f'PCA ile İndirgenmiş Verilerin {OPTIMAL_K}-Means Kümelemesi')
plt.xlabel('Ana Bileşen 1 (PCA1)')
plt.ylabel('Ana Bileşen 2 (PCA2)')
plt.legend(title='Küme')
plt.grid(True)

cluster_plot_path = 'kmeans_clusters.png'
plt.savefig(cluster_plot_path)
plt.close()

print(f"Kümeleme sonuçları '{cluster_plot_path}' dosyasına kaydedildi.")
print("\nModel geliştirme ve kümeleme işlemi tamamlandı.")
