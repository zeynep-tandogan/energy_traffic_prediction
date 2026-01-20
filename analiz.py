import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import math
import os

# Görselleştirme Ayarları
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (20, 15) # Varsayılan figür boyutu

# --- 1. VERİ YÜKLEME VE HAZIRLIK ---
print("--- Veri Yükleniyor ve Hazırlanıyor ---")
# Dosya yolunu kontrol edin
file_path = 'archive/vanet_dataset.csv' 

try:
    df = pd.read_csv(file_path)
    print(f"Veri seti yüklendi. Boyut: {df.shape}")
except FileNotFoundError:
    print("HATA: Dosya bulunamadı. Lütfen dosya yolunu kontrol edin.")
    exit()

# Analiz edilmeyecek ID ve Koordinat sütunlarını çıkaralım (Gürültü yapmaması için)
cols_to_exclude = ['Vehicle_ID', 'Pos_X', 'Pos_Y', 'Next_Hop']
df_analysis = df.drop(columns=cols_to_exclude, errors='ignore')

# Sütun Tiplerini Ayıralım
numeric_cols = df_analysis.select_dtypes(include=['float64', 'int64']).columns.tolist()
categorical_cols = df_analysis.select_dtypes(include=['object']).columns.tolist()
target_col = 'Energy_Consumption' # Ana Hedef Değişkenimiz

print(f"Sayısal Sütunlar: {len(numeric_cols)}")
print(f"Kategorik Sütunlar: {len(categorical_cols)}")

# Çıktılar için klasör kontrolü (Yoksa oluşturur)
if not os.path.exists('analiz_cikti'):
    os.makedirs('analiz_cikti')

# --- FONKSİYON: OTOMATİK GRID OLUŞTURUCU ---
def create_subplot_grid(columns, title_prefix):
    """Sütun sayısına göre dinamik satır/sütun hesaplar ve figür oluşturur."""
    num_plots = len(columns)
    cols = 3  # Her satırda 3 grafik olsun
    rows = math.ceil(num_plots / cols)
    
    fig, axes = plt.subplots(rows, cols, figsize=(20, rows * 5))
    fig.suptitle(title_prefix, fontsize=20, y=1.02)
    
    # Eksenleri düzleştir (döngüde kolay gezmek için)
    axes_flat = axes.flatten() if num_plots > 1 else [axes]
    
    return fig, axes_flat, rows, cols

# =============================================================================
# ANALİZ 1: SAYISAL DEĞİŞKENLERİN DAĞILIMI (HISTOGRAM / KDE)
# Amacı: Verilerin normal dağılıp dağılmadığını, çarpıklığı görmek.
# =============================================================================
print("\n[1/4] Sayısal Dağılım Analizi Yapılıyor...")

fig, axes, rows, cols = create_subplot_grid(numeric_cols, "1. Tüm Sayısal Değişkenlerin Dağılım Analizi")

for i, col in enumerate(numeric_cols):
    sns.histplot(df[col], kde=True, ax=axes[i], color='skyblue', edgecolor='black')
    axes[i].set_title(f'{col} Dağılımı', fontsize=12, fontweight='bold')
    axes[i].set_xlabel('')

# Boş kalan grafikleri gizle
for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.savefig('analiz_cikti/1_Sayisal_Dagilimlar.png', bbox_inches='tight')
plt.show()
print("-> Kaydedildi: analiz_cikti/1_Sayisal_Dagilimlar.png")


# =============================================================================
# ANALİZ 2: KATEGORİK DEĞİŞKENLERİN HEDEF DEĞİŞKENE ETKİSİ (BOX PLOT)
# Amacı: Yol tipi, Hava durumu vb. enerji tüketimini nasıl değiştiriyor?
# =============================================================================
print("\n[2/4] Kategorik vs. Hedef Değişken Analizi Yapılıyor...")

if categorical_cols:
    fig, axes, rows, cols = create_subplot_grid(categorical_cols, f"2. Kategorik Değişkenlerin '{target_col}' Üzerindeki Etkisi")

    for i, col in enumerate(categorical_cols):
        # Boxplot çizimi
        sns.boxplot(x=col, y=target_col, data=df, ax=axes[i], palette="Set2")
        axes[i].set_title(f'{col} vs. {target_col}', fontsize=12, fontweight='bold')
        axes[i].tick_params(axis='x', rotation=45)

    # Boş kalanları gizle
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.savefig('analiz_cikti/2_Kategorik_Etkiler.png', bbox_inches='tight')
    plt.show()
    print("-> Kaydedildi: analiz_cikti/2_Kategorik_Etkiler.png")
else:
    print("-> Kategorik değişken bulunamadı, bu adım atlandı.")


# =============================================================================
# ANALİZ 3: SAYISAL DEĞİŞKENLER VS. HEDEF DEĞİŞKEN (SCATTER PLOT)
# Amacı: Hız, İvme vb. ile Enerji arasındaki ilişkiyi (nokta nokta) görmek.
# =============================================================================
print("\n[3/4] Sayısal Değişkenler vs. Hedef Değişken Analizi Yapılıyor...")

# Hedef değişkenin kendisini listeden çıkarıyoruz (kendisiyle scatter mantıksız)
scatter_cols = [col for col in numeric_cols if col != target_col]

fig, axes, rows, cols = create_subplot_grid(scatter_cols, f"3. Sayısal Değişkenlerin '{target_col}' ile İlişkisi")

for i, col in enumerate(scatter_cols):
    # Scatter plot (Road_Type'a göre renklendirme ekleyerek daha fazla bilgi katalım)
    sns.scatterplot(x=df[col], y=df[target_col], ax=axes[i], hue=df['Road_Type'], alpha=0.6, palette='viridis')
    axes[i].set_title(f'{col} vs. {target_col}', fontsize=12, fontweight='bold')
    axes[i].legend(loc='upper right', fontsize='small')

# Boş kalanları gizle
for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.savefig('analiz_cikti/3_Sayisal_Iliskiler_Scatter.png', bbox_inches='tight')
plt.show()
print("-> Kaydedildi: analiz_cikti/3_Sayisal_Iliskiler_Scatter.png")


# =============================================================================
# ANALİZ 4: KORELASYON MATRİSİ (HEATMAP)
# Amacı: Tüm sayısal değişkenlerin birbiriyle ilişkisini tek haritada görmek.
# =============================================================================
print("\n[4/4] Korelasyon Matrisi Oluşturuluyor...")

plt.figure(figsize=(16, 14))
corr = df_analysis.select_dtypes(include=['float64', 'int64']).corr()

# Maske oluştur (Üst üçgeni gizlemek için - daha temiz görünür)
import numpy as np # numpy importu burda gerekli
mask = np.triu(np.ones_like(corr, dtype=bool))

sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', mask=mask, linewidths=0.5, cbar_kws={"shrink": .8})
plt.title('4. Tüm Değişkenler Arası Korelasyon Matrisi', fontsize=20)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)

plt.tight_layout()
plt.savefig('analiz_cikti/4_Korelasyon_Matrisi.png', bbox_inches='tight')
plt.show()
print("-> Kaydedildi: analiz_cikti/4_Korelasyon_Matrisi.png")

print("\n--- TÜM ANALİZLER TAMAMLANDI ---")
print("Grafikler 'analiz_cikti' klasörüne kaydedildi.")