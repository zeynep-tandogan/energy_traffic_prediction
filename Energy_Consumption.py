import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os
import xgboost as xgb

print("=" * 70)
print("VANET VERİ SETİ - BİRLEŞİK KÜMELEME VE TAHMİN MODELİ")
print("=" * 70)

# Çıktı dizinlerini oluştur
if not os.path.exists('analiz_cikti'):
    os.makedirs('analiz_cikti')
if not os.path.exists('model_cikti'):
    os.makedirs('model_cikti')
# ============================================================================
# --- 1. VERİ YÜKLEME VE HAZIRLAMA ---
# ============================================================================

try:
    df = pd.read_csv('archive/vanet_dataset.csv')
    print(f"\nVeri seti başarıyla yüklendi. Boyut: {df.shape}")
except FileNotFoundError:
    print("Hata: 'archive/vanet_dataset.csv' dosyası bulunamadı. Lütfen dosya yolunu kontrol edin.")
    exit()

print("\nVeri seti ilk 5 satır:")
print(df.head())

# ID ve gereksiz sütunları çıkar
# model_gelistirme: df_processed = df.drop(['Vehicle_ID', 'Next_Hop'], axis=1)
# model_tahmin: df = df.drop(['Vehicle_ID', 'Next_Hop'], axis=1, errors='ignore')
df_clean = df.drop(['Vehicle_ID', 'Next_Hop'], axis=1, errors='ignore')

# ============================================================================
# --- 2. ÖZELLİK MÜHENDİSLİĞİ ---
# ============================================================================

# Sadece model_tahmin'de vardı,
print("\nÖzellik mühendisliği yapılıyor...")
df_clean['kinetic_energy'] = 0.5 * df_clean['Speed_m_s']**2
df_clean['power_interaction'] = df_clean['Speed_m_s'] * df_clean['Acceleration_m_s2']
print("Yeni özellikler eklendi: 'kinetic_energy', 'power_interaction'")

# ============================================================================
# --- BÖLÜM 1: KÜMELEME ANALİZİ (K-MEANS) ---
# ============================================================================

print("\n" + "=" * 70)
print("BÖLÜM 1: KÜMELEME ANALİZİ (K-MEANS)")
print("=" * 70)

# Kategorik sütunları belirle
categorical_cols = ['Road_Type', 'Time_of_Day', 'Weather']

# Kümeleme için kategorik verileri sayısal verilere dönüştür (One-Hot Encoding)
# model_gelistirme: pd.get_dummies() ile one-hot encoding
# model_tahmin: Pipeline içinde OneHotEncoder kullanılıyor
# Kümeleme için get_dummies kullanılıyor
df_clustering = pd.get_dummies(df_clean, columns=categorical_cols, drop_first=True)

# Sadece sayısal sütunları seç
df_numeric = df_clustering.select_dtypes(include=['number'])

# Eksik verileri (varsa) sütun ortalaması ile doldur
df_numeric.fillna(df_numeric.mean(), inplace=True)

# Verileri standartlaştır (kümeleme için)
# model_gelistirme: scaler = StandardScaler()
# model_tahmin: StandardScaler() pipeline içinde kullanılıyor
# Kümeleme için ayrı scaler
scaler_clustering = StandardScaler()
scaled_features_clustering = scaler_clustering.fit_transform(df_numeric)

# --- 2.1. BOYUT İNDİRGEME (PCA) ---
# PCA uygulayarak 2 ana bileşene indirge
# AMAÇ: Çok boyutlu veriyi 2D görselleştirme için boyut küçültme
# Varyansı koruyarak en önemli bileşenleri seçer
print("\nPCA ile boyut indirgeme yapılıyor (görselleştirme için)...")
pca = PCA(n_components=2)
pca_components = pca.fit_transform(scaled_features_clustering)

# --- 2.2. OPTİMUM KÜME SAYISINI BULMA (ELBOW METODU) ---
print("\nElbow metodu ile optimum küme sayısı belirleniyor...")
wcss = []
k_range = range(1, 11)
for i in k_range:
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(scaled_features_clustering)
    wcss.append(kmeans.inertia_)
# düşük wcss lazım
# Elbow grafiğini çiz
plt.figure(figsize=(10, 6))
plt.plot(k_range, wcss, marker='o', linestyle='--')
plt.title('K-Means için Elbow Metodu')
plt.xlabel('Küme Sayısı (k)')
plt.ylabel('WCSS (Within-Cluster Sum of Square)')
plt.grid(True)
elbow_plot_path = 'analiz_cikti/elbow_method.png'
plt.savefig(elbow_plot_path)
plt.close()

print(f"Optimum küme sayısını belirlemek için '{elbow_plot_path}' dosyası oluşturuldu.")

# Optimum k değeri
# model_gelistirme: OPTIMAL_K = 2 (güncellenmiş değer)
# Grafikteki "dirsek" noktasına göre ayarlanabilir
OPTIMAL_K = 2
print(f"Küme sayısı (k) olarak {OPTIMAL_K} seçildi.")

# --- 2.3. K-MEANS KÜMELEME ---
print(f"\n{OPTIMAL_K}-Means kümeleme uygulanıyor...")
kmeans_final = KMeans(n_clusters=OPTIMAL_K, init='k-means++', random_state=42, n_init=10)
clusters = kmeans_final.fit_predict(scaled_features_clustering)

# PCA sonuçlarına küme etiketlerini ekle
pca_df = pd.DataFrame(data=pca_components, columns=['PCA1', 'PCA2'])
pca_df['Cluster'] = clusters

# --- 2.4. KÜMELEME GÖRSELLEŞTİRME ---
plt.figure(figsize=(12, 8))
sns.scatterplot(x='PCA1', y='PCA2', hue='Cluster', data=pca_df, palette='viridis', s=100, alpha=0.7)
plt.title(f'PCA ile İndirgenmiş Verilerin {OPTIMAL_K}-Means Kümelemesi')
plt.xlabel('Ana Bileşen 1 (PCA1)')
plt.ylabel('Ana Bileşen 2 (PCA2)')
plt.legend(title='Küme')
plt.grid(True)
cluster_plot_path = 'analiz_cikti/kmeans_clusters.png'
plt.savefig(cluster_plot_path)
plt.close()

print(f"Kümeleme sonuçları '{cluster_plot_path}' dosyasına kaydedildi.")
print("\nKümeleme analizi tamamlandı.")

# ============================================================================
# --- BÖLÜM 2: ENERJİ TÜKETİMİ TAHMİN MODELİ ---
# ============================================================================

print("\n" + "=" * 70)
print("BÖLÜM 2: ENERJİ TÜKETİMİ TAHMİN MODELİ")
print("=" * 70)

# Hedef değişken
target_variable = 'Energy_Consumption'
y = df_clean[target_variable]

# Bağımsız değişkenler
X = df_clean.drop([target_variable], axis=1)

# Kategorik ve sayısal sütunları belirle (tahmin modeli için)
categorical_cols_model = X.select_dtypes(include=['object']).columns.tolist()
numerical_cols_model = X.select_dtypes(include=['number']).columns.tolist()

print(f"\nKategorik özellikler: {categorical_cols_model}")
print(f"Sayısal özellikler: {numerical_cols_model}")
print(f"Hedef değişken: {target_variable}")

# --- 3.1. VERİ ÖN İŞLEME PİPELINE ---
# model_gelistirme: get_dummies + StandardScaler (bir seferde)
# model_tahmin: Pipeline içinde StandardScaler + OneHotEncoder (adım adım)
# Pipeline yaklaşımı daha profesyonel ve yeniden kullanılabilir
preprocessing = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols_model),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols_model)
    ])

# --- 3.2. VERİ BÖLME (EĞİTİM/TEST) ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

print(f"\nEğitim seti boyutu: {X_train.shape}")
print(f"Test seti boyutu: {X_test.shape}")

# ============================================================================
# --- 4. MODEL SEÇİMİ VE DEĞERLENDİRME ---
# ============================================================================

# Karşılaştırma için farklı regresyon modelleri
models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(random_state=42),
    'XGBoost': xgb.XGBRegressor(random_state=42)
}

# Hiperparametreler için arama uzayı
param_grids = {
    'Random Forest': {
        'model__n_estimators': [100, 200],
        'model__max_depth': [10, 20, None],
        'model__min_samples_split': [2, 5]
    },
    'Gradient Boosting': {
        'model__n_estimators': [100, 200],
        'model__learning_rate': [0.05, 0.1],
        'model__max_depth': [3, 5]
    },
    'XGBoost': {
        'model__n_estimators': [100, 200],
        'model__learning_rate': [0.05, 0.1],
        'model__max_depth': [3, 5]
    }
}

# Sonuçları saklamak için
results = {}

print("\nModel Eğitimi ve Değerlendirmesi:")
print("-" * 30)

for name, model in models.items():
    print(f"\nModel: {name} eğitiliyor...")

    # Model pipeline oluştur
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessing),
        ('model', model)
    ])

    if name in param_grids:
        #GridSearchCV = Grid Search Cross Validation,en iyi parametrelerini bulmak için
        # Hiperparametre ayarı için GridSearchCV kullan
        grid_search = GridSearchCV(pipeline, param_grids[name], cv=5,
                                   scoring='r2', n_jobs=-1, verbose=1) #n_jobs=-1 ile tüm çekirdekler kullanılır
        grid_search.fit(X_train, y_train) # kombinasyonları egitir
        best_pipeline = grid_search.best_estimator_ # en iyi modeli alır
        print(f"  - En iyi parametreler: {grid_search.best_params_}")
    else:
        # Basit modeller için doğrudan fit et
        pipeline.fit(X_train, y_train)
        best_pipeline = pipeline

    # Tahminler yap
    y_pred = best_pipeline.predict(X_test)

    # Metrikleri hesapla
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    # Sonuçları sakla
    results[name] = {
        'rmse': rmse,
        'r2': r2,
        'pipeline': best_pipeline
    }

    print(f"  - RMSE: {rmse:.4f}")
    print(f"  - R² Score: {r2:.4f}")

# --- 4.1. EN İYİ MODELİ BELİRLE ---
best_model_name = max(results, key=lambda k: results[k]['r2'])
best_model = results[best_model_name]['pipeline']
best_r2 = results[best_model_name]['r2']
best_rmse = results[best_model_name]['rmse']

print("\n" + "=" * 50)
print(f"En iyi model: {best_model_name}")
print(f"R² Score: {best_r2:.4f}")
print(f"RMSE: {best_rmse:.4f}")

# ============================================================================
# --- 5. GÖRSELLEŞTİRMELER ---
# ============================================================================

# --- 5.1. HAVA DURUMUNA GÖRE TAHMİNLER ---
plt.figure(figsize=(12, 8))
weather_groups = X_test.groupby('Weather')

colors = {'Sunny': 'yellow', 'Rainy': 'blue', 'Cloudy': 'gray', 'Foggy': 'lightgray', 'Snow': 'white'}
markers = {'Sunny': 'o', 'Rainy': 's', 'Cloudy': '^', 'Foggy': 'P', 'Snow': '*'}

for weather, group in weather_groups:
    if weather in X_test['Weather'].values:
        indices = group.index
        plt.scatter(y_test[indices], best_model.predict(X_test.loc[indices]), 
                   alpha=0.6, label=weather, 
                   c=colors.get(weather, 'black'),
                   marker=markers.get(weather, 'o'))

plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.xlabel('Gerçek Enerji Tüketimi')
plt.ylabel('Tahmin Edilen Enerji Tüketimi')
plt.title('Hava Durumuna Göre Enerji Tüketimi Tahminleri')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('model_cikti/weather_predictions.png')
plt.close()

# --- 5.2. TRAFİK YOĞUNLUĞUNA GÖRE TAHMİNLER ---
plt.figure(figsize=(12, 8))
sns.scatterplot(x=y_test, y=best_model.predict(X_test), 
               hue=X_test['Traffic_Density'], palette='viridis',
               alpha=0.7, s=80)
               
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.xlabel('Gerçek Enerji Tüketimi')
plt.ylabel('Tahmin Edilen Enerji Tüketimi')
plt.title('Trafik Yoğunluğuna Göre Enerji Tüketimi Tahminleri')
plt.grid(True, alpha=0.3)
plt.savefig('model_cikti/traffic_predictions.png')
plt.close()

# ============================================================================
# --- 6. ÖZELLİK ÖNEMİ ANALİZİ (Random Forest için) ---
# ============================================================================

if 'Random Forest' in results:
    rf_model = results['Random Forest']['pipeline']
    rf_preprocessor = rf_model.named_steps['preprocessor']
    rf_regressor = rf_model.named_steps['model']
    
    # One-hot encoded feature names
    transformed_data = rf_preprocessor.transform(X_train)
    
    # Get feature names after transformation
    ohe_feature_names = []
    if hasattr(rf_preprocessor.named_transformers_['cat'], 'get_feature_names_out'):
        ohe_feature_names = rf_preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_cols_model)
    else:  # Older scikit-learn versions
        ohe_feature_names = [f"{col}_{val}" for col in categorical_cols_model for val in X_train[col].unique()]
    
    feature_names = numerical_cols_model + list(ohe_feature_names)
    
    # Feature importances
    feature_importances = rf_regressor.feature_importances_
    
    # Plot top 15 features
    plt.figure(figsize=(12, 10))
    sorted_idx = np.argsort(feature_importances)[::-1][:15]  # Top 15
    
    plt.barh(range(len(sorted_idx)), feature_importances[sorted_idx])
    plt.yticks(range(len(sorted_idx)), [feature_names[i] if i < len(feature_names) else f"Feature {i}" for i in sorted_idx])
    plt.xlabel('Özellik Önemi')
    plt.title('En Önemli 15 Özellik (Random Forest)')
    plt.tight_layout()
    plt.savefig('model_cikti/feature_importance.png')
    plt.close()

# ============================================================================
# --- 7. MODEL KAYDETME ---
# ============================================================================

joblib.dump(best_model, 'model_cikti/energy_prediction_model.pkl')

print("\n" + "=" * 70)
print("TÜM ANALİZLER TAMAMLANDI!")
print("=" * 70)
print("\nÇıktı Dosyaları:")
print("  Kümeleme Grafikleri:")
print(f"    - {elbow_plot_path}")
print(f"    - {cluster_plot_path}")
print("  Tahmin Modeli Grafikleri:")
print("    - model_cikti/weather_predictions.png")
print("    - model_cikti/traffic_predictions.png")
print("    - model_cikti/feature_importance.png")
print("  Kayıtlı Model:")
print("    - model_cikti/energy_prediction_model.pkl")

# ============================================================================
# --- 8. MODEL KULLANIM ÖRNEĞİ ---
# ============================================================================

print("\n" + "=" * 70)
print("MODEL KULLANIM ÖRNEĞİ")
print("=" * 70)

# Test setinden örnek al
sample_data = X_test.iloc[:3].copy()
print("\nTest setinden alınan örnek veriler:")
print(sample_data[['Speed_m_s', 'Acceleration_m_s2', 'Traffic_Density', 'Weather', 'Road_Type']].head())

# Her örnek için tahmin yap
print("\nÖrnek tahminler:")
for i, (idx, row) in enumerate(sample_data.iterrows(), 1):
    # Tüm verileri içeren DataFrame
    example_df = pd.DataFrame([row])
    
    # Tahmin yap
    prediction = best_model.predict(example_df)[0]
    actual_value = y_test[idx]
    
    # Önemli özellikleri göster
    print(f"\nSenaryo {i}:")
    print(f"  - Hız: {row['Speed_m_s']:.1f} m/s")
    print(f"  - İvme: {row['Acceleration_m_s2']:.2f} m/s²")
    print(f"  - Trafik Yoğunluğu: {row['Traffic_Density']:.2f}")
    print(f"  - Hava Durumu: {row['Weather']}")
    print(f"  - Yol Tipi: {row['Road_Type']}")
    print(f"  - Günün Saati: {row['Time_of_Day']}")
    print(f"  => Tahmini Enerji Tüketimi: {prediction:.4f} birim")
    print(f"  => Gerçek Enerji Tüketimi: {actual_value:.4f} birim")
    print(f"  => Hata: {abs(prediction - actual_value):.4f} birim")

# ============================================================================
# --- 9. PERFORMANS DEĞERLENDİRME VE ÖNERİLER ---
# ============================================================================

print("\n" + "=" * 70)
print("PERFORMANS DEĞERLENDİRME")
print("=" * 70)

print("\nKümeleme Analizi:")
print(f"  - Küme Sayısı: {OPTIMAL_K}")
print(f"  - PCA Varyans Açıklama Oranı: {sum(pca.explained_variance_ratio_):.4f}")
print(f"  - PCA Bileşen 1 Varyansı: {pca.explained_variance_ratio_[0]:.4f}")
print(f"  - PCA Bileşen 2 Varyansı: {pca.explained_variance_ratio_[1]:.4f}")
print(f"\n  Her kümedeki veri sayısı:")
for cluster_id in range(OPTIMAL_K):
    count = sum(clusters == cluster_id)
    percentage = (count / len(clusters)) * 100
    print(f"    Küme {cluster_id}: {count} veri noktası ({percentage:.1f}%)")

print(f"\nTahmin Modeli:")
print(f"  - En iyi model: {best_model_name}")
print(f"  - R² Score: {best_r2:.4f}")
print(f"  - RMSE: {best_rmse:.4f}")

# Tüm modellerin performans karşılaştırması
print("\n  Tüm Modellerin Performans Karşılaştırması:")
for name in sorted(results.keys(), key=lambda k: results[k]['r2'], reverse=True):
    print(f"    {name:20s}: R²={results[name]['r2']:.4f}, RMSE={results[name]['rmse']:.4f}")

# Model performans uyarısı
if best_r2 < 0.5:
    print("\n" + "!" * 70)
    print("MODEL PERFORMANS UYARISI")
    print("!" * 70)
    print(f"Mevcut en iyi modelin R² skoru düşük: {best_r2:.4f}")
    
    if best_r2 < 0:
        print("\nNEGATİF R² SKORU: Model basit ortalama tahminden daha kötü performans gösteriyor.")
    
    print("\nİyileştirme Önerileri:")
    print("1. Özellik Mühendisliği:")
    print("   - ✓ Kinetik enerji özelliği eklendi (0.5 * speed²)")
    print("   - ✓ Güç etkileşimi özelliği eklendi (speed * acceleration)")
    print("   - Polinomial özellikler eklenebilir")
    print("   - Kümeleme etiketlerini tahmin modeline özellik olarak ekleyin")
    
    print("\n2. Model İyileştirme:")
    print("   - Daha geniş hiperparametre arama uzayı kullanın")
    print("   - Ensemble yöntemler deneyin (Stacking, Voting)")
    print("   - Deep Learning modelleri (Neural Networks) deneyin")
    print("   - Feature engineering sonrası yeni özellikler ekleyin")
    
    print("\n3. Veri Kalitesi:")
    print("   - Aykırı değerleri tespit edip temizleyin")
    print("   - Veri dengesizliğini kontrol edin")
    print("   - Daha fazla veri toplayın veya veri augmentasyonu yapın")
    
    print("\n4. Özellik Seçimi:")
    print("   - Önemli özellikleri seçerek boyutsallığı azaltın")
    print("   - Özellikler arasındaki multicollinearity sorununu kontrol edin")
    print("   - Recursive Feature Elimination (RFE) kullanın")

print("\n" + "=" * 70)
print("ANALİZ TAMAMLANDI - BAŞARIYLA SONUÇLANDI!")
print("=" * 70)
