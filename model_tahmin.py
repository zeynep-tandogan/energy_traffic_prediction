import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os

import xgboost as xgb

print("Yakıt/Enerji Tüketimi Tahmin Modeli Geliştirme")
print("=" * 50)

# --- 1. VERİ YÜKLEME VE HAZIRLAMA ---
try:
    df = pd.read_csv('archive/vanet_dataset.csv')
    print(f"Veri seti başarıyla yüklendi. Boyut: {df.shape}")
except FileNotFoundError:
    print("Hata: 'archive/vanet_dataset.csv' dosyası bulunamadı. Lütfen dosya yolunu kontrol edin.")
    exit()

# Veri setinin ilk birkaç satırını inceleyelim
print("\nVeri seti ilk 5 satır:")
print(df.head())

# ID ve gereksiz sütunları çıkar
df = df.drop(['Vehicle_ID', 'Next_Hop'], axis=1, errors='ignore')

# --- YENİ: Özellik Mühendisliği ---
print("\nÖzellik mühendisliği yapılıyor...")
df['kinetic_energy'] = 0.5 * df['Speed_m_s']**2
df['power_interaction'] = df['Speed_m_s'] * df['Acceleration_m_s2']
print("Yeni özellikler eklendi: 'kinetic_energy', 'power_interaction'")

# Hedef değişken
target_variable = 'Energy_Consumption'
y = df[target_variable]

# Bağımsız değişkenler
X = df.drop([target_variable], axis=1)

# Kategorik ve sayısal sütunları belirle
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
numerical_cols.extend(['kinetic_energy', 'power_interaction'])

print(f"\nKategorik özellikler: {categorical_cols}")
print(f"Sayısal özellikler: {numerical_cols}")
print(f"Hedef değişken: {target_variable}")

# --- 2. VERİ ÖN İŞLEME PİPELINE ---
# Sayısal ve kategorik özellikler için ayrı işlemler uygulanır
preprocessing = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ])

# --- 3. VERİ BÖLME (EĞİTİM/TEST) ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

print(f"\nEğitim seti boyutu: {X_train.shape}")
print(f"Test seti boyutu: {X_test.shape}")

# --- 4. MODEL SEÇİMİ VE DEĞERLENDİRME ---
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
        # Hiperparametre ayarı için GridSearchCV kullan
        grid_search = GridSearchCV(pipeline, param_grids[name], cv=5,
                                   scoring='r2', n_jobs=-1, verbose=1)
        grid_search.fit(X_train, y_train)
        best_pipeline = grid_search.best_estimator_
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

# --- 5. EN İYİ MODELİ BELİRLE ---
best_model_name = max(results, key=lambda k: results[k]['r2'])
best_model = results[best_model_name]['pipeline']
best_r2 = results[best_model_name]['r2']
best_rmse = results[best_model_name]['rmse']

print("\n" + "=" * 50)
print(f"En iyi model: {best_model_name}")
print(f"R² Score: {best_r2:.4f}")
print(f"RMSE: {best_rmse:.4f}")

# --- 6. HAVA DURUMU VE TRAFİK KOŞULLARININ ETKİSİNİ VİZUALİZE ETME ---
# Çıktı dizini kontrolü
if not os.path.exists('model_cikti'):
    os.makedirs('model_cikti')

# Hava Durumuna göre gerçek vs tahmin değerlerini görselleştir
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

# Trafik Yoğunluğuna göre gerçek vs tahmin değerlerini görselleştir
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

# --- 7. ÖZELLİK ÖNEMİ ANALİZİ (Random Forest için) ---
if 'Random Forest' in results:
    rf_model = results['Random Forest']['pipeline']
    rf_preprocessor = rf_model.named_steps['preprocessor']
    rf_regressor = rf_model.named_steps['model']
    
    # One-hot encoded feature names
    transformed_data = rf_preprocessor.transform(X_train)
    
    # Get feature names after transformation
    ohe_feature_names = []
    if hasattr(rf_preprocessor.named_transformers_['cat'], 'get_feature_names_out'):
        ohe_feature_names = rf_preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_cols)
    else:  # Older scikit-learn versions
        ohe_feature_names = [f"{col}_{val}" for col in categorical_cols for val in X_train[col].unique()]
    
    feature_names = numerical_cols + list(ohe_feature_names)
    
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

# --- 8. EN İYİ MODELİ KAYDET ---
joblib.dump(best_model, 'model_cikti/energy_prediction_model.pkl')

print("\nTüm analizler tamamlandı ve model kaydedildi!")
print("Grafikler 'model_cikti' klasörüne kaydedildi.")
print("Model dosyası: 'model_cikti/energy_prediction_model.pkl'")

# --- 9. MODEL KULLANIM ÖRNEĞİ ---
print("\nMODEL KULLANIM ÖRNEĞİ:")
print("-" * 20)
print("Örnek senaryo tahminleri:")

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
    
    # Önemli özellikleri göster
    print(f"\nSenaryo {i}:")
    print(f"  - Hız: {row['Speed_m_s']:.1f} m/s")
    print(f"  - İvme: {row['Acceleration_m_s2']:.2f} m/s²")
    print(f"  - Trafik Yoğunluğu: {row['Traffic_Density']:.2f}")
    print(f"  - Hava Durumu: {row['Weather']}")
    print(f"  - Yol Tipi: {row['Road_Type']}")
    print(f"  - Günün Saati: {row['Time_of_Day']}")
    print(f"  => Tahmini Enerji Tüketimi: {prediction:.4f} birim")

# --- 10. MODEL PERFORMANSINI İYİLEŞTİRME ÖNERİLERİ ---
if best_r2 < 0.5:  # Eğer model performansı düşükse
    print("\n" + "!" * 50)
    print("MODEL PERFORMANS UYARISI")
    print("!" * 50)
    print(f"Mevcut en iyi modelin R² skoru düşük: {best_r2:.4f}")
    
    if best_r2 < 0:
        print("\nNEGATİF R² SKORU: Bu, modelin basit bir ortalama tahminden daha kötü")
        print("performans gösterdiğini ifade eder.")
    
    print("\nİyileştirme Önerileri:")
    print("1. Özellik Mühendisliği:")
    print("   - Hız ve ivme arasında etkileşim terimi oluşturun (Speed_m_s * Acceleration_m_s2)")
    print("   - Enerji formülü ile ilişkili yeni özellikler oluşturun (ör. kinetik enerji: 0.5 * mass * speed²)")
    print("   - Kategorik değişkenlerden yeni özellikler türetin")
    
    print("\n2. Model İyileştirme:")
    print("   - XGBoost, LightGBM gibi daha güçlü modeller deneyin")
    print("   - Hiperparametre optimizasyonu yapın (GridSearchCV kullanarak)")
    
    print("\n3. Veri Kalitesi:")
    print("   - Aykırı değerleri tespit edip temizleyin")
    print("   - Veri kümesindeki gürültüyü azaltın")
    
    print("\n4. Özellik Seçimi:")
    print("   - Önemli özellikleri seçerek boyutsallığı azaltın")
    print("   - Özellikler arasındaki multicollinearity sorununu kontrol edin")