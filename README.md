# 🏗️ Deprem Risk Analiz ve Tahmin Sistemi

Bu çalışma, Dokuz Eylül Üniversitesi Yönetim Bilişim Sistemleri (YBS) kapsamında geliştirilen, makine öğrenmesi algoritmalarını kullanarak yapıların deprem risk seviyelerini sınıflandıran akademik bir analiz platformudur.

## 📊 Projenin Amacı
Proje, yapısal özellikleri (kat sayısı, yaş, malzeme vb.) verilen binaların deprem karşısındaki risk durumunu (Düşük, Orta, Yüksek) en yüksek doğrulukla tahmin etmeyi amaçlar.

## ⚙️ Veri İşleme Adımları (Data Pipeline)
Modelin başarısını artırmak için `sadecedeneme3.py` dosyasında aşağıdaki veri işleme adımları uygulanmıştır:

1.  **Veri Temizleme ve Hazırlık:** Eksik veriler kontrol edilmiş ve kategorik veriler modelin anlayabileceği sayısal formatlara dönüştürülmüştür.
2.  **Dengesiz Veri Yönetimi (SMOTE):** Veri setindeki risk sınıfları arasındaki sayısal dengesizliği (örneğin az sayıda "Yüksek Risk" verisi olması) gidermek için **SMOTE (Synthetic Minority Over-sampling Technique)** kullanılarak sentetik veriler üretilmiştir.
3.  **Ölçeklendirme (Standardization):** Farklı aralıklardaki verilerin (örn: bina yaşı vs. m²) birbiriyle uyumlu hale getirilmesi için **StandardScaler** uygulanmıştır.
4.  **Veri Ayrımı:** Veriler %80 eğitim ve %20 test seti olacak şekilde bölünerek modelin görmediği veriler üzerindeki performansı ölçülmüştür.

## 🤖 Kullanılan Modeller
Sistem içinde 10 farklı algoritma eğitilerek karşılaştırılmaktadır:
- XGBoost, Random Forest, Gradient Boosting
- Logistic Regression, KNN, Decision Tree
- MLP Classifier (Yapay Sinir Ağları), AdaBoost ve diğerleri.

## 🖥️ İnteraktif Dashboard
`dashboard.py` dosyası üzerinden erişilebilen arayüz şunları sunar:
- Modellerin Accuracy, F1-Score ve ROC-AUC karşılaştırmaları.
- **Feature Importance:** Risk tahmininde hangi kriterlerin (örn: kat sayısı) ne kadar etkili olduğunun görselleştirilmesi.
- Karışıklık Matrisi (Confusion Matrix) analizi.

## 🚀 Kurulum ve Kullanım

1.  **Gereksinimleri Yükleyin:**
    ```bash
    pip install streamlit pandas numpy scikit-learn seaborn plotly imbalanced-learn xgboost
    ```

2.  **Analizi Çalıştırın (Modelleri Eğitir):**
    ```bash
    python sadecedeneme3.py
    ```

3.  **Dashboard'u Başlatın:**
    ```bash
    streamlit run dashboard.py
    ```

## 📂 Dosya Yapısı
- `sadecedeneme3.py`: Veri işleme ve makine öğrenmesi eğitim süreci.
- `dashboard.py`: Analiz sonuçlarını görselleştiren Streamlit arayüzü.
- `01_Akademik_Analiz_Paketi/`: Modellerin performans grafiklerinin (ROC, PR Curve vb.) kayıt edildiği klasör.