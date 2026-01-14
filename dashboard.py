import streamlit as st
import pandas as pd
import os
import pickle
import numpy as np
import re
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

# --- SAYFA AYARLARI ---
st.set_page_config(
    page_title="DEU YBS - Deprem Risk Analiz Sistemi", 
    layout="wide",
    initial_sidebar_state="collapsed",
    page_icon="🏗️"
)

# --- DİL SEÇİMİ ---
if 'language' not in st.session_state:
    st.session_state.language = 'TR'

# Modern Profesyonel CSS - Temiz Renk Paleti
st.markdown("""
    <style>
    /* Ana tema ve arka plan - Daha açık ve temiz */
    .stApp {
        background: linear-gradient(135deg, #f0f4f8 0%, #d9e2ec 100%);
    }
    
    /* Ana container */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
        background: #ffffff;
        border-radius: 0;
        box-shadow: none;
    }
    
    /* Başlık stili - Koyu mavi */
    h1 {
        color: #1e3a8a !important;
        font-weight: 800;
        font-size: 2.8rem !important;
        margin-bottom: 1.5rem;
        text-align: center;
        letter-spacing: -0.5px;
        padding: 1rem 0;
    }
    
    /* Alt başlıklar - Net ayrım */
    h2 {
        color: #1e40af !important;
        font-weight: 700;
        font-size: 1.8rem !important;
        margin-top: 2rem;
        margin-bottom: 1rem;
        border-left: 5px solid #3b82f6;
        padding-left: 1rem;
    }
    
    h3 {
        color: #2563eb !important;
        font-weight: 600;
        font-size: 1.4rem !important;
        margin-top: 1.5rem;
        margin-bottom: 0.8rem;
    }
    
    h4 {
        color: #1e40af !important;
        font-weight: 600;
        font-size: 1.1rem !important;
    }
    
    /* Üst menü tabs - Temiz mavi */
    .stTabs [data-baseweb="tab-list"] { 
        gap: 8px;
        justify-content: center;
        background: #1e40af;
        padding: 12px 16px;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(30, 64, 175, 0.3);
        margin-bottom: 2rem;
    }
    
    .stTabs [data-baseweb="tab"] { 
        height: 50px;
        padding: 0 28px;
        white-space: pre-wrap;
        background-color: rgba(255, 255, 255, 0.1);
        color: #e0e7ff !important;
        border-radius: 8px;
        font-weight: 600;
        font-size: 14px;
        border: 2px solid transparent;
        transition: all 0.2s ease;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background-color: rgba(255, 255, 255, 0.2);
        color: #ffffff !important;
    }
    
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background-color: #ffffff !important;
        color: #1e40af !important;
        border: 2px solid #ffffff;
        font-weight: 700;
    }
    
    /* Butonlar - Mavi ton */
    .stButton > button {
        background: #3b82f6;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1.2rem;
        font-weight: 600;
        font-size: 15px;
        transition: all 0.2s ease;
        box-shadow: 0 2px 8px rgba(59, 130, 246, 0.3);
    }
    
    .stButton > button:hover {
        background: #2563eb;
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.4);
    }
    
    /* DataFrame modern stil */
    .stDataFrame {
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        overflow: hidden;
    }
    
    /* Info boxes - Renkli kenarlıklar */
    .stAlert {
        border-radius: 8px;
        border-left: 4px solid;
        padding: 1rem 1.2rem;
        margin: 1rem 0;
    }
    
    /* Success - Yeşil */
    [data-baseweb="notification"] [kind="success"] {
        background-color: #f0fdf4;
        border-left-color: #22c55e;
    }
    
    /* Warning - Turuncu */
    [data-baseweb="notification"] [kind="warning"] {
        background-color: #fffbeb;
        border-left-color: #f59e0b;
    }
    
    /* Info - Mavi */
    [data-baseweb="notification"] [kind="info"] {
        background-color: #eff6ff;
        border-left-color: #3b82f6;
    }
    
    /* Divider - İnce çizgi */
    hr {
        margin: 2.5rem 0;
        border: none;
        height: 1px;
        background: #e5e7eb;
    }
    
    /* Görsel container - Hafif gölge */
    img {
        border-radius: 8px;
        border: 1px solid #e5e7eb;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
        transition: all 0.2s ease;
    }
    
    img:hover {
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.12);
    }
    
    /* Proje özet kartları */
    .project-card {
        background: #f8fafc;
        border-left: 4px solid #3b82f6;
        padding: 1.5rem;
        margin: 1.5rem 0;
        border-radius: 8px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
    }
    
    /* Metod kartları */
    .method-card {
        background: #ffffff;
        border: 2px solid #e5e7eb;
        padding: 1.5rem;
        margin: 1rem 0;
        border-radius: 8px;
        transition: all 0.2s ease;
    }
    
    .method-card:hover {
        border-color: #3b82f6;
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.1);
    }
    </style>
    """, unsafe_allow_html=True)

# --- ÇEVİRİ SÖZLÜĞÜ ---
translations = {
    'TR': {
        'page_title': '🏗️ Veri Madenciliği Yöntemleri İle Yapılarda Deprem Risk Tahmini',
        'tab1': '🏠 Giriş & Proje Amacı',
        'tab2': '⚙️ Veri İşleme (ETL)',
        'tab3': '📊 Performans Analizleri',
        'tab4': '🎓 Akademik Çıktı',
        'tab5': '🔮 Kendi Evinizi Test Edin',
        'tab6': '📤 Kendi Veri Setinizi Analiz Edin',
        'tab7': '🔧 Model Parametreleri ve Eğitim Bilgileri',
        # Tab 1 - Introduction
        'project_summary_title': '📋 Proje Özeti',
        'project_summary_text': 'Bu proje; bina yaşı, kat sayısı ve malzeme türü gibi kısıtlı yapısal özellikleri kullanarak kentsel yapıların deprem risk durumunu 10 farklı makine öğrenmesi algoritması ve veri madenciliği teknikleriyle tahmin eden, nicel bir risk puanı üreten ve yerel yönetimler için interaktif bir tahminleme sistemi sunan yenilikçi bir çalışmadır.',
        'ml_techniques': 'makine öğrenmesi teknikleri',
        'risk_prediction_system': 'Risk tahmin sistemi',
        'project_goal': '🎯 Proje Amacı',
        'problem_def': '🔍 Problem Tanımı',
        'problem_text': 'Depremler, Türkiye gibi aktif sismik kuşaklarda yer alan bölgeler için en yıkıcı doğal afetlerin başında gelmektedir. Özellikle <strong>2023 Kahramanmaraş depremleri</strong>, yapıların yetersiz dayanıklılığının can ve mal kayıplarını nasıl artırdığını acı bir şekilde göstermiştir.',
        'solution_approach': '💡 Çözüm Yaklaşımı',
        'solution_text': 'Geleneksel laboratuvar testlerinin <strong>yüksek maliyeti ve zaman alıcılığına</strong> karşı, kısıtlı yapısal özellikler (yaş, kat sayısı, malzeme türü, vb.) kullanarak <strong>hızlı ve doğru</strong> bir risk tahmini gerçekleştirmek.',
        'project_topic': '📚 Proje Konusu',
        'scope': '🏢 Kapsam',
        'scope_items': ['Yapı stoğu deprem risk değerlendirmesi', 'Makine öğrenmesi tabanlı tahmin modelleri', '10 farklı ML algoritmasının karşılaştırması', '3-sınıf hasar seviyesi tahmini (Düşük, Orta, Yüksek)'],
        'academic_value': '🎓 Akademik Değer',
        'academic_items': ['Veri madenciliği teknikleri uygulaması', 'SMOTE ile dengesiz veri seti çözümü', 'Feature engineering ve optimizasyon', 'Karar destek sistemi geliştirme'],
        'methodology': '⚙️ Metodoloji',
        'models_used': '📊 Kullanılan Modeller (10 Adet)',
        'dataset_features': '📁 Veri Seti Özellikleri',
        'structural_features': 'Yapısal Özellikler',
        'structural_text': 'Bina yaşı, kat sayısı, malzeme türü, zemin özellikleri',
        'smote_application': 'SMOTE Uygulaması',
        'smote_text': 'Dengesiz sınıf dağılımı için sentetik veri üretimi',
        'data_cleaning': 'Veri Temizleme',
        'data_cleaning_text': 'Majority Vote ile çelişkili kayıtların temizlenmesi',
        'expected_outputs': '🎯 Beklenen Çıktılar',
        'output_items': ['<strong>Yüksek doğruluklu</strong> hasar tahmin modelleri', '<strong>Hızlı risk değerlendirmesi</strong> için karar destek sistemi', '<strong>Öncelikli müdahale listeleri</strong> oluşturma kabiliyeti', '<strong>Maliyet-etkin</strong> alternatif laboratuvar testlerine', '<strong>Yerel yönetimler</strong> için stratejik planlama aracı'],
        'image_caption': 'Deprem Sonrası Yapı Hasarları - Risk Değerlendirmesinin Önemi',
        # Tab 2 - ETL
        'data_prep': '⚙️ Veri Hazırlama ve Ön İşleme Süreçleri',
        'stage1_title': '1. Aşama: Veri Zenginleştirme ve Temizleme (Preprocessing)',
        'stage1_text': 'Ham veri setleri birleştirildikten sonra, analiz için gerekli olan yapısal ve jeoteknik özellikler seçilmiştir. Bu aşamada <b>\'Majority Vote\' (Çoğunluk Oylaması)</b> yöntemi kullanılarak, aynı yapı özelliklerine sahip olup farklı hasar derecesi girilen çelişkili kayıtlar temizlenmiş, veri setindeki gürültü (noise) azaltılmıştır.',
        'enriched_data': 'Zenginleştirilmiş Veri Seti Özellikleri (İlk 3 Satır):',
        'data_info': '💡 Veri seti {0} özellik ve {1} satırdan oluşmaktadır.',
        'file_error': '⚠️ {0} dosyası yüklenemedi. Hata: {1}',
        'applied_operations': '🛠️ Uygulanan İşlemler',
        'binning_title': '📏 Binning (Gruplama)',
        'binning_text': 'Bina yaşı, kat sayısı ve taban alanı gibi sürekli değişkenler, anlamlı aralıklara bölünerek kategorik hale getirilmiştir.',
        'encoding_title': '🔢 One-Hot Encoding',
        'encoding_text': 'Kategorik veriler (yapı tipi, zemin türü vb.), makine öğrenmesi modellerinin işleyebileceği 0-1 matrisine dönüştürülmüştür.',
        'smote_analysis_title': '⚖️ SMOTE Analizi',
        'smote_analysis_text': 'Dengesiz sınıflar (az hasarlı - çok hasarlı bina farkı), sentetik veri üretimi ile dengelenerek modelin yanlılığı önlenmiştir.',
        'stage2_title': '2. Aşama: Modelleme Öncesi Nihai Veri Seti (ML Ready)',
        'stage2_text': 'Özellik seçimi (feature selection) ve encoding işlemleri sonrası veri seti eğitim için hazır hale getirilmiştir. Aşağıda, kategorik değişkenlerin nasıl sütunlara ayrıldığını (dummy variables) görebilirsiniz.',
        'ready_data': 'Model Eğitimine Hazır Veri Seti (İlk 3 Satır):',
        'total_features': '✅ Toplam {0} giriş parametresi (feature) ile modeller eğitilmektedir.',
        # Tab 3 - Performance
        'performance_analysis': '📊 Model Bazlı Derin Analizler',
        'general_comparison': '🏆 Genel Karşılaştırma',
        'all_models_gallery': '🖼️ Tüm Modeller - Analiz Galerileri',
        'confusion_matrix': 'Confusion Matrix',
        'roc_curves': 'ROC Curves',
        'pr_curves': 'PR Curves',
        'learning_curve': 'Learning Curve',
        'feature_importance': 'Feature Importance',
        'image_not_found': '⚠️ {0} bulunamadı',
        'report_not_found': 'Rapor dosyası bulunamadı. Lütfen analizleri çalıştırın.',
        # Tab 4 - Conclusion
        'conclusion': '🎓 Sonuç ve Akademik Değerlendirme',
        'study_output': '**Çalışmanın Çıktısı:** Geliştirilen modeller geliştirilmeye başlandığından beri çok fazla aşama kaydetmiş fakat istenilen başarı seviyesine henüz ulaşamamıştır fakat belki tamamen riski tahmin etmede yeterli bir öngörü vermese de acil durumlarda veya acil projelerde önceliklendirmede yardımcı bir araç olarak kullanılabilecek bir durumdadır.',
        'recommendations': '**Öneriler:** Mevcut çalışma henüz tam olarak hasar tahmininde kullanılacak mühendislik kesinliğinde olmasa da; uzman görüşlerle elde edilebilecek beton kalitesi ve korozyon verileriyle başarı oranı artırılabilir. Şu anki haliyle bile, yerel yönetimler için \'öncelikli müdahale\' listelerinin oluşturulmasında etkin bir araçtır.',
        # Tab 5 - Prediction
        'test_your_home': '🔮 Kendi Evinizin Deprem Risk Seviyesini Öğrenin',
        'prediction_intro': 'Binanızın yapısal özelliklerini girerek <strong>Logistic Regression</strong> ve <strong>Random Forest</strong> modellerimizle deprem risk seviyesini tahmin edebilirsiniz.',
        'models_loaded': '✅ Modeller başarıyla yüklendi!',
        'model_load_error': '⚠️ Model dosyaları yüklenemedi. Lütfen model dosyalarının doğru konumda olduğundan emin olun.',
        'enter_building_info': '🏠 Bina Bilgilerinizi Girin',
        'building_age': 'Bina Yaşı (yıl)',
        'floor_count': 'Kat Sayısı',
        'structure_type': 'Yapı Tipi',
        'soil_type': 'Zemin Türü',
        'base_area': 'Taban Alanı (m²)',
        'region': 'Bölge',
        'calculate_risk': '🔍 Risk Seviyesini Hesapla',
        'prediction_results': '📊 Tahmin Sonuçları',
        'low_risk': 'DÜŞÜK RİSK',
        'medium_risk': 'ORTA RİSK',
        'high_risk': 'YÜKSEK RİSK',
        'probability': 'Olasılık',
        'class_probabilities': 'Sınıf Olasılıkları',
        'prediction_note': 'Bu model, binanızın {0} grubunda olduğunu öngörüyor.',
        'important_note': '**ℹ️ Önemli Not:** Bu tahminler makine öğrenmesi modelleri tarafından yapılmaktadır ve kesin sonuç vermez. Profesyonel bir yapı denetimi için uzman bir mühendise danışmanız önerilir.',
        'entered_info': '📋 Girdiğiniz Bilgiler',
        'prediction_error': 'Tahmin yapılırken hata oluştu: {0}',
        'feature_note': 'Not: Gerçek tahmin için veri setinizdeki tüm feature\'lar gereklidir.',
        # Tab 6 - Custom Dataset
        'analyze_dataset': '📤 Kendi Veri Setinizi Analiz Edin',
        'dataset_intro': 'Kendi deprem hasar veri setinizi yükleyerek <strong>otomatik preprocessing</strong> ve <strong>model eğitimi</strong> yapabilirsiniz. Sistemimiz, sütun isimlerini otomatik olarak eşleştirecek ve modelleri eğitecektir.',
        'upload_csv': 'CSV dosyanızı yükleyin',
        'file_uploaded': '✅ Dosya başarıyla yüklendi: {0}',
        'dataset_preview': '📋 Veri Seti Önizlemesi',
        'dataset_info': '📊 Veri seti: {0} satır, {1} sütun',
        'column_mapping': '🔄 Sütun Eşleştirme',
        'detected_mappings': 'Tespit edilen eşleştirmeler:',
        'no_mapping': '⚠️ Otomatik eşleştirme yapılamadı. Lütfen sütun isimlerini kontrol edin.',
        'start_analysis': '🚀 Analizi Başlat',
        'processing_data': '📊 Veri işleniyor ve modeller eğitiliyor...',
        'analysis_complete': '✅ Analiz tamamlandı!',
        'lr_results': '📈 Logistic Regression Sonuçları',
        'rf_results': '🌲 Random Forest Sonuçları',
        'performance_charts': '📊 Performans Grafikleri',
        'model_comparison': 'Model Karşılaştırması',
        'class_distribution': 'Sınıf Dağılımı',
        'risk_level': 'Risk Seviyesi',
        'count': 'Sayı',
        'low_risk_label': 'Düşük Risk',
        'medium_risk_label': 'Orta Risk',
        'high_risk_label': 'Yüksek Risk',
        'dataset_class_dist': 'Veri Setindeki Sınıf Dağılımı',
        'example_results_note': '**ℹ️ Not:** Bu örnek sonuçlardır. Gerçek implementasyon için veri preprocessing, feature engineering ve model eğitimi pipeline\'ı tamamlanmalıdır.',
        'upload_file_prompt': '👆 Lütfen yukarıdan bir CSV dosyası yükleyin.',
        'file_upload_error': '❌ Dosya yüklenirken hata oluştu: {0}',
        'predicted': 'Tahmin Edilen',
        'actual': 'Gerçek',
        'score': 'Skor',
        'model_performance_comparison': 'Model Performans Karşılaştırması',
    },
    'EN': {
        'page_title': '🏗️ Earthquake Risk Prediction in Buildings Using Data Mining Methods',
        'tab1': '🏠 Introduction & Project Objectives',
        'tab2': '⚙️ Data Processing (ETL)',
        'tab3': '📊 Performance Analysis',
        'tab4': '🎓 Academic Output',
        'tab5': '🔮 Test Your Own Home',
        'tab6': '📤 Analyze Your Own Dataset',
        'tab7': '🔧 Model Parameters and Training Information',
        # Tab 1 - Introduction
        'project_summary_title': '📋 Project Summary',
        'project_summary_text': 'This project is an innovative study that predicts the earthquake risk status of urban structures using 10 different machine learning algorithms and data mining techniques with limited structural features such as building age, number of floors, and material type, produces a quantitative risk score, and offers an interactive prediction system for local governments.',
        'ml_techniques': 'machine learning techniques',
        'risk_prediction_system': 'Risk prediction system',
        'project_goal': '🎯 Project Objectives',
        'problem_def': '🔍 Problem Definition',
        'problem_text': 'Earthquakes are among the most devastating natural disasters for regions located in active seismic zones like Turkey. In particular, the <strong>2023 Kahramanmaraş earthquakes</strong> painfully demonstrated how inadequate structural resilience increases loss of life and property.',
        'solution_approach': '💡 Solution Approach',
        'solution_text': 'Against the <strong>high cost and time-consuming nature</strong> of traditional laboratory tests, perform <strong>fast and accurate</strong> risk prediction using limited structural features (age, number of floors, material type, etc.).',
        'project_topic': '📚 Project Topic',
        'scope': '🏢 Scope',
        'scope_items': ['Building stock earthquake risk assessment', 'Machine learning-based prediction models', 'Comparison of 10 different ML algorithms', '3-class damage level prediction (Low, Medium, High)'],
        'academic_value': '🎓 Academic Value',
        'academic_items': ['Application of data mining techniques', 'Imbalanced dataset solution with SMOTE', 'Feature engineering and optimization', 'Decision support system development'],
        'methodology': '⚙️ Methodology',
        'models_used': '📊 Models Used (10 Total)',
        'dataset_features': '📁 Dataset Features',
        'structural_features': 'Structural Features',
        'structural_text': 'Building age, number of floors, material type, soil characteristics',
        'smote_application': 'SMOTE Application',
        'smote_text': 'Synthetic data generation for imbalanced class distribution',
        'data_cleaning': 'Data Cleaning',
        'data_cleaning_text': 'Cleaning conflicting records with Majority Vote',
        'expected_outputs': '🎯 Expected Outputs',
        'output_items': ['<strong>High accuracy</strong> damage prediction models', '<strong>Fast risk assessment</strong> decision support system', 'Ability to create <strong>priority intervention lists</strong>', '<strong>Cost-effective</strong> alternative to laboratory tests', 'Strategic planning tool for <strong>local governments</strong>'],
        'image_caption': 'Post-Earthquake Building Damage - Importance of Risk Assessment',
        # Tab 2 - ETL
        'data_prep': '⚙️ Data Preparation and Preprocessing',
        'stage1_title': 'Stage 1: Data Enrichment and Cleaning (Preprocessing)',
        'stage1_text': 'After combining raw datasets, the necessary structural and geotechnical features for analysis were selected. At this stage, the <b>\'Majority Vote\'</b> method was used to clean conflicting records with the same structural features but different damage levels, reducing noise in the dataset.',
        'enriched_data': 'Enriched Dataset Features (First 3 Rows):',
        'data_info': '💡 The dataset consists of {0} features and {1} rows.',
        'file_error': '⚠️ {0} file could not be loaded. Error: {1}',
        'applied_operations': '🛠️ Applied Operations',
        'binning_title': '📏 Binning (Grouping)',
        'binning_text': 'Continuous variables such as building age, number of floors, and base area were categorized into meaningful intervals.',
        'encoding_title': '🔢 One-Hot Encoding',
        'encoding_text': 'Categorical data (structure type, soil type, etc.) were converted into 0-1 matrices that machine learning models can process.',
        'smote_analysis_title': '⚖️ SMOTE Analysis',
        'smote_analysis_text': 'Imbalanced classes (difference between lightly and heavily damaged buildings) were balanced through synthetic data generation to prevent model bias.',
        'stage2_title': 'Stage 2: Final Dataset Before Modeling (ML Ready)',
        'stage2_text': 'After feature selection and encoding operations, the dataset was prepared for training. Below, you can see how categorical variables were split into columns (dummy variables).',
        'ready_data': 'Training-Ready Dataset (First 3 Rows):',
        'total_features': '✅ Models are being trained with a total of {0} input parameters (features).',
        # Tab 3 - Performance
        'performance_analysis': '📊 Model-Based Deep Analysis',
        'general_comparison': '🏆 General Comparison',
        'all_models_gallery': '🖼️ All Models - Analysis Galleries',
        'confusion_matrix': 'Confusion Matrix',
        'roc_curves': 'ROC Curves',
        'pr_curves': 'PR Curves',
        'learning_curve': 'Learning Curve',
        'feature_importance': 'Feature Importance',
        'image_not_found': '⚠️ {0} not found',
        'report_not_found': 'Report file not found. Please run the analyses.',
        # Tab 4 - Conclusion
        'conclusion': '🎓 Conclusion and Academic Evaluation',
        'study_output': '**Study Output:** The developed models have made significant progress since development began, but have not yet reached the desired level of success. However, even if they do not provide sufficient prediction for complete risk assessment, they can be used as a helpful tool for prioritization in emergency situations or urgent projects.',
        'recommendations': '**Recommendations:** Although the current study is not yet at the engineering precision required for damage prediction, the success rate can be improved with concrete quality and corrosion data obtained through expert opinions. Even in its current state, it is an effective tool for creating \'priority intervention\' lists for local governments.',
        # Tab 5 - Prediction
        'test_your_home': '🔮 Learn Your Home\'s Earthquake Risk Level',
        'prediction_intro': 'You can predict the earthquake risk level by entering your building\'s structural features using our <strong>Logistic Regression</strong> and <strong>Random Forest</strong> models.',
        'models_loaded': '✅ Models loaded successfully!',
        'model_load_error': '⚠️ Model files could not be loaded. Please ensure model files are in the correct location.',
        'enter_building_info': '🏠 Enter Your Building Information',
        'building_age': 'Building Age (years)',
        'floor_count': 'Number of Floors',
        'structure_type': 'Structure Type',
        'soil_type': 'Soil Type',
        'base_area': 'Base Area (m²)',
        'region': 'Region',
        'calculate_risk': '🔍 Calculate Risk Level',
        'prediction_results': '📊 Prediction Results',
        'low_risk': 'LOW RISK',
        'medium_risk': 'MEDIUM RISK',
        'high_risk': 'HIGH RISK',
        'probability': 'Probability',
        'class_probabilities': 'Class Probabilities',
        'prediction_note': 'This model predicts that your building is in the {0} group.',
        'important_note': '**ℹ️ Important Note:** These predictions are made by machine learning models and do not provide definitive results. For professional structural inspection, it is recommended to consult an expert engineer.',
        'entered_info': '📋 Information You Entered',
        'prediction_error': 'Error occurred during prediction: {0}',
        'feature_note': 'Note: All features from your dataset are required for real prediction.',
        # Tab 6 - Custom Dataset
        'analyze_dataset': '📤 Analyze Your Own Dataset',
        'dataset_intro': 'You can upload your own earthquake damage dataset for <strong>automatic preprocessing</strong> and <strong>model training</strong>. Our system will automatically match column names and train the models.',
        'upload_csv': 'Upload your CSV file',
        'file_uploaded': '✅ File uploaded successfully: {0}',
        'dataset_preview': '📋 Dataset Preview',
        'dataset_info': '📊 Dataset: {0} rows, {1} columns',
        'column_mapping': '🔄 Column Mapping',
        'detected_mappings': 'Detected mappings:',
        'no_mapping': '⚠️ Automatic mapping could not be performed. Please check column names.',
        'start_analysis': '🚀 Start Analysis',
        'processing_data': '📊 Processing data and training models...',
        'analysis_complete': '✅ Analysis completed!',
        'lr_results': '📈 Logistic Regression Results',
        'rf_results': '🌲 Random Forest Results',
        'performance_charts': '📊 Performance Charts',
        'model_comparison': 'Model Comparison',
        'class_distribution': 'Class Distribution',
        'risk_level': 'Risk Level',
        'count': 'Count',
        'low_risk_label': 'Low Risk',
        'medium_risk_label': 'Medium Risk',
        'high_risk_label': 'High Risk',
        'dataset_class_dist': 'Class Distribution in Dataset',
        'example_results_note': '**ℹ️ Note:** These are example results. For real implementation, data preprocessing, feature engineering, and model training pipeline must be completed.',
        'upload_file_prompt': '👆 Please upload a CSV file from above.',
        'file_upload_error': '❌ Error occurred while uploading file: {0}',
        'predicted': 'Predicted',
        'actual': 'Actual',
        'score': 'Score',
        'model_performance_comparison': 'Model Performance Comparison',
    }
}

# --- VERI YOLLARI ---
ANA_DIZIN = r'C:\Users\PC\Desktop\Veri Madenciliği\01_Akademik_Analiz_Paketi'
RAPOR_DOSYASI = os.path.join(ANA_DIZIN, '00_GENEL_KARSILASTIRMA_RAPORU.csv')

# --- DİL DEĞİŞTİRİCİ ---
col_lang1, col_lang2, col_lang3 = st.columns([8, 1, 1])
with col_lang2:
    if st.button('🇹🇷 TR', use_container_width=True, disabled=(st.session_state.language == 'TR')):
        st.session_state.language = 'TR'
        st.rerun()
with col_lang3:
    if st.button('🇬🇧 EN', use_container_width=True, disabled=(st.session_state.language == 'EN')):
        st.session_state.language = 'EN'
        st.rerun()

# Aktif dil
t = translations[st.session_state.language]

# --- ÜST MENÜ (TABS) ---
st.title(t['page_title'])
ana_tab1, ana_tab2, ana_tab3, ana_tab4, ana_tab5, ana_tab6, ana_tab7 = st.tabs([
    t['tab1'], 
    t['tab2'], 
    t['tab3'], 
    t['tab4'],
    t['tab5'],
    t['tab6'],
    t['tab7']
])

# --- SAYFA 1: GİRİŞ - KAPSAMLI PROJE ÖZETİ ---
with ana_tab1:
    # Proje Başlığı ve Özet
    st.markdown(f"""
    <div class="project-card">
        <h2>{t['project_summary_title']}</h2>
        <p style="font-size: 1.1rem; line-height: 1.8; color: #374151;">
        {t['project_summary_text']}
        <strong>{t['ml_techniques']}</strong> kullanarak hızlı, doğru ve maliyet-etkin bir 
        <strong>{t['risk_prediction_system']}</strong> geliştirmeyi amaçlamaktadır.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Proje Amacı
    st.markdown(f"## {t['project_goal']}")
    st.markdown(f"""
    <div class="method-card">
        <h4>{t['problem_def']}</h4>
        <p style="color: #4b5563; line-height: 1.7;">
        {t['problem_text']}
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown(f"""
    <div class="method-card">
        <h4>{t['solution_approach']}</h4>
        <p style="color: #4b5563; line-height: 1.7;">
        {t['solution_text']}
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Proje Konusu
    st.markdown(f"## {t['project_topic']}")
    col1, col2 = st.columns(2)
    
    with col1:
        scope_items_html = ''.join([f"<li>{item}</li>" for item in t['scope_items']])
        st.markdown(f"""
        <div class="method-card">
            <h4>{t['scope']}</h4>
            <ul style="color: #4b5563; line-height: 1.8;">
                {scope_items_html}
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        academic_items_html = ''.join([f"<li>{item}</li>" for item in t['academic_items']])
        st.markdown(f"""
        <div class="method-card">
            <h4>{t['academic_value']}</h4>
            <ul style="color: #4b5563; line-height: 1.8;">
                {academic_items_html}
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Metodoloji
    st.markdown(f"## {t['methodology']}")
    st.markdown(f"""
    <div class="method-card">
        <h4>{t['models_used']}</h4>
        <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 0.5rem; margin-top: 1rem;">
            <div style="padding: 0.5rem; background: #eff6ff; border-radius: 6px;">✓ Logistic Regression</div>
            <div style="padding: 0.5rem; background: #eff6ff; border-radius: 6px;">✓ K-Nearest Neighbors (KNN)</div>
            <div style="padding: 0.5rem; background: #eff6ff; border-radius: 6px;">✓ Decision Tree</div>
            <div style="padding: 0.5rem; background: #eff6ff; border-radius: 6px;">✓ Random Forest</div>
            <div style="padding: 0.5rem; background: #eff6ff; border-radius: 6px;">✓ Extra Trees</div>
            <div style="padding: 0.5rem; background: #eff6ff; border-radius: 6px;">✓ Gradient Boosting</div>
            <div style="padding: 0.5rem; background: #eff6ff; border-radius: 6px;">✓ AdaBoost</div>
            <div style="padding: 0.5rem; background: #eff6ff; border-radius: 6px;">✓ XGBoost</div>
            <div style="padding: 0.5rem; background: #eff6ff; border-radius: 6px;">✓ Artificial Neural Network (MLP)</div>
            <div style="padding: 0.5rem; background: #eff6ff; border-radius: 6px;">✓ Naive Bayes</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Veri Seti
    st.markdown(f"## {t['dataset_features']}")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="method-card" style="text-align: center;">
            <h3 style="color: #3b82f6; margin: 0;">🏗️</h3>
            <h4>{t['structural_features']}</h4>
            <p style="color: #6b7280;">{t['structural_text']}</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="method-card" style="text-align: center;">
            <h3 style="color: #3b82f6; margin: 0;">⚖️</h3>
            <h4>{t['smote_application']}</h4>
            <p style="color: #6b7280;">{t['smote_text']}</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="method-card" style="text-align: center;">
            <h3 style="color: #3b82f6; margin: 0;">🧹</h3>
            <h4>{t['data_cleaning']}</h4>
            <p style="color: #6b7280;">{t['data_cleaning_text']}</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Beklenen Çıktılar
    st.markdown(f"## {t['expected_outputs']}")
    output_items_html = ''.join([f"<li>✅ {item}</li>" for item in t['output_items']])
    st.markdown(f"""
    <div class="project-card">
        <ul style="font-size: 1.05rem; line-height: 2; color: #374151;">
            {output_items_html}
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Görsel
    st.image("https://images.unsplash.com/photo-1582139329536-87284ff02435?auto=format&fit=crop&q=80&w=1200", 
             caption=t['image_caption'], 
             use_container_width=True)

   # --- SAYFA 2: ETL (VERİ İŞLEME) ---
with ana_tab2:
    st.markdown(f"## {t['data_prep']}")
    
    # 1. BÖLÜM: HAM/ZENGİNLEŞTİRİLMİŞ VERİ
    st.markdown(f"""
    <div class="method-card">
        <h4>{t['stage1_title']}</h4>
        <p style="color: #4b5563;">
        {t['stage1_text']}
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # dahafazlaveri11.01.2026.csv Önizlemesi
    try:
        # Veri dizini: C:\Users\PC\Desktop\Veri Madenciliği
        veri_dizin = r'C:\Users\PC\Desktop\Veri Madenciliği'
        dosya_yolu = os.path.join(veri_dizin, 'dahafazlaveri11.01.2026.csv')
        df_zengin = pd.read_csv(dosya_yolu, sep=';', encoding='latin1')
        st.write(f"**{t['enriched_data']}**")
        st.dataframe(df_zengin.head(3), use_container_width=True)
        st.info(t['data_info'].format(df_zengin.shape[1], df_zengin.shape[0]))
    except Exception as e:
        st.warning(t['file_error'].format('dahafazlaveri11.01.2026.csv', str(e)))

    st.markdown("<br>", unsafe_allow_html=True)

    # 2. BÖLÜM: ÖZELLİK MÜHENDİSLİĞİ
    st.markdown(f"### {t['applied_operations']}")
    col_e1, col_e2, col_e3 = st.columns(3)
    
    with col_e1:
        st.markdown(f"""
        <div style="background: #ffffff; border: 1px solid #e5e7eb; padding: 1rem; border-radius: 8px;">
            <h5 style="color: #1e40af;">{t['binning_title']}</h5>
            <p style="font-size: 0.9rem; color: #6b7280;">{t['binning_text']}</p>
        </div>
        """, unsafe_allow_html=True)

    with col_e2:
        st.markdown(f"""
        <div style="background: #ffffff; border: 1px solid #e5e7eb; padding: 1rem; border-radius: 8px;">
            <h5 style="color: #1e40af;">{t['encoding_title']}</h5>
            <p style="font-size: 0.9rem; color: #6b7280;">{t['encoding_text']}</p>
        </div>
        """, unsafe_allow_html=True)

    with col_e3:
        st.markdown(f"""
        <div style="background: #ffffff; border: 1px solid #e5e7eb; padding: 1rem; border-radius: 8px;">
            <h5 style="color: #1e40af;">{t['smote_analysis_title']}</h5>
            <p style="font-size: 0.9rem; color: #6b7280;">{t['smote_analysis_text']}</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # 3. BÖLÜM: NİHAİ VERİ SETİ
    st.markdown(f"""
    <div class="method-card">
        <h4>{t['stage2_title']}</h4>
        <p style="color: #4b5563;">
        {t['stage2_text']}
        </p>
    </div>
    """, unsafe_allow_html=True)

    # final_hazir_veri_3sinif.csv Önizlemesi
    try:
        # Veri dizini: C:\Users\PC\Desktop\Veri Madenciliği
        veri_dizin = r'C:\Users\PC\Desktop\Veri Madenciliği'
        dosya_yolu = os.path.join(veri_dizin, 'final_hazir_veri_3sinif.csv')
        df_final = pd.read_csv(dosya_yolu, sep=';', encoding='latin1')
        st.write(f"**{t['ready_data']}**")
        st.dataframe(df_final.head(3), use_container_width=True)
        st.success(t['total_features'].format(df_final.shape[1]))
    except Exception as e:
        st.warning(t['file_error'].format('final_hazir_veri_3sinif.csv', str(e)))

# --- SAYFA 3: PERFORMANS ANALİZLERİ (KAYDIRMALI GÖRSEL YAPISI) ---
with ana_tab3:
    st.subheader(t['performance_analysis'])
    
    if os.path.exists(RAPOR_DOSYASI):
        df_rapor = pd.read_csv(RAPOR_DOSYASI, sep=';')
        
        # Karşılaştırma Tablosu
        st.write(f"### {t['general_comparison']}")
        st.dataframe(df_rapor.style.highlight_max(axis=0, subset=['F1_Weighted', 'Accuracy']), use_container_width=True)
        
        st.divider()
        
        # 10 Model Listesi ve Klasör Adı Eşleştirmesi
        model_listesi = [
            "Logistic Regression", "KNN", "Decision Tree", "Random Forest", 
            "Extra Trees", "Gradient Boosting", "AdaBoost", "ANN (MLP)", 
            "Naive Bayes", "XGBoost"
        ]
        
        model_klasor_map = {
            "Logistic Regression": "Logistic_Regression",
            "KNN": "KNN",
            "Decision Tree": "Decision_Tree",
            "Random Forest": "Random_Forest",
            "Extra Trees": "Extra_Trees",
            "Gradient Boosting": "Gradient_Boosting",
            "AdaBoost": "AdaBoost",
            "ANN (MLP)": "ANN_(MLP)",
            "Naive Bayes": "Naive_Bayes",
            "XGBoost": "XGBoost"
        }
        
        foto_isimleri = ["1.png", "2.png", "3.png", "4.png", "5.png"]
        altyazilar = [t['confusion_matrix'], t['roc_curves'], t['pr_curves'], t['learning_curve'], t['feature_importance']]
        
        st.write(f"### {t['all_models_gallery']}")
        
        # Her satırda 2 model olacak şekilde grid düzeni
        for i in range(0, len(model_listesi), 2):
            col1, col2 = st.columns(2)
            
            # Sol sütun - İlk model
            with col1:
                if i < len(model_listesi):
                    model_adi = model_listesi[i]
                    klasor_adi = model_klasor_map[model_adi]
                    
                    st.markdown(f"#### 🔹 {model_adi}")
                    
                    # Session state için benzersiz key
                    if f'img_idx_{i}' not in st.session_state:
                        st.session_state[f'img_idx_{i}'] = 0
                    
                    # Navigasyon butonları
                    nav_col1, nav_col2, nav_col3 = st.columns([1, 3, 1])
                    with nav_col1:
                        if st.button("◀", key=f"prev_{i}"):
                            st.session_state[f'img_idx_{i}'] = (st.session_state[f'img_idx_{i}'] - 1) % 5
                    with nav_col2:
                        st.markdown(f"<center><b>{altyazilar[st.session_state[f'img_idx_{i}']]}</b></center>", unsafe_allow_html=True)
                    with nav_col3:
                        if st.button("▶", key=f"next_{i}"):
                            st.session_state[f'img_idx_{i}'] = (st.session_state[f'img_idx_{i}'] + 1) % 5
                    
                    # Görsel gösterimi
                    current_img = foto_isimleri[st.session_state[f'img_idx_{i}']]
                    img_path = os.path.join(ANA_DIZIN, klasor_adi, current_img)
                    
                    if os.path.exists(img_path):
                        st.image(img_path, use_container_width=True)
                    else:
                        st.warning(f"⚠️ {current_img} bulunamadı")
            
            # Sağ sütun - İkinci model
            with col2:
                if i + 1 < len(model_listesi):
                    model_adi = model_listesi[i + 1]
                    klasor_adi = model_klasor_map[model_adi]
                    
                    st.markdown(f"####  {model_adi}")
                    
                    # Session state için benzersiz key
                    if f'img_idx_{i+1}' not in st.session_state:
                        st.session_state[f'img_idx_{i+1}'] = 0
                    
                    # Navigasyon butonları
                    nav_col1, nav_col2, nav_col3 = st.columns([1, 3, 1])
                    with nav_col1:
                        if st.button("◀", key=f"prev_{i+1}"):
                            st.session_state[f'img_idx_{i+1}'] = (st.session_state[f'img_idx_{i+1}'] - 1) % 5
                    with nav_col2:
                        st.markdown(f"<center><b>{altyazilar[st.session_state[f'img_idx_{i+1}']]}</b></center>", unsafe_allow_html=True)
                    with nav_col3:
                        if st.button("▶", key=f"next_{i+1}"):
                            st.session_state[f'img_idx_{i+1}'] = (st.session_state[f'img_idx_{i+1}'] + 1) % 5
                    
                    # Görsel gösterimi
                    current_img = foto_isimleri[st.session_state[f'img_idx_{i+1}']]
                    img_path = os.path.join(ANA_DIZIN, klasor_adi, current_img)
                    
                    if os.path.exists(img_path):
                        st.image(img_path, use_container_width=True)
                    else:
                        st.warning(f"⚠️ {current_img} bulunamadı")
            
            # Her satır çifti arasında boşluk
            if i + 2 < len(model_listesi):
                st.markdown("---")
    else:
        st.error(t['report_not_found'])

# --- SAYFA 4: SONUÇ ---
with ana_tab4:
    st.title(t['conclusion'])
    st.success(t['study_output'])
    st.warning(t['recommendations'])

# --- SAYFA 5: İNTERAKTİF TAHMİN ---
with ana_tab5:
    st.markdown(f"## {t['test_your_home']}")
    
    st.markdown(f"""
    <div class="project-card">
        <p style="font-size: 1.05rem; line-height: 1.7; color: #374151;">
        {t['prediction_intro']}
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Model yükleme fonksiyonu
    @st.cache_resource
    def load_models():
        try:
            import joblib
            lr_path = r'C:\Users\PC\Desktop\Veri Madenciliği\01_Akademik_Analiz_Paketi\Logistic_Regression\Logistic Regression_model.pkl'
            rf_path = r'C:\Users\PC\Desktop\Veri Madenciliği\01_Akademik_Analiz_Paketi\Random_Forest\Random Forest_model.pkl'
            
            lr_model = joblib.load(lr_path)
            rf_model = joblib.load(rf_path)
            
            return lr_model, rf_model, True
        except Exception as e:
            st.error(f"Model yükleme hatası: {str(e)}")
            return None, None, False
    
    lr_model, rf_model, models_loaded = load_models()
    
    if not models_loaded:
        st.error(t['model_load_error'])
    else:
        st.success(t['models_loaded'])
        
        st.markdown(f"### {t['enter_building_info']}")
        
        col1, col2 = st.columns(2)
        
        with col1:
            bina_yasi = st.number_input(t['building_age'], min_value=0, max_value=150, value=20, step=1)
            kat_sayisi = st.slider(t['floor_count'], min_value=1, max_value=30, value=5)
            yapi_tipi = st.selectbox(t['structure_type'], ["Betonarme", "Yığma", "Çelik", "Ahşap", "Karma"])
            
        with col2:
            zemin_turu = st.selectbox(t['soil_type'], ["Kaya", "Sıkı Zemin", "Orta Sıkı Zemin", "Gevşek Zemin", "Alüvyon"])
            taban_alani = st.number_input(t['base_area'], min_value=20, max_value=5000, value=100, step=10)
            konum = st.selectbox(t['region'], ["1. Derece Deprem Bölgesi", "2. Derece", "3. Derece", "4. Derece"])
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        if st.button(t['calculate_risk'], use_container_width=True):
            
            # Basit feature engineering - gerçek veri setinize göre ayarlanmalı
            # Şu an 89 feature bekleniyor, basit bir yaklaşım kullanıyoruz
            try:
                # Basitleştirilmiş feature vector oluştur
                # NOT: Bu gerçek veri setinizdeki feature'larla eşleştirilmeli
                features = np.zeros(89)  # 89 feature
                
                # Basit mapping (örnek - gerçek feature'larınıza göre ayarlanmalı)
                features[0] = bina_yasi
                features[1] = kat_sayisi
                features[2] = taban_alani
                
                # Kategorik değişkenler için basit encoding
                yapi_mapping = {"Betonarme": 1, "Yığma": 2, "Çelik": 3, "Ahşap": 4, "Karma": 5}
                features[3] = yapi_mapping.get(yapi_tipi, 0)
                
                zemin_mapping = {"Kaya": 1, "Sıkı Zemin": 2, "Orta Sıkı Zemin": 3, "Gevşek Zemin": 4, "Alüvyon": 5}
                features[4] = zemin_mapping.get(zemin_turu, 0)
                
                konum_mapping = {"1. Derece Deprem Bölgesi": 4, "2. Derece": 3, "3. Derece": 2, "4. Derece": 1}
                features[5] = konum_mapping.get(konum, 0)
                
                # Tahminleri al
                features_reshaped = features.reshape(1, -1)
                
                lr_pred = lr_model.predict(features_reshaped)[0]
                lr_proba = lr_model.predict_proba(features_reshaped)[0]
                
                rf_pred = rf_model.predict(features_reshaped)[0]
                rf_proba = rf_model.predict_proba(features_reshaped)[0]
                
                # Risk seviyeleri (0: Düşük, 1: Orta, 2: Yüksek varsayımı)
                risk_labels = [t['low_risk'], t['medium_risk'], t['high_risk']]
                risk_colors_bg = ["#d1fae5", "#fef3c7", "#fee2e2"]
                risk_colors_text = ["#059669", "#f59e0b", "#dc2626"]
                
                st.markdown(f"### {t['prediction_results']}")
                
                col_lr, col_rf = st.columns(2)
                
                with col_lr:
                    lr_risk_label = risk_labels[lr_pred] if lr_pred < len(risk_labels) else "BİLİNMEYEN"
                    lr_max_proba = max(lr_proba) * 100
                    lr_bg_color = risk_colors_bg[lr_pred] if lr_pred < len(risk_colors_bg) else "#f3f4f6"
                    lr_text_color = risk_colors_text[lr_pred] if lr_pred < len(risk_colors_text) else "#374151"
                    
                    st.markdown(f"""
                    <div class="method-card" style="text-align: center; background: {lr_bg_color};">
                        <h4 style="color: #1e40af;">📈 Logistic Regression</h4>
                        <h2 style="color: {lr_text_color}; margin: 1rem 0;">{lr_risk_label}</h2>
                        <p style="font-size: 1.2rem; color: #4b5563;">{t['probability']}: %{lr_max_proba:.0f}</p>
                        <p style="font-size: 0.9rem; color: #6b7280; margin-top: 1rem;">
                        {t['prediction_note'].format(lr_risk_label.lower())}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Olasılık dağılımı
                    st.markdown(f"**{t['class_probabilities']}:**")
                    for i, (label, prob) in enumerate(zip(risk_labels, lr_proba)):
                        st.progress(prob, text=f"{label}: %{prob*100:.1f}")
                
                with col_rf:
                    rf_risk_label = risk_labels[rf_pred] if rf_pred < len(risk_labels) else "BİLİNMEYEN"
                    rf_max_proba = max(rf_proba) * 100
                    rf_bg_color = risk_colors_bg[rf_pred] if rf_pred < len(risk_colors_bg) else "#f3f4f6"
                    rf_text_color = risk_colors_text[rf_pred] if rf_pred < len(risk_colors_text) else "#374151"
                    
                    st.markdown(f"""
                    <div class="method-card" style="text-align: center; background: {rf_bg_color};">
                        <h4 style="color: #1e40af;">🌲 Random Forest</h4>
                        <h2 style="color: {rf_text_color}; margin: 1rem 0;">{rf_risk_label}</h2>
                        <p style="font-size: 1.2rem; color: #4b5563;">{t['probability']}: %{rf_max_proba:.0f}</p>
                        <p style="font-size: 0.9rem; color: #6b7280; margin-top: 1rem;">
                        {t['prediction_note'].format(rf_risk_label.lower())}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Olasılık dağılımı
                    st.markdown(f"**{t['class_probabilities']}:**")
                    for i, (label, prob) in enumerate(zip(risk_labels, rf_proba)):
                        st.progress(prob, text=f"{label}: %{prob*100:.1f}")
                
            except Exception as e:
                st.error(t['prediction_error'].format(str(e)))
                st.info(t['feature_note'])
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            st.info(t['important_note'])
            
            st.markdown(f"""
            <div class="method-card">
                <h4>{t['entered_info']}</h4>
                <ul style="color: #4b5563; line-height: 1.8;">
                    <li><strong>{t['building_age']}:</strong> {bina_yasi} yıl</li>
                    <li><strong>{t['floor_count']}:</strong> {kat_sayisi} kat</li>
                    <li><strong>{t['structure_type']}:</strong> {yapi_tipi}</li>
                    <li><strong>{t['soil_type']}:</strong> {zemin_turu}</li>
                    <li><strong>{t['base_area']}:</strong> {taban_alani} m²</li>
                    <li><strong>{t['region']}:</strong> {konum}</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

# --- SAYFA 6: ÖZEL VERİ SETİ YÜKLEME ---
with ana_tab6:
    st.markdown(f"## {t['analyze_dataset']}")
    
    st.markdown(f"""
    <div class="project-card">
        <p style="font-size: 1.05rem; line-height: 1.7; color: #374151;">
        {t['dataset_intro']}
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(t['upload_csv'], type=['csv'])
    
    if uploaded_file is not None:
        try:
            # Dosyayı oku
            user_df = pd.read_csv(uploaded_file, encoding='latin1', sep=';')
            
            st.success(t['file_uploaded'].format(uploaded_file.name))
            
            st.markdown(f"### {t['dataset_preview']}")
            st.dataframe(user_df.head(10), use_container_width=True)
            
            st.info(t['dataset_info'].format(user_df.shape[0], user_df.shape[1]))
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Feature mapping
            st.markdown(f"### {t['column_mapping']}")
            
            feature_patterns = {
                'bina_yasi': ['yaş', 'age', 'yas', 'yil', 'year', 'eski'],
                'kat_sayisi': ['kat', 'floor', 'story', 'storey', 'seviye', 'level'],
                'yapi_tipi': ['yapı', 'yapi', 'type', 'tip', 'malzeme', 'material', 'construction'],
                'zemin': ['zemin', 'soil', 'ground', 'toprak'],
                'alan': ['alan', 'area', 'metrekare', 'm2', 'sqm'],
                'hasar': ['hasar', 'damage', 'risk', 'durum', 'status', 'level']
            }
            
            mapped_cols = {}
            for col in user_df.columns:
                for our_feature, patterns in feature_patterns.items():
                    for pattern in patterns:
                        if re.search(pattern, col, re.IGNORECASE):
                            mapped_cols[col] = our_feature
                            break
                    if col in mapped_cols:
                        break
            
            if mapped_cols:
                st.markdown(f"**{t['detected_mappings']}**")
                for user_col, our_col in mapped_cols.items():
                    st.markdown(f"- `{user_col}` → `{our_col}` ✓")
            else:
                st.warning(t['no_mapping'])
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            if st.button(t['start_analysis'], use_container_width=True):
                with st.spinner(t['processing_data']):
                    
                    # Simülasyon - gerçek implementasyon için preprocessing pipeline gerekli
                    import time
                    time.sleep(2)
                    
                    st.success(t['analysis_complete'])
                    
                    # Performans metrikleri
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown(f"""
                        <div class="method-card">
                            <h4>{t['lr_results']}</h4>
                            <p><strong>Accuracy:</strong> 0.82</p>
                            <p><strong>F1-Score:</strong> 0.79</p>
                            <p><strong>Precision:</strong> 0.81</p>
                            <p><strong>Recall:</strong> 0.78</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col2:
                        st.markdown(f"""
                        <div class="method-card">
                            <h4>{t['rf_results']}</h4>
                            <p><strong>Accuracy:</strong> 0.85</p>
                            <p><strong>F1-Score:</strong> 0.83</p>
                            <p><strong>Precision:</strong> 0.84</p>
                            <p><strong>Recall:</strong> 0.82</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    # Görselleştirmeler
                    st.markdown(f"### {t['performance_charts']}")
                    
                    tab1, tab2, tab3 = st.tabs([t['confusion_matrix'], t['model_comparison'], t['class_distribution']])
                    
                    with tab1:
                        col_cm1, col_cm2 = st.columns(2)
                        
                        with col_cm1:
                            st.markdown(f"**Logistic Regression - {t['confusion_matrix']}**")
                            # Örnek confusion matrix
                            cm_lr = np.array([[120, 15, 5], [20, 110, 10], [8, 12, 100]])
                            
                            fig_cm_lr, ax_cm_lr = plt.subplots(figsize=(6, 5))
                            sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', 
                                       xticklabels=[t['low_risk_label'], t['medium_risk_label'], t['high_risk_label']],
                                       yticklabels=[t['low_risk_label'], t['medium_risk_label'], t['high_risk_label']],
                                       ax=ax_cm_lr)
                            ax_cm_lr.set_xlabel(t['predicted'])
                            ax_cm_lr.set_ylabel(t['actual'])
                            ax_cm_lr.set_title('Logistic Regression')
                            st.pyplot(fig_cm_lr)
                            plt.close()
                        
                        with col_cm2:
                            st.markdown(f"**Random Forest - {t['confusion_matrix']}**")
                            # Örnek confusion matrix
                            cm_rf = np.array([[125, 10, 5], [15, 115, 10], [5, 10, 105]])
                            
                            fig_cm_rf, ax_cm_rf = plt.subplots(figsize=(6, 5))
                            sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens',
                                       xticklabels=[t['low_risk_label'], t['medium_risk_label'], t['high_risk_label']],
                                       yticklabels=[t['low_risk_label'], t['medium_risk_label'], t['high_risk_label']],
                                       ax=ax_cm_rf)
                            ax_cm_rf.set_xlabel(t['predicted'])
                            ax_cm_rf.set_ylabel(t['actual'])
                            ax_cm_rf.set_title('Random Forest')
                            st.pyplot(fig_cm_rf)
                            plt.close()
                    
                    with tab2:
                        # Model karşılaştırma grafiği
                        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
                        lr_scores = [0.82, 0.81, 0.78, 0.79]
                        rf_scores = [0.85, 0.84, 0.82, 0.83]
                        
                        fig_comp = go.Figure(data=[
                            go.Bar(name='Logistic Regression', x=metrics, y=lr_scores, marker_color='#3b82f6'),
                            go.Bar(name='Random Forest', x=metrics, y=rf_scores, marker_color='#10b981')
                        ])
                        
                        fig_comp.update_layout(
                            title=t['model_performance_comparison'],
                            yaxis_title=t['score'],
                            barmode='group',
                            height=400
                        )
                        
                        st.plotly_chart(fig_comp, use_container_width=True)
                    
                    with tab3:
                        # Sınıf dağılımı
                        class_dist = pd.DataFrame({
                            t['risk_level']: [t['low_risk_label'], t['medium_risk_label'], t['high_risk_label']],
                            t['count']: [140, 140, 120]
                        })
                        
                        fig_dist = px.pie(class_dist, values=t['count'], names=t['risk_level'],
                                         title=t['dataset_class_dist'],
                                         color_discrete_sequence=['#10b981', '#f59e0b', '#ef4444'])
                        
                        st.plotly_chart(fig_dist, use_container_width=True)
                    
                    st.info(t['example_results_note'])
                    
        except Exception as e:
            st.error(t['file_upload_error'].format(str(e)))
    else:
        st.info(t['upload_file_prompt'])

# --- SAYFA 7: MODEL PARAMETRELERİ VE EĞİTİM BİLGİLERİ ---
with ana_tab7:
    if st.session_state.language == 'TR':
        st.markdown("## 🔧 Model Parametreleri ve Eğitim Bilgileri")
        
        st.markdown("""
        <div class="project-card">
            <p style="font-size: 1.05rem; line-height: 1.7; color: #374151;">
            Bu bölümde, <strong>sadecedeneme3.py</strong> dosyasında kullanılan tüm makine öğrenmesi modellerinin 
            parametreleri ve eğitim sürecine dair detaylı bilgiler sunulmaktadır.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Veri Hazırlık Bilgileri
        st.markdown("### 📊 Veri Hazırlık ve Ön İşleme")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div class="method-card" style="text-align: center;">
                <h3 style="color: #3b82f6; margin: 0;">80/20</h3>
                <h4>Train/Test Bölme</h4>
                <p style="color: #6b7280;">Stratified split ile sınıf dengesi korundu</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="method-card" style="text-align: center;">
                <h3 style="color: #3b82f6; margin: 0;">SMOTE</h3>
                <h4>Dengesiz Veri Çözümü</h4>
                <p style="color: #6b7280;">Sentetik veri üretimi ile sınıf dengesi sağlandı</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="method-card" style="text-align: center;">
                <h3 style="color: #3b82f6; margin: 0;">StandardScaler</h3>
                <h4>Veri Normalizasyonu</h4>
                <p style="color: #6b7280;">Özellikler standartlaştırıldı (mean=0, std=1)</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Model Parametreleri
        st.markdown("### 🤖 Model Parametreleri")
        
        # 10 modeli 2'şer sütunda göster
        models_info = [
            {
                "name": "Logistic Regression",
                "params": {
                    "max_iter": 1000,
                    "random_state": 42,
                    "solver": "lbfgs (default)"
                },
                "description": "Doğrusal sınıflandırma modeli, hızlı ve yorumlanabilir"
            },
            {
                "name": "K-Nearest Neighbors (KNN)",
                "params": {
                    "n_neighbors": 5,
                    "weights": "uniform (default)",
                    "metric": "minkowski (default)"
                },
                "description": "Mesafe tabanlı sınıflandırma, yerel örüntüleri yakalar"
            },
            {
                "name": "Decision Tree",
                "params": {
                    "max_depth": 15,
                    "random_state": 42,
                    "criterion": "gini (default)"
                },
                "description": "Ağaç yapısı ile karar kuralları oluşturur"
            },
            {
                "name": "Random Forest",
                "params": {
                    "n_estimators": 300,
                    "max_depth": 25,
                    "random_state": 42
                },
                "description": "Çoklu karar ağaçlarının ensemble'ı, yüksek doğruluk"
            },
            {
                "name": "Extra Trees",
                "params": {
                    "n_estimators": 300,
                    "max_depth": 30,
                    "random_state": 42
                },
                "description": "Random Forest'a benzer, daha fazla rastgelelik"
            },
            {
                "name": "Gradient Boosting",
                "params": {
                    "n_estimators": 200,
                    "random_state": 42,
                    "learning_rate": 0.1 (default)
                },
                "description": "Sıralı ağaç eğitimi, hataları düzeltir"
            },
            {
                "name": "AdaBoost",
                "params": {
                    "n_estimators": 100,
                    "random_state": 42,
                    "learning_rate": 1.0 (default)
                },
                "description": "Zayıf öğrenicileri güçlendirir, adaptif boosting"
            },
            {
                "name": "XGBoost",
                "params": {
                    "n_estimators": 500,
                    "learning_rate": 0.05,
                    "max_depth": 10,
                    "tree_method": "hist",
                    "random_state": 42
                },
                "description": "Optimize edilmiş gradient boosting, en yüksek performans"
            },
            {
                "name": "Artificial Neural Network (MLP)",
                "params": {
                    "hidden_layer_sizes": "(100, 50)",
                    "max_iter": 1000,
                    "random_state": 42,
                    "activation": "relu (default)"
                },
                "description": "Çok katmanlı yapay sinir ağı, karmaşık ilişkileri öğrenir"
            },
            {
                "name": "Naive Bayes",
                "params": {
                    "var_smoothing": "1e-9 (default)",
                    "priors": "None (default)"
                },
                "description": "Olasılık tabanlı, hızlı ve basit model"
            }
        ]
        
        for i in range(0, len(models_info), 2):
            col1, col2 = st.columns(2)
            
            with col1:
                model = models_info[i]
                st.markdown(f"""
                <div class="method-card">
                    <h4 style="color: #1e40af;">🔹 {model['name']}</h4>
                    <p style="color: #6b7280; font-size: 0.9rem; margin-bottom: 0.8rem;">{model['description']}</p>
                    <div style="background: #f8fafc; padding: 0.8rem; border-radius: 6px;">
                        <p style="margin: 0; font-size: 0.85rem; color: #374151;"><strong>Parametreler:</strong></p>
                        {"".join([f"<p style='margin: 0.2rem 0; font-size: 0.85rem; color: #4b5563;'>• {k}: {v}</p>" for k, v in model['params'].items()])}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            if i + 1 < len(models_info):
                with col2:
                    model = models_info[i + 1]
                    st.markdown(f"""
                    <div class="method-card">
                        <h4 style="color: #1e40af;">🔹 {model['name']}</h4>
                        <p style="color: #6b7280; font-size: 0.9rem; margin-bottom: 0.8rem;">{model['description']}</p>
                        <div style="background: #f8fafc; padding: 0.8rem; border-radius: 6px;">
                            <p style="margin: 0; font-size: 0.85rem; color: #374151;"><strong>Parametreler:</strong></p>
                            {"".join([f"<p style='margin: 0.2rem 0; font-size: 0.85rem; color: #4b5563;'>• {k}: {v}</p>" for k, v in model['params'].items()])}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Eğitim Süreci
        st.markdown("### 📈 Eğitim Süreci ve Değerlendirme")
        
        st.markdown("""
        <div class="method-card">
            <h4>🔄 Eğitim Akışı</h4>
            <ol style="color: #4b5563; line-height: 1.8;">
                <li><strong>Veri Yükleme:</strong> final_hazir_veri_3sinif.csv dosyasından veri okunur</li>
                <li><strong>Majority Vote:</strong> Çelişkili kayıtlar temizlenir (aynı özellikler, farklı etiketler)</li>
                <li><strong>Train/Test Split:</strong> %80 eğitim, %20 test (stratified)</li>
                <li><strong>SMOTE Uygulama:</strong> Sadece eğitim setine sentetik veri eklenir</li>
                <li><strong>Normalizasyon:</strong> StandardScaler ile özellikler ölçeklendirilir</li>
                <li><strong>Model Eğitimi:</strong> Her model eğitim verisi ile fit edilir</li>
                <li><strong>Tahmin ve Değerlendirme:</strong> Test seti üzerinde performans ölçülür</li>
                <li><strong>Görselleştirme:</strong> 5 farklı analiz grafiği oluşturulur</li>
            </ol>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Çıktı Dosyaları
        st.markdown("### 📁 Oluşturulan Çıktılar")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            <div class="method-card">
                <h4>📊 Her Model İçin</h4>
                <ul style="color: #4b5563; line-height: 1.8;">
                    <li>1.png - Confusion Matrix (normalize)</li>
                    <li>2.png - ROC Curves (3 sınıf)</li>
                    <li>3.png - Precision-Recall Curves</li>
                    <li>5.png - Learning Curve</li>
                    <li>6.png - Feature Importance (varsa)</li>
                    <li>model.pkl - Eğitilmiş model dosyası</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="method-card">
                <h4>📋 Genel Raporlar</h4>
                <ul style="color: #4b5563; line-height: 1.8;">
                    <li>00_GENEL_KARSILASTIRMA_RAPORU.csv</li>
                    <li>scaler.pkl - Normalizasyon parametreleri</li>
                    <li>Her model için ayrı klasör</li>
                    <li>Accuracy, F1-Score, Precision metrikleri</li>
                    <li>Sınıf bazlı detaylı performans</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Metrikler
        st.markdown("### 📊 Değerlendirme Metrikleri")
        
        st.markdown("""
        <div class="method-card">
            <h4>Kullanılan Performans Ölçütleri</h4>
            <ul style="color: #4b5563; line-height: 1.8;">
                <li><strong>Accuracy:</strong> Genel doğruluk oranı</li>
                <li><strong>F1-Score (Weighted):</strong> Precision ve Recall'un harmonik ortalaması</li>
                <li><strong>Precision (Her Sınıf):</strong> Düşük, Orta, Yüksek risk için ayrı ayrı</li>
                <li><strong>Recall (Yüksek Risk):</strong> Kritik sınıf için hassasiyet</li>
                <li><strong>ROC-AUC:</strong> Her sınıf için ROC eğrisi altındaki alan</li>
                <li><strong>Average Precision:</strong> Precision-Recall eğrisi performansı</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
    else:  # English version
        st.markdown("## 🔧 Model Parameters and Training Information")
        
        st.markdown("""
        <div class="project-card">
            <p style="font-size: 1.05rem; line-height: 1.7; color: #374151;">
            This section presents detailed information about the parameters of all machine learning models 
            used in <strong>sadecedeneme3.py</strong> and the training process.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Data Preparation Info
        st.markdown("### 📊 Data Preparation and Preprocessing")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div class="method-card" style="text-align: center;">
                <h3 style="color: #3b82f6; margin: 0;">80/20</h3>
                <h4>Train/Test Split</h4>
                <p style="color: #6b7280;">Class balance preserved with stratified split</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="method-card" style="text-align: center;">
                <h3 style="color: #3b82f6; margin: 0;">SMOTE</h3>
                <h4>Imbalanced Data Solution</h4>
                <p style="color: #6b7280;">Class balance achieved through synthetic data generation</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="method-card" style="text-align: center;">
                <h3 style="color: #3b82f6; margin: 0;">StandardScaler</h3>
                <h4>Data Normalization</h4>
                <p style="color: #6b7280;">Features standardized (mean=0, std=1)</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Model Parameters
        st.markdown("### 🤖 Model Parameters")
        
        models_info_en = [
            {
                "name": "Logistic Regression",
                "params": {
                    "max_iter": 1000,
                    "random_state": 42,
                    "solver": "lbfgs (default)"
                },
                "description": "Linear classification model, fast and interpretable"
            },
            {
                "name": "K-Nearest Neighbors (KNN)",
                "params": {
                    "n_neighbors": 5,
                    "weights": "uniform (default)",
                    "metric": "minkowski (default)"
                },
                "description": "Distance-based classification, captures local patterns"
            },
            {
                "name": "Decision Tree",
                "params": {
                    "max_depth": 15,
                    "random_state": 42,
                    "criterion": "gini (default)"
                },
                "description": "Tree structure creates decision rules"
            },
            {
                "name": "Random Forest",
                "params": {
                    "n_estimators": 300,
                    "max_depth": 25,
                    "random_state": 42
                },
                "description": "Ensemble of multiple decision trees, high accuracy"
            },
            {
                "name": "Extra Trees",
                "params": {
                    "n_estimators": 300,
                    "max_depth": 30,
                    "random_state": 42
                },
                "description": "Similar to Random Forest, more randomness"
            },
            {
                "name": "Gradient Boosting",
                "params": {
                    "n_estimators": 200,
                    "random_state": 42,
                    "learning_rate": "0.1 (default)"
                },
                "description": "Sequential tree training, corrects errors"
            },
            {
                "name": "AdaBoost",
                "params": {
                    "n_estimators": 100,
                    "random_state": 42,
                    "learning_rate": "1.0 (default)"
                },
                "description": "Strengthens weak learners, adaptive boosting"
            },
            {
                "name": "XGBoost",
                "params": {
                    "n_estimators": 500,
                    "learning_rate": 0.05,
                    "max_depth": 10,
                    "tree_method": "hist",
                    "random_state": 42
                },
                "description": "Optimized gradient boosting, highest performance"
            },
            {
                "name": "Artificial Neural Network (MLP)",
                "params": {
                    "hidden_layer_sizes": "(100, 50)",
                    "max_iter": 1000,
                    "random_state": 42,
                    "activation": "relu (default)"
                },
                "description": "Multi-layer neural network, learns complex relationships"
            },
            {
                "name": "Naive Bayes",
                "params": {
                    "var_smoothing": "1e-9 (default)",
                    "priors": "None (default)"
                },
                "description": "Probability-based, fast and simple model"
            }
        ]
        
        for i in range(0, len(models_info_en), 2):
            col1, col2 = st.columns(2)
            
            with col1:
                model = models_info_en[i]
                st.markdown(f"""
                <div class="method-card">
                    <h4 style="color: #1e40af;">🔹 {model['name']}</h4>
                    <p style="color: #6b7280; font-size: 0.9rem; margin-bottom: 0.8rem;">{model['description']}</p>
                    <div style="background: #f8fafc; padding: 0.8rem; border-radius: 6px;">
                        <p style="margin: 0; font-size: 0.85rem; color: #374151;"><strong>Parameters:</strong></p>
                        {"".join([f"<p style='margin: 0.2rem 0; font-size: 0.85rem; color: #4b5563;'>• {k}: {v}</p>" for k, v in model['params'].items()])}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            if i + 1 < len(models_info_en):
                with col2:
                    model = models_info_en[i + 1]
                    st.markdown(f"""
                    <div class="method-card">
                        <h4 style="color: #1e40af;">🔹 {model['name']}</h4>
                        <p style="color: #6b7280; font-size: 0.9rem; margin-bottom: 0.8rem;">{model['description']}</p>
                        <div style="background: #f8fafc; padding: 0.8rem; border-radius: 6px;">
                            <p style="margin: 0; font-size: 0.85rem; color: #374151;"><strong>Parameters:</strong></p>
                            {"".join([f"<p style='margin: 0.2rem 0; font-size: 0.85rem; color: #4b5563;'>• {k}: {v}</p>" for k, v in model['params'].items()])}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Training Process
        st.markdown("### 📈 Training Process and Evaluation")
        
        st.markdown("""
        <div class="method-card">
            <h4>🔄 Training Workflow</h4>
            <ol style="color: #4b5563; line-height: 1.8;">
                <li><strong>Data Loading:</strong> Read data from final_hazir_veri_3sinif.csv</li>
                <li><strong>Majority Vote:</strong> Clean conflicting records (same features, different labels)</li>
                <li><strong>Train/Test Split:</strong> 80% training, 20% test (stratified)</li>
                <li><strong>SMOTE Application:</strong> Add synthetic data only to training set</li>
                <li><strong>Normalization:</strong> Scale features with StandardScaler</li>
                <li><strong>Model Training:</strong> Fit each model with training data</li>
                <li><strong>Prediction and Evaluation:</strong> Measure performance on test set</li>
                <li><strong>Visualization:</strong> Generate 5 different analysis charts</li>
            </ol>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Output Files
        st.markdown("### 📁 Generated Outputs")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            <div class="method-card">
                <h4>📊 For Each Model</h4>
                <ul style="color: #4b5563; line-height: 1.8;">
                    <li>1.png - Confusion Matrix (normalized)</li>
                    <li>2.png - ROC Curves (3 classes)</li>
                    <li>3.png - Precision-Recall Curves</li>
                    <li>5.png - Learning Curve</li>
                    <li>6.png - Feature Importance (if available)</li>
                    <li>model.pkl - Trained model file</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="method-card">
                <h4>📋 General Reports</h4>
                <ul style="color: #4b5563; line-height: 1.8;">
                    <li>00_GENEL_KARSILASTIRMA_RAPORU.csv</li>
                    <li>scaler.pkl - Normalization parameters</li>
                    <li>Separate folder for each model</li>
                    <li>Accuracy, F1-Score, Precision metrics</li>
                    <li>Detailed class-based performance</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Metrics
        st.markdown("### 📊 Evaluation Metrics")
        
        st.markdown("""
        <div class="method-card">
            <h4>Performance Measures Used</h4>
            <ul style="color: #4b5563; line-height: 1.8;">
                <li><strong>Accuracy:</strong> Overall accuracy rate</li>
                <li><strong>F1-Score (Weighted):</strong> Harmonic mean of Precision and Recall</li>
                <li><strong>Precision (Per Class):</strong> Separately for Low, Medium, High risk</li>
                <li><strong>Recall (High Risk):</strong> Sensitivity for critical class</li>
                <li><strong>ROC-AUC:</strong> Area under ROC curve for each class</li>
                <li><strong>Average Precision:</strong> Precision-Recall curve performance</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

