import matplotlib
matplotlib.use('Agg') # Hata veren arayüzü (Tkinter) devre dışı bırakır
import pandas as pd
import numpy as np
import os, joblib, time, warnings
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import (classification_report, confusion_matrix, f1_score, 
                             accuracy_score, roc_curve, auc, 
                             precision_recall_curve, average_precision_score)
from sklearn.calibration import calibration_curve
from imblearn.over_sampling import SMOTE

# Algoritmalar
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

warnings.filterwarnings('ignore')

# 1. VERİ YÜKLEME VE BİAS ENGELLEME
dosya_yolu = 'final_hazir_veri_3sinif.csv'
cikti_dizini = '01_Akademik_Analiz_Paketi'
if not os.path.exists(cikti_dizini): os.makedirs(cikti_dizini)

df = pd.read_csv(dosya_yolu, sep=';')
cols_features = [c for c in df.columns if c != 'risk_grubu']
df['risk_grubu'] = df.groupby(cols_features)['risk_grubu'].transform(lambda x: x.mode()[0])

X = df.drop('risk_grubu', axis=1)
y = df['risk_grubu'].astype(int)

# 2. VERİ BÖLME VE ÖN İŞLEME
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train_res)
X_test_s = scaler.transform(X_test)
joblib.dump(scaler, os.path.join(cikti_dizini, 'scaler.pkl'))

# 3. MODELLERİN TANIMLANMASI
modeller = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(max_depth=15, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=25, random_state=42),
    "Extra Trees": ExtraTreesClassifier(n_estimators=300, max_depth=30, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, random_state=42),
    "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42),
    "ANN (MLP)": MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42),
    "Naive Bayes": GaussianNB()
}
if XGBClassifier:
    modeller["XGBoost"] = XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=10, tree_method='hist', random_state=42)

target_names = ['Dusuk Risk', 'Orta Risk', 'Yuksek Risk']
y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
performans_ozeti = []

# 4. EĞİTİM VE ANALİZ DÖNGÜSÜ
for isim, model in modeller.items():
    print(f">>> {isim} analiz ediliyor...")
    m_yolu = os.path.join(cikti_dizini, isim.replace(" ", "_"))
    os.makedirs(m_yolu, exist_ok=True)
    
    start_time = time.time()
    model.fit(X_train_s, y_train_res)
    joblib.dump(model, os.path.join(m_yolu, f'{isim}_model.pkl'))
    
    y_pred = model.predict(X_test_s)
    y_prob = model.predict_proba(X_test_s)
    
    # 1. Confusion Matrix
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred, normalize='true')
    sns.heatmap(cm, annot=True, cmap='YlGnBu', xticklabels=target_names, yticklabels=target_names)
    plt.savefig(os.path.join(m_yolu, '1_confusion_matrix.png')); plt.close()

    # 2. ROC Curves
    plt.figure(figsize=(8, 6))
    for i in range(3):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
        plt.plot(fpr, tpr, label=f'{target_names[i]} (AUC = {auc(fpr, tpr):.2f})')
    plt.plot([0,1], [0,1], 'k--'); plt.legend(); plt.savefig(os.path.join(m_yolu, '2_roc_curves.png')); plt.close()

    # 3. Precision-Recall
    plt.figure(figsize=(8, 6))
    for i in range(3):
        p, r, _ = precision_recall_curve(y_test_bin[:, i], y_prob[:, i])
        plt.plot(r, p, label=f'{target_names[i]} (AP = {average_precision_score(y_test_bin[:, i], y_prob[:, i]):.2f})')
    plt.legend(); plt.savefig(os.path.join(m_yolu, '3_pr_curves.png')); plt.close()

    # 4. Learning Curve
    train_sizes, train_scores, test_scores = learning_curve(model, X_train_s, y_train_res, cv=3, n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 5))
    plt.figure(figsize=(8, 6))
    plt.plot(train_sizes, np.mean(train_scores, axis=1), label='Train')
    plt.plot(train_sizes, np.mean(test_scores, axis=1), label='Cross-Val')
    plt.legend(); plt.savefig(os.path.join(m_yolu, '5_learning_curve.png')); plt.close()

    # 5. Feature Importance
    if hasattr(model, 'feature_importances_'):
        plt.figure(figsize=(10, 8))
        pd.Series(model.feature_importances_, index=X.columns).nlargest(15).plot(kind='barh')
        plt.tight_layout(); plt.savefig(os.path.join(m_yolu, '6_features.png')); plt.close()

    # METRİK RAPORLAMA GÜNCELLEMESİ
    report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
    performans_ozeti.append({
        "Model": isim, 
        "Accuracy": accuracy_score(y_test, y_pred),
        "F1_Weighted": f1_score(y_test, y_pred, average='weighted'),
        "Dusuk_Precision": report['Dusuk Risk']['precision'],
        "Orta_Precision": report['Orta Risk']['precision'],
        "Yuksek_Precision": report['Yuksek Risk']['precision'],
        "Yuksek_Recall": report['Yuksek Risk']['recall']
    })

ozet_df = pd.DataFrame(performans_ozeti).sort_values(by="F1_Weighted", ascending=False)
ozet_df.to_csv(os.path.join(cikti_dizini, '00_GENEL_KARSILASTIRMA_RAPORU.csv'), index=False, sep=';')
print("Analizler Tamamlandı.")