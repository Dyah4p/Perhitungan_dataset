import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import shap
import joblib
import warnings

warnings.filterwarnings("ignore")

# STEP 1: LOAD CLEANED DATA
df = pd.read_excel("cleaned_dropout_dataset.xlsx")

# Cek distribusi target
print("\U0001F4CA Distribusi Target Sebelum SMOTE:")
print(df["target"].value_counts())

# STEP 2: SPLIT FITUR DAN TARGET
X = df.drop(columns=["target"])
y = df["target"]

# STEP 3: SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# Cek distribusi setelah SMOTE
print("\n\U0001F4CA Distribusi Target Setelah SMOTE:")
print(pd.Series(y_resampled).value_counts())

# STEP 4: SPLIT TRAIN-TEST
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.2, random_state=42
)

# STEP 5: TRAINING MODEL RANDOM FOREST
print("\n\U0001F916 Melatih Model Random Forest...")
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)

# Simpan model dan nama fitur
joblib.dump(rf, "dropout_rf_model.pkl")
joblib.dump(X.columns.tolist(), "dropout_features.pkl")
print("✅ Model Random Forest dan nama fitur berhasil disimpan!")

# STEP 6: EVALUASI MODEL
print("\n\U0001F4C8 Evaluasi Model Random Forest:")
y_pred = rf.predict(X_test)
acc = accuracy_score(y_test, y_pred) * 100
report = classification_report(y_test, y_pred, output_dict=True)

print(f"Akurasi     : {acc:.2f}%")
print(f"Recall (DO) : {report['1']['recall'] * 100:.2f}%")
print(f"Precision   : {report['1']['precision'] * 100:.2f}%")
print(f"F1-Score    : {report['1']['f1-score'] * 100:.2f}%\n")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Plot dan Simpan Grafik Kinerja
metrics = {
    "Accuracy": acc,
    "Recall (Dropout)": report['1']['recall'] * 100,
    "Precision (Dropout)": report['1']['precision'] * 100,
    "F1-Score (Dropout)": report['1']['f1-score'] * 100,
}

plt.figure(figsize=(10, 6))
sns.barplot(x=list(metrics.keys()), y=list(metrics.values()), palette="viridis")
plt.title("Kinerja Model Random Forest", fontsize=16)
plt.ylabel("Persentase (%)", fontsize=12)
plt.ylim(0, 100)
for index, value in enumerate(list(metrics.values())):
    plt.text(index, value + 1, f"{value:.2f}%", ha='center', va='bottom', fontsize=10)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.savefig("model_performance.png")
plt.close()
print("✅ Grafik kinerja model berhasil disimpan sebagai 'model_performance.png'!")

# STEP 7: SHAP SUMMARY (BAR 1D)
print("\n\U0001F50D SHAP Feature Importance (Top 15 Fitur Paling Berpengaruh):")
explainer = shap.Explainer(rf, X_train)
shap_values = explainer(X_test)

# Ambil SHAP value untuk class 1 (Dropout) jika multi-class
if isinstance(shap_values.values[0][0], np.ndarray):
    shap_array = shap_values.values[:, :, 1]
else:
    shap_array = shap_values.values

# Hitung nilai mean absolute SHAP
mean_shap = np.abs(shap_array).mean(axis=0)
shap_df = pd.DataFrame({
    'Fitur': X_test.columns,
    'SHAP Importance': mean_shap
}).sort_values(by='SHAP Importance', ascending=False)

# Tampilkan top 15
print(shap_df.head(15))

# Plot dan Simpan SHAP Summary Plot
plt.figure(figsize=(12, 8))
# Menggunakan plot barh karena lebih cocok untuk banyak fitur
shap.summary_plot(shap_values, X_test, plot_type="bar", show=False, class_names=["Lulus", "Dropout"])
plt.title("SHAP Feature Importance (Bar Plot)", fontsize=16)
plt.tight_layout()
plt.savefig("shap_summary_barplot.png")
plt.close()
print("✅ Grafik SHAP summary bar plot berhasil disimpan sebagai 'shap_summary_barplot.png'!")

plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_test, show=False, class_names=["Lulus", "Dropout"])
plt.title("SHAP Summary Plot (Dots)", fontsize=16)
plt.tight_layout()
plt.savefig("shap_summary_dots.png")
plt.close()
print("✅ Grafik SHAP summary dots plot berhasil disimpan sebagai 'shap_summary_dots.png'!")