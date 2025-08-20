import pandas as pd

# Load file Excel
df = pd.read_excel("students_dropout_academic_success.xlsx")

# Tampilkan distribusi awal
print("Distribusi Awal Target:")
print(df["target"].value_counts())

# Filter hanya yang Dropout & Graduate
df_cleaned = df[df["target"].isin(["Dropout", "Graduate"])].copy()

# Mapping target: Dropout = 1, Graduate = 0
df_cleaned["target"] = df_cleaned["target"].map({"Dropout": 1, "Graduate": 0})

# Hapus baris dengan missing value
df_cleaned.dropna(inplace=True)

# Tampilkan distribusi setelah bersih
print("\nDistribusi Setelah Dibersihkan:")
print(df_cleaned["target"].value_counts())

# Simpan ke Excel baru
df_cleaned.to_excel("cleaned_dropout_dataset.xlsx", index=False)
print("\n✅ Dataset berhasil disimpan sebagai 'cleaned_dropout_dataset.xlsx'")
