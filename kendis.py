import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


sns.set(style="whitegrid")
plt.rcParams["figure.figsize"] = (6,4)


df = pd.read_csv("kelulusan_mahasiswa.csv")
print("Info Dataset:")
print(df.info())
print("\nData Awal:")
print(df.head())


print("\nCek Missing Value:")
print(df.isnull().sum())


df = df.drop_duplicates()

# Boxplot untuk cek outlier di IPK
sns.boxplot(x=df['IPK'])
plt.title("Boxplot IPK")
plt.show()


print("\nStatistik Deskriptif:")
print(df.describe())


sns.histplot(df['IPK'], bins=10, kde=True)
plt.title("Distribusi IPK")
plt.show()

sns.scatterplot(x='IPK', y='Waktu_Belajar_Jam', data=df, hue='Lulus', palette="Set1")
plt.title("IPK vs Waktu Belajar (warna = Lulus)")
plt.show()

# Heatmap korelasi
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Korelasi Antar Fitur")
plt.show()


df['Rasio_Absensi'] = df['Jumlah_Absensi'] / 14
df['IPK_x_Study'] = df['IPK'] * df['Waktu_Belajar_Jam']

# Simpan hasil ke file baru
df.to_csv("processed_kelulusan.csv", index=False)
print("\nDataset setelah feature engineering disimpan ke processed_kelulusan.csv")


X = df.drop('Lulus', axis=1)
y = df['Lulus']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

print("\nUkuran dataset:")
print("Train:", X_train.shape)
print("Test:", X_test.shape)