import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression


st.set_page_config(layout="wide", page_title="Dashboard Prediksi Harga Buku")


st.title("📚 Dashboard Analisis & Prediksi Harga Buku")
st.markdown("---")


@st.cache_data
def load_data():
    return pd.read_csv('dataset_buku_ecommerce.csv')

df = load_data()


st.sidebar.header("Navigasi Panel")
menu = st.sidebar.radio("Pilih Tampilan:", ["Ringkasan Data", "Visualisasi EDA", "Kalkulator Prediksi"])


if menu == "Ringkasan Data":
    st.subheader("Tabel Data Katalog Buku")
    st.write("Menampilkan 1000 baris data yang diekstrak menggunakan metode Web Scraping dari Books to Scrape.")
    st.dataframe(df, use_container_width=True)


elif menu == "Visualisasi EDA":
    st.subheader("Visualisasi Hubungan Rating Bintang dan Harga")
    st.write("Grafik regresi di bawah ini menunjukkan sebaran data asli beserta garis tren prediksinya.")
    
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.regplot(x='Rating_Bintang', y='Harga_Poundsterling', data=df, ax=ax, scatter_kws={'alpha':0.5}, color='orange')
    ax.set_xlabel("Rating Bintang (1-5)")
    ax.set_ylabel("Harga Buku (£)")
    
    st.pyplot(fig)


elif menu == "Kalkulator Prediksi":
    st.subheader("Mesin Prediksi Regresi Linier")
    st.write("Geser *slider* rating di bawah ini untuk melihat estimasi harga rata-rata buku.")
    
    
    X = df[['Rating_Bintang']]
    y = df['Harga_Poundsterling']
    model = LinearRegression()
    model.fit(X, y)
    
    input_rating = st.slider("Tentukan Rating Bintang:", min_value=1, max_value=5, value=3)
    prediksi = model.predict([[input_rating]])
    
   
    st.success(f"📈 Estimasi Harga Ideal untuk Buku Bintang {input_rating}: £ {prediksi[0]:.2f}")
