import streamlit as st
import numpy as np
import tensorflow as tf
import re # Kita tambahkan 're' untuk membersihkan teks
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, SimpleRNN, LSTM, GRU, Bidirectional, Embedding
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt

# -----------------------------------------------
# 🧠 BAGIAN LOGIKA (OTAK) - VERSI LEVEL KATA
# -----------------------------------------------

# Fungsi untuk membersihkan dan memproses data teks (level KATA)
# Kita cache data ini agar tidak diproses ulang setiap kali
@st.cache_data
def preprocess_data(text_data):
    st.info("Memulai preprocessing data teks...")
    # 1. Bersihkan teks
    lines = text_data.split('\n')
    cleaned_lines = []
    for line in lines:
        line = line.lower() # Ubah ke lowercase
        line = re.sub(r'[^\w\s]', '', line) # Hapus tanda baca
        if line:
            cleaned_lines.append(line)

    # 2. Tokenisasi (level KATA)
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(cleaned_lines)
    total_words = len(tokenizer.word_index) + 1

    # 3. Membuat sequences (urutan kata)
    input_sequences = []
    for line in cleaned_lines:
        token_list = tokenizer.texts_to_sequences([line])[0]
        # Buat n-grams (urutan per KATA)
        for i in range(1, len(token_list)):
            n_gram_sequence = token_list[:i+1]
            input_sequences.append(n_gram_sequence)

    # 4. Padding
    max_sequence_len = max([len(x) for x in input_sequences])
    padded_sequences = pad_sequences(input_sequences, maxlen=max_sequence_len, padding='pre')

    # 5. Pisahkan X dan y
    X = padded_sequences[:, :-1]
    y = padded_sequences[:, -1]

    # 6. One-hot encoding untuk y
    y = to_categorical(y, num_classes=total_words)
    
    st.info("Preprocessing selesai.")
    return X, y, max_sequence_len, total_words, tokenizer

# Fungsi untuk membuat arsitektur model
# Kita cache model ini agar tidak dibuat ulang
@st.cache_resource
def create_model(model_pilihan, max_sequence_len, total_words):
    model = Sequential()
    
    # Lapisan Embedding (Input sekarang total_words)
    model.add(Embedding(total_words, 100, input_length=max_sequence_len-1)) # Dimensi embedding 100

    # Lapisan RNN (sesuai pilihan)
    if model_pilihan == "Vanilla RNN":
        model.add(SimpleRNN(150)) # Sedikit lebih besar
    elif model_pilihan == "LSTM":
        model.add(LSTM(150))
    elif model_pilihan == "GRU":
        model.add(GRU(150))
    elif model_pilihan == "Bidirectional RNN":
        model.add(Bidirectional(LSTM(150))) # Pakai LSTM sebagai dasar

    # Lapisan Output (Output sekarang total_words)
    model.add(Dense(total_words, activation='softmax'))

    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

# Fungsi untuk generate teks
def generate_text(model, tokenizer, seed_text, max_sequence_len, n_words):
    generated_text = seed_text.lower()
    for _ in range(n_words):
        # Tokenisasi dan padding seed_text
        token_list = tokenizer.texts_to_sequences([generated_text])[0]
        padded_token_list = pad_sequences([token_list], maxlen=max_sequence_len-1, padding='pre')

        # Prediksi
        predicted_probs = model.predict(padded_token_list, verbose=0)[0]
        predicted_index = np.argmax(predicted_probs)

        # Ubah indeks kembali ke KATA
        output_word = ""
        for word, index in tokenizer.word_index.items():
            if index == predicted_index:
                output_word = word
                break
        
        # Hentikan jika model memprediksi kata yang tidak dikenal (jarang terjadi)
        if output_word == "":
            break

        generated_text += " " + output_word # Tambahkan spasi antar kata

    return generated_text

# -----------------------------------------------
# 🖥️ BAGIAN ANTARMUKA (UI)
# -----------------------------------------------

st.set_page_config(layout="wide")
st.title("💡 Text Generator (Varian RNN - Level Kata)")

# --- FASE 1: TRAINING ---
st.header("1. Training Model")

default_text = (
    "Presiden RI Prabowo Subianto mengatakan cinta terhadap negara jangan hanya diucapkan, tetapi harus dibuktikan.\n"
    "Bukti seseorang mencintai negaranya dapat diwujudkan dengan kerja keras, disiplin, rela berkorban, ketulusan melayani rakyat, serta berani membela kebenaran.\n"
    "Prabowo mengatakan, para pemuda dan pemudi Indonesia adalah harapan dan kekuatan bangsa.\n"
    "Presiden RI Prabowo Subianto memberi pesan kepada para pemuda agar tidak takut untuk bermimpi dan jangan takut gagal.\n"
    "Prabowo mengatakan, bangsa yang besar lahir dari pemuda yang berani, rela berkorban, dan mencintai bangsanya.\n"
    "Pada momentum Hari Sumpah Pemuda, Presiden RI Prabowo Subianto mengatakan perjuangan generasi muda di Indonesia masih belum selesai.\n"
    "Prabowo mengatakan, masih banyak masyarakat yang hidup dalam kesulitan."
)

data_training = st.text_area(
    "Data Training (masukkan beberapa kalimat, dipisahkan baris baru):",
    default_text,
    height=250
)

model_pilihan = st.selectbox(
    "Pilih Model:",
    ("Vanilla RNN", "LSTM", "GRU", "Bidirectional RNN")
)

# Tombol untuk melatih
if st.button("Train Model"):
    if data_training:
        with st.spinner(f"Memulai training untuk model {model_pilihan}... Ini mungkin butuh waktu beberapa menit."):
            try:
                # 1. Preprocessing (versi level KATA)
                X, y, max_len, total_words, tokenizer = preprocess_data(data_training)

                # 2. Membuat Model
                model = create_model(model_pilihan, max_len, total_words)

                # 3. Training Model (Epoch bisa lebih banyak, misal 150)
                history = model.fit(X, y, epochs=150, verbose=0)

                # 4. Membuat Plot Akurasi
                fig, ax = plt.subplots()
                ax.plot(history.history['accuracy'])
                ax.set_title(f'Akurasi Model {model_pilihan}')
                ax.set_ylabel('Accuracy')
                ax.set_xlabel('Epoch')

                # 5. Simpan semua ke Session State
                st.session_state['trained_model'] = model
                st.session_state['tokenizer'] = tokenizer
                st.session_state['max_len'] = max_len
                st.session_state['accuracy_plot'] = fig

                st.success(f"Model {model_pilihan} berhasil dilatih!")
                st.balloons()

            except Exception as e:
                st.error(f"Terjadi error saat training: {e}")
                st.exception(e) # Cetak error lengkap
    else:
        st.error("Masukkan data training terlebih dahulu.")

# --- Garis pemisah ---
st.divider()

# --- FASE 2: GENERASI ---
st.header("2. Generate Teks")

# Cek apakah model sudah dilatih
if 'trained_model' in st.session_state:

    seed_text = st.text_input("Seed Text (satu atau dua kata):", "presiden ri prabowo")

    jumlah_kata = st.slider(
        "Jumlah KATA (untuk digenerate):",
        min_value=5,
        max_value=50,
        value=20
    )

    # Tombol untuk generate
    if st.button("Generate Text"):
        with st.spinner(f"Memulai generasi dengan seed: '{seed_text}'..."):

            # Ambil semua data dari session state
            model = st.session_state['trained_model']
            tokenizer = st.session_state['tokenizer']
            max_len = st.session_state['max_len']

            # Panggil fungsi generate
            hasil_generate = generate_text(model, tokenizer, seed_text, max_len, jumlah_kata)

            st.subheader("Hasil Generate:")
            st.write(hasil_generate)

            # Tampilkan plot akurasi
            st.subheader("Grafik Akurasi Training:")
            st.pyplot(st.session_state['accuracy_plot'])

else:
    st.warning("Silakan latih model terlebih dahulu di bagian 1.")