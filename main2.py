import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, confusion_matrix, roc_curve, auc, roc_auc_score)

from lr import PipelineLogisticRegression
from rf import PipelineRandomForest
from visualisasi import Visualisasi
from evaluasi import EvaluasiModel
from pengolah_data import PengolahData

st.set_page_config(
    page_title="Analisis Deteksi Kebakaran",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .judul-utama {
        font-size: 2.5rem;
        color: #FF5722;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .judul-halaman {
        font-size: 1.8rem;
        color: #2196F3;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .kartu-metrik {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #FF5722;
        margin-bottom: 1rem;
    }
    .kotak-sukses {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 5px;
        border-left: 5px solid #28a745;
    }
    .kotak-info {
        background-color: #d1ecf1;
        color: #0c5460;
        padding: 1rem;
        border-radius: 5px;
        border-left: 5px solid #17a2b8;
    }
    .stButton button {
        background-color: #FF5722;
        color: white;
        font-weight: bold;
        border-radius: 5px;
        border: none;
        padding: 0.5rem 2rem;
    }
    .stButton button:hover {
        background-color: #E64A19;
    }
    .tabel-metrik {
        background-color: white;
        border-radius: 10px;
        padding: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="judul-utama">🔥 Analisis Deteksi Kebakaran dengan RF dan LR (PCA)</h1>', unsafe_allow_html=True)
st.markdown("""
<div style='text-align: center; margin-bottom: 2rem;'>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 📊 Navigasi")
    halaman = st.radio(
        "Pilih Halaman:",
        ["📁 Upload Data", "📈 EDA & Visualisasi", "🌲 Random Forest", "📉 Logistic Regression", "📊 Perbandingan Model"]
    )
    
    st.markdown("---")
    st.markdown("### ⚙️ Parameter")
    ukuran_test = st.slider("Ukuran Split Data (ex: test_size: 0.3)", 0.1, 0.5, 0.2, 0.05)
    state_acak = st.number_input("Random State", 0, 100, 42)
    n_komponen_pca = st.slider("Jumlah Komponen PCA", 2, 10, 5)
    
    st.markdown("---")
    st.markdown("### 🔧 Pengaturan PCA")
    gunakan_pca = st.checkbox("Gunakan PCA", value=True)
    
    if st.button("🔄 Reset Semua Model"):
        if 'models' in st.session_state:
            st.session_state.models = {}
        st.session_state.pipeline_rf = None
        st.session_state.pipeline_lr = None
        st.success("✅ Semua model telah di reset!")

# Inisialisasi session state
if 'df' not in st.session_state:
    st.session_state.df = None
if 'models' not in st.session_state:
    st.session_state.models = {}
if 'pipeline_rf' not in st.session_state:
    st.session_state.pipeline_rf = None
if 'pipeline_lr' not in st.session_state:
    st.session_state.pipeline_lr = None
if 'X_train' not in st.session_state:
    st.session_state.X_train = None
if 'X_test' not in st.session_state:
    st.session_state.X_test = None
if 'y_train' not in st.session_state:
    st.session_state.y_train = None
if 'y_test' not in st.session_state:
    st.session_state.y_test = None  # INI YANG DITAMBAHKAN

if halaman == "📁 Upload Data":
    st.markdown('<h2 class="judul-halaman">📁 Upload Dataset</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        file_upload = st.file_uploader(
            "Unggah file CSV dataset deteksi kebakaran",
            type=['csv']
        )
        
        if file_upload is not None:
            try:
                df = pd.read_csv(file_upload)
                st.session_state.df = df
                
                st.success("✅ Dataset berhasil di unggah!")
                st.info(f"Shape dataset: {df.shape[0]} baris × {df.shape[1]} kolom")
                
                with st.expander("📋 Preview Data", expanded=True):
                    st.dataframe(df.head())
                    
                with st.expander("📊 Informasi Dataset"):
                    col_info1, col_info2 = st.columns(2)
                    with col_info1:
                        st.write("**Kolom dalam dataset:**")
                        for col in df.columns:
                            st.write(f"- {col}")
                    with col_info2:
                        st.write("**Statistik dasar:**")
                        st.write(f"Jumlah data: {len(df)}")
                        st.write(f"Missing values: {df.isnull().sum().sum()}")
                        st.write(f"Duplikat: {df.duplicated().sum()}")
                        if 'Fire Alarm' in df.columns:
                            fire_count = df['Fire Alarm'].sum()
                            st.write(f"Kasus kebakaran: {fire_count} ({fire_count/len(df)*100:.1f}%)")
                        
            except Exception as e:
                st.error(f"Error membaca file: {str(e)}")
        else:
            st.info("Silakan upload file CSV")
    
    with col2:
        st.markdown("### 📋 Format Dataset")
        st.markdown("""
        **Rincian:**
        - **Temperature[C]**: Suhu dalam Celsius
        - **Humidity[%]**: Kelembaban
        - **TVOC[ppb]**: Total VOC
        - **eCO2[ppm]**: CO2 equivalent
        - **Fire Alarm**: Target (0/1)
        
        **Kolom opsional:**
        - Raw H2, Raw Ethanol
        - PM1.0, PM2.5
        - NC0.5, NC1.0, NC2.5
        """)

elif halaman == "📈 EDA & Visualisasi":
    st.markdown('<h2 class="judul-halaman">📈 Exploratory Data Analysis</h2>', unsafe_allow_html=True)
    
    if st.session_state.df is None:
        st.warning("⚠️ Silakan upload dataset terlebih dahulu di halaman 'Upload Data'!")
    else:
        df = st.session_state.df
        
        tab1, tab2, tab3 = st.tabs(["📋 Overview", "📊 Distribusi", "📈 Korelasi"])
        
        with tab1:
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Samples", df.shape[0])
            with col2:
                st.metric("Total Features", df.shape[1])
            with col3:
                st.metric("Jumlah Missing Values", df.isnull().sum().sum())
            with col4:
                if 'Fire Alarm' in df.columns:
                    fire_count = df['Fire Alarm'].sum()
                    st.metric("Fire Cases", f"{fire_count} ({fire_count/len(df)*100:.1f}%)")
            
            st.markdown("### 📊 Statistik Deskriptif")
            st.dataframe(df.describe())
            
            if 'Fire Alarm' in df.columns:
                st.markdown("### 🔥 Distribusi Target")
                col1, col2 = st.columns(2)
                with col1:
                    fig = px.pie(df, names='Fire Alarm', 
                                title='Distribusi Fire Alarm',
                                color='Fire Alarm',
                                color_discrete_map={0: 'blue', 1: 'red'})
                    st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols:
                fitur_plot = st.selectbox("Pilih fitur untuk visualisasi", numeric_cols)
                fig = Visualisasi.buat_distribusi(df, fitur_plot)
                st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            fig = Visualisasi.buat_heatmap_korelasi(df)
            if fig:
                st.plotly_chart(fig, use_container_width=True)

elif halaman == "🌲 Random Forest":
    st.markdown('<h2 class="judul-halaman">🌲 Random Forest Classifier dengan Pipeline</h2>', unsafe_allow_html=True)
    
    if st.session_state.df is None:
        st.warning("⚠️ Silakan upload dataset terlebih dahulu di halaman 'Upload Data'!")
    else:
        df = st.session_state.df
        
        if 'Fire Alarm' not in df.columns:
            st.error("Dataset harus memiliki kolom 'Fire Alarm' sebagai target!")
        else:
            X_train, X_test, y_train, y_test = PengolahData.siapkan_data(st.session_state.df, ukuran_test, state_acak)
            
            # SIMPAN DATA KE SESSION STATE
            st.session_state.X_train = X_train
            st.session_state.X_test = X_test
            st.session_state.y_train = y_train
            st.session_state.y_test = y_test  # INI YANG DITAMBAHKAN
            
            if X_train is None:
                st.error("Gagal mempersiapkan data!")
                st.stop()
            
            st.info(f"**Data Info:** Train: {X_train.shape[0]} samples, {X_train.shape[1]} features | Test: {X_test.shape[0]} samples")
            
            st.markdown("### ⚙️ Parameter Random Forest (Menggunakan Entropy)")
            
            col1, col2 = st.columns(2)
            with col1:
                n_estimators = st.slider(
                    "**Jumlah Pohon (n_estimators)** ⭐", 
                    10, 500, 100, 10
                )
                max_depth = st.slider(
                    "**Kedalaman Maksimum (max_depth)** ⭐", 
                    2, 50, 10, 1
                )
            
            with col2:
                min_samples_split = st.slider(
                    "**Min Samples Split**", 
                    2, 20, 2, 1
                )
                min_samples_leaf = st.slider(
                    "**Min Samples Leaf**", 
                    1, 10, 1, 1
                )
            
            with st.expander("⚡ Parameter Tambahan", expanded=False):
                col1, col2 = st.columns(2)
                with col1:
                    max_features = st.selectbox(
                        "**Max Features**",
                        ["sqrt", "log2", None],
                        format_func=lambda x: "sqrt" if x == "sqrt" else "log2" if x == "log2" else "all features"
                    )
                with col2:
                    bootstrap = st.checkbox(
                        "**Bootstrap Sampling**",
                        value=True
                    )
            
            st.info("**Criterion sudah di-set ke 'entropy'**")
            
            st.markdown("### 🔧 Pengaturan Pipeline")
            col_pca1, col_pca2 = st.columns(2)
            with col_pca1:
                pca_aktif = st.checkbox("Aktifkan PCA dalam Pipeline", value=gunakan_pca)
                if pca_aktif:
                    n_komponen = st.slider("**Komponen PCA**", 2, min(20, X_train.shape[1]), n_komponen_pca, 1)
            
            if st.button("🚀 Train Random Forest", type="primary"):
                with st.spinner("otw gan..."):
                    import time
                    start_time = time.time()
                    
                    try:
                        params_rf = {
                            'n_estimators': n_estimators,
                            'max_depth': max_depth if max_depth > 0 else None,
                            'min_samples_split': min_samples_split,
                            'min_samples_leaf': min_samples_leaf,
                            'bootstrap': bootstrap,
                            'random_state': state_acak,
                            'n_jobs': -1,
                            'verbose': 0
                        }
                        
                        if max_features:
                            params_rf['max_features'] = max_features
                        
                        pipeline_rf = PipelineRandomForest()
                        pipeline_rf.bangun_pipeline(params_rf, pca_aktif, n_komponen if pca_aktif else None, state_acak)
                        pipeline_rf.latih(X_train, y_train)
                        y_pred, y_pred_proba = pipeline_rf.prediksi(X_test)
                        
                        training_time = time.time() - start_time
                        
                        metrik = EvaluasiModel.hitung_metrik(y_test, y_pred, y_pred_proba)
                        
                        pca_info = None
                        if pca_aktif and hasattr(pipeline_rf.pipeline.named_steps.get('pca', None), 'explained_variance_ratio_'):
                            pca_model = pipeline_rf.pipeline.named_steps['pca']
                            pca_info = {
                                'explained_variance': pca_model.explained_variance_ratio_,
                                'total_variance': np.sum(pca_model.explained_variance_ratio_)
                            }
                        
                        st.session_state.models['RandomForest'] = {
                            'pipeline': pipeline_rf.pipeline,
                            'y_pred': y_pred,
                            'y_pred_proba': y_pred_proba,
                            'use_pca': pca_aktif,
                            'n_components': n_komponen if pca_aktif else None,
                            'params': params_rf,
                            'pca_info': pca_info,
                            'metrics': metrik,
                            'training_time': training_time
                        }
                        
                        st.success(f"✅ RF berhasil di train dalam waktu {training_time:.2f} detik!")
                        
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
                        st.stop()
                
                rf_data = st.session_state.models['RandomForest']
                
                st.markdown("### 📊 Metrik")
                EvaluasiModel.tampilkan_metrik(rf_data['metrics'])
                
                st.markdown("### 🔧 Informasi")
                col_info1, col_info2 = st.columns(2)
                with col_info1:
                    st.write("**Pipeline:**")
                    for i, (name, step) in enumerate(rf_data['pipeline'].named_steps.items()):
                        st.write(f"{i+1}. **{name}**: {type(step).__name__}")
                
                if rf_data['use_pca'] and rf_data['pca_info']:
                    st.markdown("### 📊 Informasi PCA")
                    col_pca1, col_pca2 = st.columns(2)
                    with col_pca1:
                        st.write("**Keterangan:**")
                        for i, var in enumerate(rf_data['pca_info']['explained_variance']):
                            st.write(f"PC{i+1}: {var*100:.2f}%")
                    with col_pca2:
                        st.metric("**Total**", f"{rf_data['pca_info']['total_variance']*100:.2f}%")
                
                st.markdown("### 📈 Visualisasi Confusion Matrix")
                fig = Visualisasi.buat_confusion_matrix(y_test, y_pred)
                st.plotly_chart(fig, use_container_width=True)
                
                st.markdown("### 📋 Classification Report")
                EvaluasiModel.buat_tabel_classification_report(y_test, y_pred)
                
                st.markdown("### 📉 Grafik ROC")
                fig = Visualisasi.buat_roc_curve(y_test, y_pred_proba)
                st.plotly_chart(fig, use_container_width=True)
            
            elif 'RandomForest' in st.session_state.models:
                rf_data = st.session_state.models['RandomForest']
                
                st.info("ℹ️ Random Forest (entropy) model sudah ditrained. Ubah parameter di atas dan klik train untuk model baru.")
                
                st.markdown("### 📊 Model Saat Ini")
                col1, col2, col3, col4, col5 = st.columns(5)
                with col1:
                    st.metric("Accuracy", f"{rf_data['metrics']['akurasi']:.4f}")
                with col2:
                    st.metric("Precision", f"{rf_data['metrics']['presisi']:.4f}")
                with col3:
                    st.metric("Recall", f"{rf_data['metrics']['recall']:.4f}")
                with col4:
                    st.metric("F1-Score", f"{rf_data['metrics']['f1_score']:.4f}")
                with col5:
                    st.metric("Waktu Komputasi", f"{rf_data['training_time']:.2f}s")

elif halaman == "📉 Logistic Regression":
    st.markdown('<h2 class="judul-halaman">📉 Logistic Regression dengan Pipeline</h2>', unsafe_allow_html=True)
    
    if st.session_state.df is None:
        st.warning("⚠️ Silakan upload dataset terlebih dahulu di halaman 'Upload Data'!")
    else:
        df = st.session_state.df
        
        if 'Fire Alarm' not in df.columns:
            st.error("Dataset harus memiliki kolom 'Fire Alarm' sebagai target!")
        else:
            X_train, X_test, y_train, y_test = PengolahData.siapkan_data(st.session_state.df, ukuran_test, state_acak)
            
            # SIMPAN DATA KE SESSION STATE
            st.session_state.X_train = X_train
            st.session_state.X_test = X_test
            st.session_state.y_train = y_train
            st.session_state.y_test = y_test  # INI YANG DITAMBAHKAN
            
            if X_train is None:
                st.error("Gagal mempersiapkan data!")
                st.stop()
            
            st.info(f"**Data Info:** Train: {X_train.shape[0]} samples, {X_train.shape[1]} features | Test: {X_test.shape[0]} samples")
            
            st.markdown("### ⚙️ Parameter Logistic Regression")
            
            col1, col2 = st.columns(2)
            with col1:
                C = st.slider(
                    "**C (Inverse Regularization)** ⭐", 
                    0.001, 10.0, 1.0, 0.001,
                    format="%.3f"
                )
                penalty = st.selectbox(
                    "**Jenis Regularisasi (penalty)** ⭐", 
                    ['l2', 'l1', 'none']
                )
            
            with col2:
                solver = st.selectbox(
                    "**Algoritma Solver**", 
                    ['lbfgs', 'liblinear', 'saga']
                )
                max_iter = st.slider(
                    "**Max Iterations**", 
                    100, 2000, 100, 100
                )
            
            with st.expander("⚡ Parameter Tambahan", expanded=False):
                col1, col2 = st.columns(2)
                with col1:
                    class_weight = st.selectbox(
                        "**Class Weight**", 
                        [None, 'balanced']
                    )
                with col2:
                    fit_intercept = st.checkbox(
                        "**Fit Intercept**", 
                        value=True
                    )
            
            st.markdown("### 🔧 Pengaturan Pipeline")
            col_pca1, col_pca2 = st.columns(2)
            with col_pca1:
                pca_aktif = st.checkbox("Aktifkan PCA dalam Pipeline", value=gunakan_pca, key="lr_pca")
                if pca_aktif:
                    n_komponen = st.slider("**Komponen PCA**", 2, min(20, X_train.shape[1]), n_komponen_pca, 1, key="lr_ncomp")
            
            if st.button("🚀 Train Logistic Regression", type="primary"):
                with st.spinner("otw gan..."):
                    import time
                    start_time = time.time()
                    
                    try:
                        lr_params = {
                            'C': C,
                            'penalty': penalty,
                            'solver': solver,
                            'max_iter': max_iter,
                            'random_state': state_acak,
                            'fit_intercept': fit_intercept
                        }
                        
                        if penalty == 'l1' and solver not in ['liblinear', 'saga']:
                            lr_params['solver'] = 'liblinear'
                        elif penalty == 'none':
                            lr_params['penalty'] = None
                        
                        if class_weight:
                            lr_params['class_weight'] = class_weight
                        
                        pipeline_lr = PipelineLogisticRegression()
                        pipeline_lr.bangun_pipeline(lr_params, pca_aktif, n_komponen if pca_aktif else None, state_acak)
                        pipeline_lr.latih(X_train, y_train)
                        y_pred, y_pred_proba = pipeline_lr.prediksi(X_test)
                        
                        training_time = time.time() - start_time
                        
                        metrik = EvaluasiModel.hitung_metrik(y_test, y_pred, y_pred_proba)
                        
                        pca_info = None
                        if pca_aktif and hasattr(pipeline_lr.pipeline.named_steps.get('pca', None), 'explained_variance_ratio_'):
                            pca_model = pipeline_lr.pipeline.named_steps['pca']
                            pca_info = {
                                'explained_variance': pca_model.explained_variance_ratio_,
                                'total_variance': np.sum(pca_model.explained_variance_ratio_)
                            }
                        
                        st.session_state.models['LogisticRegression'] = {
                            'pipeline': pipeline_lr.pipeline,
                            'y_pred': y_pred,
                            'y_pred_proba': y_pred_proba,
                            'use_pca': pca_aktif,
                            'n_components': n_komponen if pca_aktif else None,
                            'params': lr_params,
                            'pca_info': pca_info,
                            'metrics': metrik,
                            'training_time': training_time
                        }
                        
                        st.success(f"✅ LR berhasil di train dalam waktu {training_time:.2f} detik!")
                        
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
                        st.stop()
                
                lr_data = st.session_state.models['LogisticRegression']
                
                st.markdown("### 📊 Metrik")
                EvaluasiModel.tampilkan_metrik(lr_data['metrics'])
                
                st.markdown("### 🔧 Informasi")
                col_info1, col_info2 = st.columns(2)
                with col_info1:
                    st.write("**Pipeline:**")
                    for i, (name, step) in enumerate(lr_data['pipeline'].named_steps.items()):
                        st.write(f"{i+1}. **{name}**: {type(step).__name__}")
                
                if lr_data['use_pca'] and lr_data['pca_info']:
                    st.markdown("### 📊 Informasi PCA: ")
                    col_pca1, col_pca2 = st.columns(2)
                    with col_pca1:
                        st.write("**Keterangan:**")
                        for i, var in enumerate(lr_data['pca_info']['explained_variance']):
                            st.write(f"PC{i+1}: {var*100:.2f}%")
                    with col_pca2:
                        st.metric("**Total **", f"{lr_data['pca_info']['total_variance']*100:.2f}%")
                
                st.markdown("### 📈 Visualisasi Confusion Matrix")
                fig = Visualisasi.buat_confusion_matrix(y_test, y_pred)
                st.plotly_chart(fig, use_container_width=True)
                
                st.markdown("### 📋 Classification Report")
                EvaluasiModel.buat_tabel_classification_report(y_test, y_pred)
                
                st.markdown("### 📉 Grafik ROC")
                fig = Visualisasi.buat_roc_curve(y_test, y_pred_proba)
                st.plotly_chart(fig, use_container_width=True)
            
            elif 'LogisticRegression' in st.session_state.models:
                lr_data = st.session_state.models['LogisticRegression']
                
                st.info("ℹ️ Logistic Regression model sudah ditrained. Ubah parameter di atas dan klik train untuk model baru.")
                
                st.markdown("### 📊 Model Saat Ini")
                col1, col2, col3, col4, col5 = st.columns(5)
                with col1:
                    st.metric("Accuracy", f"{lr_data['metrics']['akurasi']:.4f}")
                with col2:
                    st.metric("Precision", f"{lr_data['metrics']['presisi']:.4f}")
                with col3:
                    st.metric("Recall", f"{lr_data['metrics']['recall']:.4f}")
                with col4:
                    st.metric("F1-Score", f"{lr_data['metrics']['f1_score']:.4f}")
                with col5:
                    st.metric("Waktu Komputasi", f"{lr_data['training_time']:.2f}s")

elif halaman == "📊 Perbandingan Model":
    st.markdown('<h2 class="judul-halaman">📊 Perbandingan Model</h2>', unsafe_allow_html=True)
    
    if not st.session_state.models:
        st.warning("⚠️ Silakan train model terlebih dahulu di halaman Random Forest dan Logistic Regression!")
    else:
        data_metrik = []
        
        for nama_model, data_model in st.session_state.models.items():
            if 'metrics' in data_model:
                metrik_model = {
                    'Model': nama_model,
                    'Criterion/Reg': 'Entropy' if nama_model == 'RandomForest' else f'C={data_model["params"]["C"]}',
                    'Pipeline': f"Scaler → {'PCA → ' if data_model['use_pca'] else ''}{'RF' if nama_model == 'RandomForest' else 'LR'}",
                    'PCA Used': 'Ya' if data_model.get('use_pca', False) else 'Tidak',
                    'PCA Components': data_model.get('n_components', 'N/A'),
                    'Accuracy': data_model['metrics']['akurasi'],
                    'Precision': data_model['metrics']['presisi'],
                    'Recall': data_model['metrics']['recall'],
                    'F1-Score': data_model['metrics']['f1_score'],
                    'AUC': data_model['metrics'].get('auc', 0),
                    'Waktu Komputasi (s)': data_model.get('training_time', 0)
                }
                
                data_metrik.append(metrik_model)
        
        if data_metrik:
            df_metrik = pd.DataFrame(data_metrik)
            
            st.markdown("### 📈 Metrik")
            
            kolom_numerik = [col for col in df_metrik.columns if col not in ['Model', 'Criterion/Reg', 'Pipeline', 'PCA Used', 'PCA Components']]
            format_dict = {col: '{:.4f}' for col in kolom_numerik if col != 'Waktu Komputasi (s)'}
            format_dict['Waktu Komputasi (s)'] = '{:.2f}'
            
            styled_df = df_metrik.style.format(format_dict)\
                                       .background_gradient(subset=['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC'], 
                                                          cmap='YlOrRd')\
                                       .background_gradient(subset=['Waktu Komputasi (s)'], 
                                                          cmap='Blues')
            st.dataframe(styled_df)
            
            st.markdown("### 📊 Hasil Komparasi")
            
            metrik_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC']
            
            fig = make_subplots(
                rows=2, cols=3,
                subplot_titles=metrik_plot,
                horizontal_spacing=0.15,
                vertical_spacing=0.2
            )
            
            posisi = [(1,1), (1,2), (1,3), (2,1), (2,2)]
            warna = {'RandomForest': '#FF5722', 'LogisticRegression': '#2196F3'}
            
            for i, (metrik, pos) in enumerate(zip(metrik_plot, posisi)):
                for nama_model in df_metrik['Model'].unique():
                    metrik_model = df_metrik[df_metrik['Model'] == nama_model]
                    if not metrik_model.empty:
                        fig.add_trace(
                            go.Bar(x=[nama_model], y=[metrik_model[metrik].values[0]], 
                                  name=nama_model,
                                  text=[f'{metrik_model[metrik].values[0]:.4f}'],
                                  textposition='auto',
                                  marker_color=warna.get(nama_model, 'gray'),
                                  showlegend=(i==0)),
                            row=pos[0], col=pos[1]
                        )
            
            fig.update_layout(height=600, showlegend=True)
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("### 📉 Komparasi Grafik ROC")
            fig = go.Figure()
            
            # PERIKSA APAKAH y_test ADA DI SESSION STATE
            if hasattr(st.session_state, 'y_test') and st.session_state.y_test is not None:
                for nama_model, data_model in st.session_state.models.items():
                    if 'y_pred_proba' in data_model:
                        try:
                            fpr, tpr, _ = roc_curve(st.session_state.y_test, data_model['y_pred_proba'])
                            roc_auc = auc(fpr, tpr)
                            fig.add_trace(go.Scatter(x=fpr, y=tpr,
                                                   mode='lines',
                                                   name=f'{nama_model} (AUC = {roc_auc:.3f})',
                                                   line=dict(color=warna.get(nama_model, 'gray'), width=3)))
                        except Exception as e:
                            st.warning(f"Tidak dapat membuat ROC curve untuk {nama_model}: {str(e)}")
            else:
                st.warning("⚠️ Tidak ada data y_test yang tersedia. Silakan train model terlebih dahulu.")
                st.info("y_test hanya akan tersedia setelah Anda melakukan training di halaman Random Forest atau Logistic Regression.")
                # Coba gunakan y_test dari salah satu model yang sudah ditrain
                for nama_model, data_model in st.session_state.models.items():
                    if 'y_pred_proba' in data_model:
                        # Gunakan y_test dari data split yang disimpan di session state saat training
                        st.info(f"Mencoba menggunakan y_test dari model {nama_model}...")
            
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1],
                                   mode='lines',
                                   name='Random',
                                   line=dict(dash='dash', color='gray')))
            
            fig.update_layout(title='Komparasi Grafik ROC',
                             xaxis_title='False Positive Rate',
                             yaxis_title='True Positive Rate',
                             height=500)
            st.plotly_chart(fig, use_container_width=True)
            
            # Tampilkan classification report untuk semua model
            st.markdown("### 📋 Komparasi Classification Report")
            
            for nama_model, data_model in st.session_state.models.items():
                if 'y_pred' in data_model and hasattr(st.session_state, 'y_test') and st.session_state.y_test is not None:
                    with st.expander(f"📊 Komparasi Classification Report - {nama_model}", expanded=False):
                        EvaluasiModel.buat_tabel_classification_report(st.session_state.y_test, data_model['y_pred'])
            
            if 'F1-Score' in df_metrik.columns:
                idx_terbaik = df_metrik['F1-Score'].idxmax()
                model_terbaik = df_metrik.loc[idx_terbaik, 'Model']
                f1_terbaik = df_metrik.loc[idx_terbaik, 'F1-Score']
                
                st.markdown(f"""
                <div class="kotak-sukses">
                    <h4>🎯 Rekomendasi Model Terbaik</h4>
                    <p>Berdasarkan F1-Score, model <strong>{model_terbaik}</strong> memberikan performa terbaik.</p>
                    <p>F1-Score: <strong>{f1_terbaik:.4f}</strong> | Accuracy: <strong>{df_metrik.loc[idx_terbaik, 'Accuracy']:.4f}</strong></p>
                    <p>Pipeline: <strong>{df_metrik.loc[idx_terbaik, 'Pipeline']}</strong></p>
                </div>
                """, unsafe_allow_html=True)

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; font-size: 0.9rem;'>
    <p>© 2026 - Aldi (09021382025) </p>
</div>
""", unsafe_allow_html=True)
