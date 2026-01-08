import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, confusion_matrix, roc_auc_score)

class EvaluasiModel:
    @staticmethod
    def hitung_metrik(y_true, y_pred, y_pred_proba):
        return {
            'akurasi': accuracy_score(y_true, y_pred),
            'presisi': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'f1_score': f1_score(y_true, y_pred),
            'auc': roc_auc_score(y_true, y_pred_proba)
        }
    
    @staticmethod
    def tampilkan_metrik(metrik):
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            st.metric("**Akurasi**", f"{metrik['akurasi']:.4f}")
        with col2:
            st.metric("**Presisi**", f"{metrik['presisi']:.4f}")
        with col3:
            st.metric("**Recall**", f"{metrik['recall']:.4f}")
        with col4:
            st.metric("**F1-Score**", f"{metrik['f1_score']:.4f}")
        with col5:
            st.metric("**AUC**", f"{metrik['auc']:.4f}")
    
    @staticmethod
    def buat_tabel_classification_report(y_true, y_pred):
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        accuracy = accuracy_score(y_true, y_pred)
        precision_0 = tn / (tn + fn) if (tn + fn) > 0 else 0
        precision_1 = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall_0 = tn / (tn + fp) if (tn + fp) > 0 else 0
        recall_1 = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_0 = 2 * (precision_0 * recall_0) / (precision_0 + recall_0) if (precision_0 + recall_0) > 0 else 0
        f1_1 = 2 * (precision_1 * recall_1) / (precision_1 + recall_1) if (precision_1 + recall_1) > 0 else 0
        
        support_0 = np.sum(y_true == 0)
        support_1 = np.sum(y_true == 1)
        total_support = len(y_true)
        
        report_data = {
            'Kelas': ['0 (Tidak Ada Api)', '1 (Ada Api)', 'Accuracy', 'Macro Avg', 'Weighted Avg'],
            'Precision': [
                f"{precision_0:.4f}",
                f"{precision_1:.4f}",
                f"{accuracy:.4f}",
                f"{(precision_0 + precision_1)/2:.4f}",
                f"{(precision_0 * support_0 + precision_1 * support_1)/total_support:.4f}"
            ],
            'Recall': [
                f"{recall_0:.4f}",
                f"{recall_1:.4f}",
                '',
                f"{(recall_0 + recall_1)/2:.4f}",
                f"{(recall_0 * support_0 + recall_1 * support_1)/total_support:.4f}"
            ],
            'F1-Score': [
                f"{f1_0:.4f}",
                f"{f1_1:.4f}",
                '',
                f"{(f1_0 + f1_1)/2:.4f}",
                f"{(f1_0 * support_0 + f1_1 * support_1)/total_support:.4f}"
            ],
            'Support': [
                f"{support_0}",
                f"{support_1}",
                f"{total_support}",
                f"{total_support}",
                f"{total_support}"
            ]
        }
        
        df_report = pd.DataFrame(report_data)
        
        st.markdown("#### 📊 Confusion Matrix Details")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("True Negative (TN)", tn)
        with col2:
            st.metric("False Positive (FP)", fp)
        with col3:
            st.metric("False Negative (FN)", fn)
        with col4:
            st.metric("True Positive (TP)", tp)
        
        st.markdown("#### 📈 Classification Report")
        
        def highlight_rows(row):
            if row['Kelas'] == 'Accuracy':
                return ['background-color: #e8f5e9'] * len(row)
            elif 'Avg' in row['Kelas']:
                return ['background-color: #f0f7ff'] * len(row)
            else:
                return [''] * len(row)
        
        styled_df = df_report.style.apply(highlight_rows, axis=1)\
                                  .set_properties(**{'text-align': 'center'})\
                                  .set_table_styles([
                                      {'selector': 'th', 'props': [('background-color', '#f8f9fa'), 
                                                                  ('font-weight', 'bold'),
                                                                  ('text-align', 'center')]},
                                      {'selector': 'td', 'props': [('padding', '8px')]}
                                  ])
        
        st.dataframe(styled_df, use_container_width=True)
        
        st.markdown("""
        <div class="kotak-info">
        <h5>📝 Interpretasi:</h5>
        <ul>
            <li><strong>Precision</strong>: Dari semua yang diprediksi positif, berapa persen yang benar positif</li>
            <li><strong>Recall</strong>: Dari semua yang sebenarnya positif, berapa persen yang terdeteksi</li>
            <li><strong>F1-Score</strong>: Rata-rata harmonik dari precision dan recall</li>
            <li><strong>Support</strong>: Jumlah sampel pada setiap kelas</li>
            <li><strong>Macro Avg</strong>: Rata-rata sederhana dari semua kelas</li>
            <li><strong>Weighted Avg</strong>: Rata-rata terbobot berdasarkan jumlah sampel</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)