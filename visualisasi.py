import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc

class Visualisasi:
    @staticmethod
    def buat_heatmap_korelasi(df):
        numeric_df = df.select_dtypes(include=[np.number])
        if len(numeric_df.columns) > 1:
            corr_matrix = numeric_df.corr()
            fig = px.imshow(corr_matrix,
                           text_auto='.2f',
                           aspect="auto",
                           color_continuous_scale='RdBu_r',
                           title='Heatmap Korelasi')
            fig.update_layout(height=600)
            return fig
        return None
    
    @staticmethod
    def buat_distribusi(df, fitur):
        fig = make_subplots(rows=1, cols=2, subplot_titles=('Histogram', 'Box Plot'))
        fig.add_trace(go.Histogram(x=df[fitur], name='Histogram', nbinsx=30, marker_color='skyblue'), row=1, col=1)
        fig.add_trace(go.Box(y=df[fitur], name='Box Plot', marker_color='lightcoral'), row=1, col=2)
        fig.update_layout(height=400, showlegend=False)
        return fig
    
    @staticmethod
    def buat_confusion_matrix(y_true, y_pred, title='Confusion Matrix'):
        cm = confusion_matrix(y_true, y_pred)
        fig = px.imshow(cm,
                       text_auto=True,
                       labels=dict(x="Prediksi", y="Aktual", color="Jumlah"),
                       x=['Tidak Ada Api (0)', 'Ada Api (1)'],
                       y=['Tidak Ada Api (0)', 'Ada Api (1)'],
                       color_continuous_scale='Blues')
        return fig
    
    @staticmethod
    def buat_roc_curve(y_true, y_pred_proba, title='Grafik ROC'):
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines',
                                name=f'Grafik ROC (AUC = {roc_auc:.3f})',
                                line=dict(color='blue', width=3)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines',
                                name='Random', line=dict(dash='dash', color='gray')))
        fig.update_layout(title=title,
                         xaxis_title='False Positive Rate',
                         yaxis_title='True Positive Rate',
                         height=400)
        return fig