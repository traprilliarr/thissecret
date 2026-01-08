from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier

class PipelineRandomForest:
    def __init__(self):
        self.pipeline = None
        
    def bangun_pipeline(self, params_rf, gunakan_pca_flag, n_komponen, random_state):
        steps = []
        steps.append(('scaler', StandardScaler()))
        
        if gunakan_pca_flag:
            steps.append(('pca', PCA(n_components=n_komponen, random_state=random_state)))
        
        params_rf['criterion'] = 'entropy'
        steps.append(('rf', RandomForestClassifier(**params_rf)))
        
        self.pipeline = Pipeline(steps)
        return self.pipeline
    
    def latih(self, X_train, y_train):
        if self.pipeline:
            self.pipeline.fit(X_train, y_train)
            return True
        return False
    
    def prediksi(self, X_test):
        if self.pipeline:
            y_pred = self.pipeline.predict(X_test)
            y_pred_proba = self.pipeline.predict_proba(X_test)[:, 1]
            return y_pred, y_pred_proba
        return None, None