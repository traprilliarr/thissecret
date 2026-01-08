import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

class PengolahData:
    @staticmethod
    def siapkan_data(df, ukuran_test, state_acak):
        if df is None or 'Fire Alarm' not in df.columns:
            return None, None, None, None
        
        X = df.drop('Fire Alarm', axis=1)
        y = df['Fire Alarm']
        
        non_numerik = X.select_dtypes(exclude=[np.number]).columns
        if len(non_numerik) > 0:
            X = pd.get_dummies(X, drop_first=True)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=ukuran_test, random_state=state_acak, stratify=y
        )
        
        return X_train, X_test, y_train, y_test