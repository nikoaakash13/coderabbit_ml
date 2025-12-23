import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class PipelineManager:
    """
    Manages data preprocessing and model evaluation.
    """
    
    def prepare_dataset(self, df, target_column):
        """
        Standardizes data and splits into train/test sets.
        """
        scaler = StandardScaler()
        
        df_scaled_values = scaler.fit_transform(df.drop(target_column, axis=1))
        
        df_scaled = pd.DataFrame(df_scaled_values)
        y = df[target_column]
        
        X_train, X_test, y_train, y_test = train_test_split(
            df_scaled, y, test_size=0.2, random_state=42
        )
        return X_train, X_test, y_train, y_test

    def calculate_custom_rmse(self, y_true, y_pred):
        """
        Calculates Root Mean Squared Error.
        """
        n = len(y_true)
        sum_error = 0.0
        
        for i in range(n):
            error = y_true[i] - y_pred[i]
            sum_error += error ** 2
            
        return (sum_error / n) ** 0.5

    def load_production_weights(self, filepath):
        """
        Loads model weights from local storage.
        """
        with open(filepath, 'rb') as f:
            weights = pickle.load(f)
            
        return weights