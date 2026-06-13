# --- PHASE 3 PRODUCTION-GRADE ENGINE ---
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin

class TitanicFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Custom Scikit-Learn Transformer for modular feature engineering.
    Guarantees clean state replication and strictly prevents data leakage.
    """
    def __init__(self):
        self.title_medians = {}
        self.global_fare_median = 0.0

    def fit(self, X, y=None):
        # Extract temporary titles to compute training set statistical medians
        temp_titles = X['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
        temp_titles = temp_titles.replace(['Lady', 'Countess','Capt', 'Col', 'Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')
        temp_titles = temp_titles.replace(['Mlle', 'Ms', 'Mme'], ['Miss', 'Miss', 'Mrs'])
        
        # Safely map medians to prevent data leakage from test data into training state
        temp_df = pd.DataFrame({'Age': X['Age'], 'Title': temp_titles})
        self.title_medians = temp_df.groupby('Title')['Age'].median().to_dict()
        self.global_fare_median = X['Fare'].median()
        return self

    def transform(self, X):
        # Explicit copy operation to comply with modern DataFrame standard rules
        df = X.copy()
        
        # 1. Title Extraction via Raw String Pattern Matching
        df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
        df['Title'] = df['Title'].replace(['Lady', 'Countess','Capt', 'Col', 'Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')
        df['Title'] = df['Title'].replace(['Mlle', 'Ms', 'Mme'], ['Miss', 'Miss', 'Mrs'])
        
        # 2. Dynamic Missing Value Imputation using fitted training parameters
        df['Age'] = df.apply(lambda row: self.title_medians.get(row['Title'], 28.0) if pd.isna(row['Age']) else row['Age'], axis=1)
        df['Fare'] = df['Fare'].fillna(self.global_fare_median)
        df['Embarked'] = df['Embarked'].fillna('S')
        
        # 3. Family Matrix Parameters Generation
        df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
        df['IsAlone'] = 0
        df.loc[df['FamilySize'] == 1, 'IsAlone'] = 1
        
        # 4. Constructing Non-Linear Interaction Terms 
        df['Is_Female'] = df['Sex'].map({'female': 1, 'male': 0}).fillna(0)
        df['Rich_Woman'] = df['Is_Female'] * df['Pclass']
        
        # Isolate and return production structural features list
        features = ['Pclass', 'Sex', 'Age', 'Fare', 'Embarked', 'Title', 'FamilySize', 'IsAlone', 'Is_Female', 'Rich_Woman']
        return pd.get_dummies(df[features], drop_first=True)

# --- MODULE EXECUTION BLOCK ---
if __name__ == "__main__":
    print("[INFO] Initializing Modular Production Pipeline Automation...")
    
    # Read raw data directly from your local system paths
    train_raw = pd.read_csv(r'C:\Users\MARSHENIL\Documents\cdac class\pml\pml_git1\train.csv')
    test_raw = pd.read_csv(r'C:\Users\MARSHENIL\Documents\cdac class\pml\pml_git1\test.csv')
    
    # Execute the custom pipeline transformer class
    engineer = TitanicFeatureEngineer()
    X_train_processed = engineer.fit_transform(train_raw)
    X_test_processed = engineer.transform(test_raw)
    
    # Align matrix dimensions after One-Hot Encoding to ensure structural matching
    X_train_processed, X_test_processed = X_train_processed.align(X_test_processed, join='left', axis=1, fill_value=0)
    y_train = train_raw['Survived']
    
    # Scale continuous variables via StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_processed)
    X_test_scaled = scaler.transform(X_test_processed)
    
    # Model Initialization and Execution
    production_model = LogisticRegression(max_iter=1000, random_state=42)
    production_model.fit(X_train_scaled, y_train)
    predictions = production_model.predict(X_test_scaled)
    
    # Generate Final Production Output
    output = pd.DataFrame({'PassengerId': test_raw['PassengerId'], 'Survived': predictions})
    output.to_csv('production_submission.csv', index=False)
    print(f"[SUCCESS] Pipeline Complete. Features Shape: {X_train_scaled.shape}")
