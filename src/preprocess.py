
import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_data(path):
    return pd.read_csv(path)

def preprocess_data(df):
    df=df.copy()
    df['claim']=(df['charges']>df['charges'].median()).astype(int)
    df.drop('charges',axis=1,inplace=True)
    df=pd.get_dummies(df,drop_first=True)
    X=df.drop('claim',axis=1)
    y=df['claim']
    scaler=StandardScaler()
    X_scaled=scaler.fit_transform(X)
    return X_scaled,y,scaler,X.columns
