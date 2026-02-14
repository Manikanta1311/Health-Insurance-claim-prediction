
import joblib,pandas as pd,os

model=joblib.load("model/model.pkl")
scaler=joblib.load("model/scaler.pkl")
columns=joblib.load("model/columns.pkl")
SAVE_PATH="data/user_history.csv"

def save_user_input(data,result):
    df=pd.DataFrame([data])
    df["prediction"]=result
    if os.path.exists(SAVE_PATH):
        df.to_csv(SAVE_PATH,mode='a',header=False,index=False)
    else:
        df.to_csv(SAVE_PATH,index=False)

def predict(data_dict):
    df=pd.DataFrame([data_dict])
    df=pd.get_dummies(df)
    df=df.reindex(columns=columns,fill_value=0)
    df=scaler.transform(df)
    prediction=model.predict(df)[0]
    result="Claim" if prediction==1 else "No Claim"
    save_user_input(data_dict,result)
    return result
