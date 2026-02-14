
from flask import Flask,request,render_template,send_file
import pandas as pd,os,joblib
from src.predict import predict

app=Flask(__name__)
UPLOAD_FOLDER="data/uploads"
OUTPUT_FILE="data/batch_output.csv"
HISTORY_FILE="data/history.csv"

os.makedirs(UPLOAD_FOLDER,exist_ok=True)
os.makedirs("data",exist_ok=True)

model=joblib.load("model/model.pkl")
scaler=joblib.load("model/scaler.pkl")
columns=joblib.load("model/columns.pkl")

@app.route("/",methods=["GET","POST"])
def home():
    result=""
    if request.method=="POST":
        data={
            "age":int(request.form["age"]),
            "sex":request.form["sex"],
            "bmi":float(request.form["bmi"]),
            "children":int(request.form["children"]),
            "smoker":request.form["smoker"],
            "region":request.form["region"]
        }
        result=predict(data)
    return render_template("index.html",result=result,table=None)

@app.route("/upload",methods=["POST"])
def upload():
    file=request.files["file"]
    path=os.path.join(UPLOAD_FOLDER,file.filename)
    file.save(path)

    df=pd.read_csv(path)
    original=df.copy()

    df=pd.get_dummies(df)
    df=df.reindex(columns=columns,fill_value=0)
    df=scaler.transform(df)

    preds=model.predict(df)
    original["prediction"]=["Claim" if p==1 else "No Claim" for p in preds]

    original.to_csv(OUTPUT_FILE,index=False)

    if os.path.exists(HISTORY_FILE):
        original.to_csv(HISTORY_FILE,mode="a",header=False,index=False)
    else:
        original.to_csv(HISTORY_FILE,index=False)

    table=original.to_html(classes="table table-bordered",index=False)
    return render_template("index.html",result=None,table=table)

@app.route("/download")
def download():
    return send_file(OUTPUT_FILE,as_attachment=True)

if __name__=="__main__":
    app.run(debug=True)
