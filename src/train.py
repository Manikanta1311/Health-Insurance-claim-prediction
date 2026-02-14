
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from preprocess import load_data, preprocess_data

df=load_data("data/insurance.csv")
X,y,scaler,columns=preprocess_data(df)
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

params={'max_depth':[3,5,7,9],'min_samples_split':[2,5,10]}
model=GridSearchCV(DecisionTreeClassifier(),params,cv=5)
model.fit(X_train,y_train)

pred=model.predict(X_test)
print("Accuracy:",accuracy_score(y_test,pred))

joblib.dump(model,"model/model.pkl")
joblib.dump(scaler,"model/scaler.pkl")
joblib.dump(columns,"model/columns.pkl")
print("Model Saved!")
