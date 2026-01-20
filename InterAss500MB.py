import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import roc_auc_score, RocCurveDisplay
from sklearn.metrics import classification_report
from pandas import value_counts
import pandas as pd
data = pd.read_csv("D:\\Movies\\TGIKS\\Fraud.csv")
#print(data.head())
#print(data.shape)
#print(data.info())

#print(data['isFraud'].value_counts())

#print(data.isnull().sum())

data['calc_newbalanceOrig'] = data['oldbalanceOrg'] - data['amount']

match = data['calc_newbalanceOrig'] == data['newbalanceOrig']
#print(match.value_counts())

data['orig_balance_change'] = data['oldbalanceOrg'] - data['newbalanceOrig']
data['is_orig_empty'] = (data['newbalanceOrig'] == 0).astype(int)
data['is_dest_empty'] = (data['newbalanceDest'] == 0).astype(int)

data = pd.get_dummies(data, columns=['type'], drop_first=True)
data.drop(['nameOrig','nameDest'], axis=1, inplace=True)

#print(data.head())
#print(data.info())

X = data.drop('isFraud', axis=1)
y = data['isFraud']



X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    n_jobs=-1,
    class_weight={0:1, 1:10},
    random_state=42
)

rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)
y_prob = rf.predict_proba(X_test)[:,1]


cm = confusion_matrix(y_test, y_pred)
print(cm)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()


print(classification_report(y_test, y_pred))


print("ROC AUC:", roc_auc_score(y_test, y_prob))

RocCurveDisplay.from_predictions(y_test, y_prob)



imp = pd.Series(rf.feature_importances_, index=X.columns)\
        .sort_values(ascending=False)

print(imp.head(10))
