# %%
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, RocCurveDisplay, ConfusionMatrixDisplay
from sklearn.inspection import permutation_importance
SEED = 42
Path('results').mkdir(exist_ok=True)
Path('visualisations').mkdir(exist_ok=True)


# %%
from sklearn.model_selection import StratifiedGroupKFold
df = pd.read_csv('Dataset_ATS_v2(2).csv')
assert set(df.Churn.unique()) == {'Yes','No'}
assert not df.isna().any().any()
X = df.drop(columns='Churn')
y = df.Churn.map({'No':0,'Yes':1})
groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
print('Rows:', len(df), '| Missing:', df.isna().sum().sum(), '| Exact duplicate rows:', df.duplicated().sum())
print('Unique feature profiles:', len(np.unique(groups)))
display(df.head())
display(df.Churn.value_counts().to_frame('Count'))
y.value_counts().sort_index().rename(index={0:'No',1:'Yes'}).plot.bar(rot=0, title='Customer churn distribution', ylabel='Customers')
plt.tight_layout(); plt.savefig('visualisations/churn_distribution.png',dpi=150); plt.show()


# %%
splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
train_idx, test_idx = next(splitter.split(X,y,groups))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
g_train, g_test = groups[train_idx], groups[test_idx]
assert not set(g_train).intersection(g_test)
print('Train:',len(y_train),'Test:',len(y_test))
print('Churn rate train/test:',y_train.mean(),y_test.mean())
cat = X.select_dtypes(include='object').columns.tolist()
num = X.select_dtypes(exclude='object').columns.tolist()
preprocess = ColumnTransformer([('numeric',StandardScaler(),num),('categorical',OneHotEncoder(handle_unknown='ignore'),cat)])
models = {'Dummy baseline':DummyClassifier(strategy='most_frequent'), 'Logistic Regression':LogisticRegression(max_iter=1000,class_weight='balanced',random_state=SEED), 'Decision Tree':DecisionTreeClassifier(max_depth=5,min_samples_leaf=20,random_state=SEED), 'Random Forest':RandomForestClassifier(n_estimators=150,max_depth=9,min_samples_leaf=5,class_weight='balanced',random_state=SEED,n_jobs=2), 'Gradient Boosting':GradientBoostingClassifier(n_estimators=100,max_depth=2,random_state=SEED)}
cv = StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
scoring={'roc_auc':'roc_auc','f1':'f1','recall':'recall','precision':'precision','accuracy':'accuracy'}
rows=[]; fitted={}
for name, model in models.items():
    pipe=Pipeline([('preprocess',preprocess),('model',model)])
    scores=cross_validate(pipe,X_train,y_train,groups=g_train,cv=cv,scoring=scoring,error_score='raise')
    rows.append({'Model':name, **{k: scores['test_'+k].mean() for k in scoring},'ROC-AUC SD':scores['test_roc_auc'].std()})
    fitted[name]=pipe.fit(X_train,y_train)
cv_results=pd.DataFrame(rows).set_index('Model').sort_values('roc_auc',ascending=False)
best=cv_results.drop(index='Dummy baseline').index[0]
display(cv_results.round(4)); print('Selected model:',best)
cv_results.to_csv('results/cross_validation.csv')


# %%
rows=[]
fig,ax=plt.subplots(figsize=(7,5))
for name, pipe in fitted.items():
    pred=pipe.predict(X_test); prob=pipe.predict_proba(X_test)[:,1]
    rows.append({'Model':name,'Accuracy':accuracy_score(y_test,pred),'Precision':precision_score(y_test,pred,zero_division=0),'Recall':recall_score(y_test,pred,zero_division=0),'F1':f1_score(y_test,pred,zero_division=0),'ROC-AUC':roc_auc_score(y_test,prob)})
    RocCurveDisplay.from_predictions(y_test,prob,name=name,ax=ax)
ax.plot([0,1],[0,1],'--',color='gray'); ax.set_title('ROC curves – held-out customers'); fig.tight_layout(); fig.savefig('visualisations/roc_curves.png',dpi=150); plt.show()
results=pd.DataFrame(rows).set_index('Model'); display(results.round(4)); results.to_csv('results/test_metrics.csv')
ax=results.plot.bar(figsize=(10,5),rot=20,ylim=(0,1),title='Holdout model performance'); ax.set_ylabel('Score'); plt.tight_layout(); plt.savefig('visualisations/model_comparison.png',dpi=150); plt.show()


# %%
fig,ax=plt.subplots(figsize=(5,4))
ConfusionMatrixDisplay.from_estimator(fitted[best],X_test,y_test,display_labels=['No churn','Churn'],ax=ax,cmap='Blues'); ax.set_title(best+' – holdout confusion matrix'); fig.tight_layout(); fig.savefig('visualisations/confusion_matrix.png',dpi=150); plt.show()
importance=permutation_importance(fitted[best],X_test,y_test,scoring='roc_auc',n_repeats=8,random_state=SEED,n_jobs=2)
features=pd.DataFrame({'Feature':X.columns,'Mean importance':importance.importances_mean,'SD':importance.importances_std}).sort_values('Mean importance')
features.to_csv('results/feature_importance.csv',index=False)
features.plot.barh(x='Feature',y='Mean importance',xerr='SD',legend=False,figsize=(7,5),title='Permutation importance – selected model'); plt.xlabel('Decrease in ROC-AUC'); plt.tight_layout(); plt.savefig('visualisations/feature_importance.png',dpi=150); plt.show()


# %%
print(f'Selected model: {best} (CV ROC-AUC {cv_results.loc[best,"roc_auc"]:.3f})')
print(f'Holdout ROC-AUC: {results.loc[best,"ROC-AUC"]:.3f}; recall: {results.loc[best,"Recall"]:.3f}; F1: {results.loc[best,"F1"]:.3f}')
print('Most important feature:', features.iloc[-1].Feature)
