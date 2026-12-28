import argparse
import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix, ConfusionMatrixDisplay
p=argparse.ArgumentParser()
p.add_argument('--data',required=True)
p.add_argument('--out',default='assets')
a=p.parse_args()
df=pd.read_csv(a.data)[['label','text']].dropna().drop_duplicates()
df['label']=df['label'].astype(str).str.strip().str.lower()
df['text']=df['text'].astype(str).str.strip()
df=df[df['text'].str.len()>0]
if set(df.label)!={'spam','ham'} or len(df)<20 or df.label.value_counts().min()<5:
    p.error('Need both ham and spam labels, at least 20 rows and 5 rows per class')
train_x,test_x,train_y,test_y=train_test_split(df.text,df.label,test_size=.2,random_state=42,stratify=df.label)
model=Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,2))),('nb',MultinomialNB())])
model.fit(train_x,train_y)
pred=model.predict(test_x)
precision,recall,f1,_=precision_recall_fscore_support(test_y,pred,average='binary',pos_label='spam',zero_division=0)
metrics={'dataset_rows_after_cleaning':len(df),'train_rows':len(train_x),'test_rows':len(test_x),'random_state':42,'accuracy':float(accuracy_score(test_y,pred)),'spam_precision':float(precision),'spam_recall':float(recall),'spam_f1':float(f1)}
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
(out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
report=classification_report(test_y,pred,labels=['ham','spam'],zero_division=0)
(out/'classification_report.txt').write_text(report)
fig,ax=plt.subplots(figsize=(6,5));ConfusionMatrixDisplay(confusion_matrix(test_y,pred,labels=['ham','spam']),display_labels=['ham','spam']).plot(ax=ax,cmap='Blues',colorbar=False)
ax.set_title('Held-out test set | Confusion matrix');fig.tight_layout();fig.savefig(out/'confusion_matrix.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(6,4));df.label.value_counts().reindex(['ham','spam']).plot.bar(ax=ax,color=['#2563eb','#f59e0b']);ax.set_title('Class distribution after cleaning');ax.set_ylabel('Messages');ax.tick_params(axis='x',rotation=0);fig.tight_layout();fig.savefig(out/'class_distribution.png',dpi=180);plt.close(fig)
joblib.dump(model,'model.joblib')
print(json.dumps(metrics,indent=2));print(report);print('Saved charts and reports to',out)
