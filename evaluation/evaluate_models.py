"""Compare VADER with supervised TF-IDF + Logistic Regression on identical held-out test data."""
import csv,json
import joblib
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,classification_report,confusion_matrix
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
ROOT=Path(__file__).resolve().parent
LABELS=['negative','neutral','positive']
def read(name):
    with (ROOT/'data'/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def score(y,p):
    precision,recall,f1,_=precision_recall_fscore_support(y,p,labels=LABELS,average='macro',zero_division=0)
    return {'accuracy':round(float(accuracy_score(y,p)),4),'macro_precision':round(float(precision),4),'macro_recall':round(float(recall),4),'macro_f1':round(float(f1),4),'per_class':classification_report(y,p,labels=LABELS,output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist()}
def main():
    train,test=read('train.csv'),read('test.csv')
    xtrain=[r['review'] for r in train];ytrain=[r['label'] for r in train]
    xtest=[r['review'] for r in test];ytest=[r['label'] for r in test]
    clf=Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=30000,sublinear_tf=True)),('lr',LogisticRegression(max_iter=1500,class_weight='balanced',random_state=42))])
    clf.fit(xtrain,ytrain)
    joblib.dump(clf, ROOT.parent / "backend" / "sentiment_model.joblib")
    lr=clf.predict(xtest).tolist()
    analyzer=SentimentIntensityAnalyzer()
    vader=[]
    for s in xtest:
        v=analyzer.polarity_scores(s)['compound']
        vader.append('positive' if v>=.05 else ('negative' if v<=-.05 else 'neutral'))
    result={'dataset':'Kaggle Amazon Cell Phones Reviews (20191226-reviews.csv)','test_size':len(test),'train_size':len(train),'labels':'star-rating-derived','label_order':LABELS,'vader':score(ytest,vader),'tfidf_logistic_regression':score(ytest,lr)}
    out=ROOT/'results';out.mkdir(exist_ok=True)
    (out/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    with (out/'test_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['review','true_label','vader_prediction','logistic_regression_prediction'])
        w.writerows(zip(xtest,ytest,vader,lr))
    for name in ('vader','tfidf_logistic_regression'):
        print(f"{name}: "+', '.join(f'{k}={result[name][k]:.4f}' for k in ('accuracy','macro_precision','macro_recall','macro_f1')))
    print('Saved results/metrics.json and results/test_predictions.csv')
if __name__=='__main__':main()
