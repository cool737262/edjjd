import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.read_csv('reviews.csv').dropna(subset=['text','label'])
df['text'] = df['text'].str.strip().str.lower()
df = df[df['text']!='']
if (df.groupby('text')['label'].nunique()>1).any():
    raise ValueError('Исправьте противоречивую разметку')
df = df.drop_duplicates('text')
if set(df['label']) != {0,1} or df['label'].value_counts().min()<8:
    raise ValueError('Нужно минимум 8 примеров каждого класса')
df.to_csv('clean.csv',index=False)
print('Чистые строки:',len(df))
Xtr,Xte,ytr,yte = train_test_split(df['text'],df['label'],
    test_size=0.25,stratify=df['label'],random_state=42)
model = make_pipeline(TfidfVectorizer(ngram_range=(1,2)),
                      LogisticRegression(max_iter=1000,random_state=42))
model.fit(Xtr,ytr)
pred = model.predict(Xte)
score = accuracy_score(yte,pred)
cm = confusion_matrix(yte,pred,labels=[0,1])
result = f'Accuracy: {score:.3f}\nMatrix:\n{cm}\n'
print(result)
with open('metrics.txt','w',encoding='utf-8') as f:
    f.write(result)
joblib.dump(model,'model.joblib')
# Этот код находится в predict.py, а не в main.py
import sys
import joblib
model = joblib.load('model.joblib')
LABELS = {0:'negative',1:'positive'}
def classify(text):
    text = text.strip().lower()
    if not 1<=len(text)<=200:
        return 'Некорректный ввод'
    return LABELS[int(model.predict([text])[0])]
if '--interactive' in sys.argv:
    print(classify(input('Сообщение: ')))
else:
    for t in ['отличная игра','плохая игра','']:
        print(repr(t),'->',classify(t))
