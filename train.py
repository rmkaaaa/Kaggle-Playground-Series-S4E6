from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, accuracy_score, confusion_matrix, mean_absolute_error
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import (HistGradientBoostingRegressor, HistGradientBoostingClassifier,
                              RandomForestClassifier, ExtraTreesClassifier)
out = Path('output')
out.mkdir(exist_ok=True)
# %% Read the three tables | Загрузка таблиц
train, test, sample = [pd.read_csv(f'data/{n}.csv') for n in ('train','test','sample_submission')]
print(train.shape, test.shape, sample.shape)
# %% Audit identifiers | Проверка идентификаторов
assert train.id.is_unique and test.id.is_unique
assert test.id.equals(sample.id)
print('Shared IDs', train.id.isin(test.id).sum())
# %% Count missing values | Подсчёт пропусков
for frame in (train,test):
    print(frame.isna().sum().loc[lambda s:s>0].to_dict())
# %% Isolate the target | Выделение цели
target = sample.columns[1]
X, y = train[test.columns[1:]], train[target]
assert set(train) == set(test) | {target}
assert not X.isna().any().any()
print(target, X.shape)
# %% Freeze the split | Фиксация выборок
def split(rows, seed):
    return train_test_split(rows, test_size=.2, random_state=seed, stratify=y.loc[rows])
dev, hold = split(train.index, 51)
fit, val = split(dev, 52)
print(len(fit), len(val), len(hold))
# %% Profile the training labels | Распределение цели
print(y.loc[fit].value_counts(normalize=True))
# %% Inspect feature ranges | Диапазоны признаков
print(X.loc[fit].agg(['min','max','nunique']).T)
# %% Check duplicate patterns | Повторы признаков
print('Repeated rows', X.loc[fit].duplicated().sum())
# %% Compare test means | Сдвиг средних
print((test[X.columns].mean()-X.loc[fit].mean()).abs().nlargest(5))
# %% Encode outcomes | Кодирование классов
labels, y = np.unique(y, return_inverse=True)
y = pd.Series(y)
print(labels)
# %% Track comparable scores | Журнал экспериментов
scores, preds, recipes = {}, {}, {}
def evaluate(rows,p):
    return float(accuracy_score(y.loc[rows], p.argmax(axis=1)))

def record(name,p):
    preds[name] = p
    scores[name] = evaluate(val,p)
    print(name, round(scores[name],7))
# %% Fit and predict on fixed rows | Общий цикл обучения
def raw(x):
    return x

def predict(recipe, rows, data):
    model, transform = recipe
    model.fit(transform(X.loc[rows]), y.loc[rows])
    return model.predict_proba(transform(data))

def run(name, model, transform=raw):
    recipes[name] = model, transform
    record(name, predict(recipes[name], fit, X.loc[val]))
# %% Majority class | Наиболее частый класс
run('prior', DummyClassifier())
# %% Scaled logistic model | Логистическая регрессия
def logit(c):
    return make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=500))
run('logistic', logit(1))
# %% Increase penalty | Усиление штрафа
run('regularized', logit(.01))
# %% Shallow splits | Неглубокое дерево
run('tree', DecisionTreeClassifier(max_depth=5,random_state=6))
# %% Set minimum leaf size | Ограничение листьев
run('tree8', DecisionTreeClassifier(max_depth=8,min_samples_leaf=50,random_state=6))
# %% Bootstrap trees | Случайный лес
run('forest', RandomForestClassifier(n_estimators=70,min_samples_leaf=5,random_state=6))
# %% Random thresholds | Случайные пороги
run('extra', ExtraTreesClassifier(n_estimators=80,min_samples_leaf=4,random_state=6))
# %% Boosting baseline | Базовый бустинг
def boost(leaves,steps,rate=.1):
    return HistGradientBoostingClassifier(max_leaf_nodes=leaves,max_iter=steps,learning_rate=rate,
        random_state=6,early_stopping=False)
run('boost', boost(15,80))
# %% Larger trees | Больше листьев
run('wide', boost(31,80))
# %% Smaller steps | Уменьшение шага
run('slow', boost(15,170,.05))
# %% Semester pass rates | Доли сданных предметов
def rates(x):
    x = x.copy()
    for s in ('1st','2nd'):
        prefix = f'Curricular units {s} sem'
        x[s] = x[prefix+' (approved)']/x[prefix+' (enrolled)'].clip(lower=1)
    return x
run('rates', boost(15,170,.05), rates)
# %% Compare semesters | Динамика по семестрам
def trend(x):
    x = rates(x)
    return x.assign(change=x['2nd']-x['1st'],
        grade_delta=x['Curricular units 2nd sem (grade)']-x['Curricular units 1st sem (grade)'])
run('trend', boost(15,170,.05), trend)
# %% Remove semester outcomes | Без итогов семестров
def early(x):
    return x.drop(columns=x.filter(like='Curricular units').columns)
run('early', boost(15,100), early)
# %% Test first semester alone | Без второго семестра
run('first', boost(15,100), lambda x:x.drop(columns=x.filter(like='2nd sem').columns))
# %% Average probabilities or scores | Усреднение прогнозов
groups = {}
groups['mix0'] = ['slow', 'rates', 'trend']
record('mix0', np.mean([preds[n] for n in groups['mix0']],axis=0))
# %% Diversify the ensemble | Изменение состава ансамбля
groups['mix1'] = ['forest', 'boost', 'slow', 'trend']
record('mix1', np.mean([preds[n] for n in groups['mix1']],axis=0))
# %% Lock the winner | Выбор модели
best = max(scores,key=scores.get)
chosen = groups.get(best,[best])
print(best, chosen)
# %% Inspect validation errors | Ошибки валидации
def inspect(rows,p):
    print(labels)
    print(confusion_matrix(y.loc[rows],p.argmax(axis=1)))
inspect(val,preds[best])
# %% Refit on development rows | Проверка на отложенной части
def refit(rows,data):
    return np.mean([predict(recipes[n],rows,data) for n in chosen],axis=0)

p = refit(dev,X.loc[hold])
scores['holdout'] = evaluate(hold,p)
print(scores['holdout'])
# %% Audit held-out errors | Анализ итоговых ошибок
inspect(hold,p)
# %% Retrain on all labels | Обучение на всех данных
submission = sample.copy()
p = refit(train.index,test[X.columns])
submission[target] = labels[p.argmax(axis=1)]
print(submission[target].describe())
# %% Save predictions and scores | Сохранение результатов
submission.to_csv(out/'submission.csv',index=False)
(out/'trials.json').write_text(json.dumps(scores,indent=2)+'\n')
print(submission.shape)
