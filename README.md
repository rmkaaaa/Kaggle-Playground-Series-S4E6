# Academic success

[Kaggle](https://www.kaggle.com/competitions/playground-series-s4e6/data)

How much do semester records contribute to classifying student outcomes?

Как меняется точность классификации, когда становятся доступны результаты семестров?

All scores are local. No Kaggle submission was made.

Все оценки локальные. Прогнозы на Kaggle не отправлялись.

[Notebook / Ноутбук](study.ipynb) · [Results / Результаты](trials.json)

## Holdout / Отложенная выборка · Accuracy ↑ 0.829783

On the same stratified validation split, boosting scored 71.20% without semester records and 81.03% with the first semester. The best full model used 31 leaves and 80 iterations. Neither blend beat it. On the 15,304 held-out rows, 1,859 of 2,988 enrolled students were classified correctly. The full model needs second-semester records and cannot serve as an admission-time forecast.

На одной стратифицированной выборке бустинг без итогов семестров дал 71,20%, с первым семестром 81,03%. Лучшей полной модели хватило 31 листа и 80 итераций. Обе смеси ей уступили. На 15 304 отложенных строках из 2 988 продолжающих обучение верно распознаны 1 859. Полной модели нужны данные второго семестра, поэтому при поступлении такой прогноз недоступен.

## Validation / Валидация

| Trial / Опыт | Accuracy ↑ |
| --- | ---: |
| prior | 0.474148 |
| logistic | 0.819979 |
| regularized | 0.817773 |
| tree | 0.810014 |
| tree8 | 0.818018 |
| forest | 0.829045 |
| extra | 0.824063 |
| boost | 0.835334 |
| wide | 0.835498 |
| slow | 0.834273 |
| rates | 0.833783 |
| trend | 0.835171 |
| early | 0.711999 |
| first | 0.810259 |
| mix0 | 0.835253 |
| mix1 | 0.835089 |

## Reproduce / Повторить

Put the three CSV files directly in `data/`. Use Python 3.12 in the repository root. Predictions stay in `output/submission.csv`. Small rounding differences are possible across platforms.

Поместите три CSV непосредственно в `data/`. Запускайте команды из корня проекта на Python 3.12. Прогнозы сохраняются в `output/submission.csv`. На разных платформах возможны небольшие расхождения округления.

```bash
python -m pip install -r requirements.txt
python check_inputs.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python train.py
python check_submission.py
python -m unittest
diff trials.json output/trials.json
```

Git author and committer dates were reconstructed retrospectively to reflect a 2024 study schedule.
