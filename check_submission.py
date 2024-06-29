import pandas as pd
import numpy as np

def validate(s, template):
    if not s.columns.equals(template.columns) or not s.id.equals(template.id) or not s.id.is_unique:
        raise ValueError('Invalid columns or row IDs')
    if not s.Target.isin(['Dropout','Enrolled','Graduate']).all():
        raise ValueError('Unexpected class')

if __name__ == '__main__':
    s = pd.read_csv('output/submission.csv')
    validate(s, pd.read_csv('data/sample_submission.csv'))
    print(len(s), 'rows OK')
