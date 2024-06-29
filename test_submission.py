import unittest
import pandas as pd
from check_submission import validate

class Checks(unittest.TestCase):
    def test_schema_and_values(self):
        s = pd.DataFrame([[1, 'Graduate'], [2, 'Graduate']],columns=['id', 'Target'])
        validate(s,s)
        for bad in (s.iloc[::-1],s.iloc[:1],s.assign(id=1),s.drop(columns='id'),
                    s.assign(Target='unknown'),s.assign(Target=float('nan'))):
            with self.assertRaises(ValueError):
                validate(bad,s)
