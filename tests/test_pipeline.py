import unittest
import numpy as np
import pandas as pd
from src.data import load_data,split_data,BASE,TARGET
from src.features import engineer
from src.train import choose_threshold,metrics

class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df=load_data()
    def test_dataset(self):
        self.assertEqual(len(self.df),30000)
        self.assertEqual(int(self.df[TARGET].sum()),6636)
        self.assertTrue(self.df.ID.is_unique)
    def test_split(self):
        parts=split_data(self.df)
        self.assertEqual(sum(map(len,parts)),30000)
        self.assertEqual(len(set.union(*(set(p.ID) for p in parts))),30000)
    def test_features(self):
        x=engineer(self.df.iloc[:20])
        self.assertEqual(len(x.columns),29)
        self.assertTrue(np.isfinite(x).all().all())
        self.assertFalse(set(["ID","default","SEX","AGE","EDUCATION","MARRIAGE"]) & set(x.columns))
        self.assertEqual(x.iloc[0].delinquent_months,2)
    def test_threshold(self):
        y=np.array([0,1,0,1]);p=np.array([.05,.2,.3,.8])
        t=choose_threshold(y,p)
        self.assertEqual(metrics(y,p,t)["cost"],1)
if __name__=="__main__": unittest.main()
