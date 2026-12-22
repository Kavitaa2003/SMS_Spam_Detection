import unittest
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict,StratifiedKFold
from app.ml.pipeline import clean_message,deduplicate,make_models,meta_features
from app.ml.heuristics import extract_features_dict

class PipelineTests(unittest.TestCase):
    def test_keep_phone_digits(self):
        self.assertEqual(clean_message("Call 0123456789"),"Call 0123456789")
        self.assertTrue(extract_features_dict("Call 0123456789")["has_phone_number"])
    def test_normalize_lookalikes(self):
        self.assertEqual(clean_message("ｆｒｅｅ"),"free")
    def test_deduplicate_normalized(self):
        x=pd.DataFrame({"label":["spam","spam","ham","ham","spam"],"message":["FREE","free ","hello","ambiguous","ambiguous"]})
        cleaned,info=deduplicate(x);self.assertEqual(len(cleaned),2);self.assertEqual(info["conflicting_keys"],1)
    def test_fold_local_vocabulary(self):
        pipeline=make_models()["naive_bayes"]
        x=["ham friend meet","spam win offer","ham hello friend","spam prize win","ham meet home","spam claim prize"]
        y=[0,1,0,1,0,1];p=cross_val_predict(pipeline,x,y,cv=StratifiedKFold(3),method="predict")
        self.assertEqual(len(p),6);self.assertFalse(hasattr(pipeline["tfidf"],"vocabulary_"))
    def test_meta_shape(self):
        a=meta_features([[0,1,0,1]],["HURRY! Claim free gift now!"])
        self.assertEqual(a.shape,(1,12));self.assertEqual(a[0,-2],1)
    def test_feature_consistent(self):
        msg=clean_message("Call 0123456789 for ₹500")
        flags=extract_features_dict(msg)
        self.assertTrue(flags["has_phone_number"]);self.assertTrue(flags["has_currency_symbol"])

if __name__=="__main__":unittest.main()
