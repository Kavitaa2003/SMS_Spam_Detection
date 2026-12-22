import tempfile,json,unittest,importlib.util
from pathlib import Path
from experiments.transformer.data import ROOT,prepare_splits
from experiments.transformer.train import metrics
from experiments.transformer.compare import compare

class TransformerExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s=prepare_splits(ROOT/"data/spam.csv")
    def test_matches_original_test_set(self):
        b=json.loads((ROOT/"results/evaluation.json").read_text())
        m=self.s.manifest
        self.assertEqual(m["quality"],b["quality"])
        self.assertEqual(len(self.s.test),1032)
        self.assertEqual(int(self.s.test.target.sum()),128)
        self.assertEqual(m["classical_training_rows"],4125)
        self.assertEqual(m["duplicate_overlap"],0)
    def test_no_overlap(self):
        a,b,c=map(lambda p:set(p.key),(self.s.train,self.s.validation,self.s.test))
        self.assertFalse(a&b or b&c or a&c)
    def test_reproducible_split(self):
        self.assertEqual(self.s.manifest,prepare_splits(ROOT/"data/spam.csv").manifest)
    def test_metric_semantics(self):
        r=metrics([0,0,1,1],[0,1,1,1],[.1,.8,.9,.8])
        self.assertAlmostEqual(r["precision"],2/3)
        self.assertEqual(r["recall"],1.0)
        self.assertEqual(r["confusion_matrix"],[[1,1],[0,2]])
    def test_comparison_rejects_wrong_split(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"run.json"
            m=dict(self.s.manifest);m["seed"]=999
            p.write_text(json.dumps({"status":"completed","split":m}))
            with self.assertRaises(ValueError):compare(ROOT/"results/evaluation.json",p,Path(d)/"comparison.csv")
    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),"Optional transformer dependencies unavailable")
    def test_real_bert_backward_updates_weights(self):
        import torch
        from transformers import BertConfig, BertForSequenceClassification
        torch.manual_seed(42)
        torch.set_num_threads(2)
        config=BertConfig(vocab_size=32,hidden_size=16,num_hidden_layers=1,num_attention_heads=2,intermediate_size=32,max_position_embeddings=32,num_labels=2)
        model=BertForSequenceClassification(config)
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
        previous=model.classifier.weight.detach().clone()
        output=model(input_ids=torch.tensor([[2,3,4,0],[2,5,6,7]]),attention_mask=torch.tensor([[1,1,1,0],[1,1,1,1]]),labels=torch.tensor([0,1]))
        self.assertTrue(torch.isfinite(output.loss))
        output.loss.backward()
        optimizer.step()
        self.assertFalse(torch.equal(previous,model.classifier.weight))
    def test_comparison_rejects_wrong_fingerprint(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"run.json"
            m=json.loads(json.dumps(self.s.manifest));m["test"]["fingerprint"]="incorrect"
            p.write_text(json.dumps({"status":"completed","split":m}))
            with self.assertRaises(ValueError):compare(ROOT/"results/evaluation.json",p,Path(d)/"comparison.csv")
if __name__=="__main__":unittest.main()
