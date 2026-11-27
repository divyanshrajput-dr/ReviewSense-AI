import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from prepare_dataset import FIELDS
from evaluate_models import score
class Tests(unittest.TestCase):
 def test_schema(self):self.assertEqual(FIELDS[0],'review')
 def test_metrics(self):
  result=score(['positive','negative','neutral'],['positive','negative','neutral'])
  self.assertEqual(result['accuracy'],1.0)
  self.assertEqual(result['macro_f1'],1.0)
if __name__=='__main__':unittest.main()
