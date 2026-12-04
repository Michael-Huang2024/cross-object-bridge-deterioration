"""Explicit offline test truth reader. Never imported by input/supervision readers."""
from common import load
class EvaluationReader:
 def __init__(self,path,*,purpose):
  if purpose!='offline_test_evaluation':raise ValueError('Explicit evaluation purpose required')
  a=load(path)
  if str(a.get('package_role'))!='D00_PRIVILEGED_TEST_EVALUATION' or str(a.get('partition'))!='test':raise ValueError('Only isolated test truth accepted')
  self.a=a
