import argparse
from pathlib import Path
import joblib
p=argparse.ArgumentParser();p.add_argument('--text',required=True);p.add_argument('--model',default='model.joblib');a=p.parse_args()
if not a.text.strip():p.error('Message must not be empty')
if not Path(a.model).exists():p.error('Train model first using src/train.py')
print('Prediction:',joblib.load(a.model).predict([a.text])[0])
