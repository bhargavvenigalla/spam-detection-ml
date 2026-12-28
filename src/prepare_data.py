import argparse
from pathlib import Path
import pandas as pd
p=argparse.ArgumentParser(description="Prepare UCI SMS Spam Collection")
p.add_argument('--input',required=True)
p.add_argument('--output',default='data/messages.csv')
a=p.parse_args()
df=pd.read_csv(a.input,sep='\t',header=None,names=['label','text'],encoding='utf-8')
assert df['label'].isin(['ham','spam']).all(), 'Unexpected labels'
out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
df.to_csv(out,index=False)
print(f'Prepared {len(df)} messages in {out}')
