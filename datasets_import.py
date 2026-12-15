from datasets import load_dataset
from core import ingest
if __name__=='__main__':
    ds=load_dataset('openlifescienceai/pubmedqa','pqa_labeled',split='train')
    for row in ds.select(range(min(100,len(ds)))):
        ingest(' '.join(row['context']['contexts']), 'PubMedQA:'+str(row['pubid']))
