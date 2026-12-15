from fastapi import FastAPI
from pydantic import BaseModel,Field
from core import ingest,answer,synthetic,DISCLAIMER
app=FastAPI(title='MEDNEXUS AI')
class Document(BaseModel):
    text:str=Field(min_length=1,max_length=100000)
    source:str=Field(min_length=1,max_length=300)
class Question(BaseModel):
    question:str=Field(min_length=1,max_length=2000)
@app.get('/health')
def health():return {'status':'ok','notice':DISCLAIMER}
@app.post('/ingest')
def add(d:Document):return {'chunks':ingest(d.text,d.source)}
@app.post('/ask')
def ask(q:Question):return answer(q.question)
@app.get('/synthetic')
def synth():return synthetic()
