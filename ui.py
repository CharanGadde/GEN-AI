import os,requests,streamlit as st
from pypdf import PdfReader
st.title('MEDNEXUS AI');st.warning('Research only. Upload public or de-identified documents, never patient records.')
url=os.getenv('API_URL','http://localhost:8000')
f=st.file_uploader('Research PDF or TXT',type=['pdf','txt'])
if f and st.button('Index document'):
    text='\n'.join(p.extract_text() or '' for p in PdfReader(f).pages) if f.name.endswith('.pdf') else f.read().decode('utf-8')
    r=requests.post(url+'/ingest',json={'text':text,'source':f.name},timeout=180);st.write(r.json())
q=st.text_input('Research question')
if st.button('Search and summarize') and q:
    r=requests.post(url+'/ask',json={'question':q},timeout=240);st.write(r.json())
if st.button('Generate fictional study data'):
    st.dataframe(requests.get(url+'/synthetic',timeout=30).json())
