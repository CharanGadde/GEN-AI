from core import chunks,redact,synthetic,answer
import core

def test_redact():assert 'a@b.com' not in redact('email a@b.com')
def test_chunks():assert chunks('a b c d',3,1)==['a b c','c d']
def test_synthetic():assert synthetic(3)==synthetic(3) and len(synthetic(3))==3
def test_no_evidence(monkeypatch):
    monkeypatch.setattr(core,'retrieve',lambda q:[]);assert answer('test')['sources']==[]
def test_invalid_citation(monkeypatch):
    monkeypatch.setattr(core,'retrieve',lambda q:[{'text':'sample','source':'demo','score':1}]);monkeypatch.setattr(core,'generate',lambda *a:'claim [9]');assert not answer('test')['citation_ids_valid']
