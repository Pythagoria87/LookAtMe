import os,sys,json
sys.path.insert(0,os.path.expanduser('~/llm/gt3')); import notes_v3 as V
R=os.path.expanduser('~/llm/kb/v3'); n=0
for p in V.iter_notes(R):
    s=open(p).read()
    if 'supercharge-test-note' in s:
        x=V.loads(s); x['relations']=[r for r in x['relations'] if r[1]!='supercharge-test-note']; open(p,'w').write(V.dumps(x)); n+=1
rg=json.load(open(R+'/registry.json')); rg['nums'].pop('supercharge-test-note',None); json.dump(rg,open(R+'/registry.json','w'),ensure_ascii=False,sort_keys=True,indent=0)
q=R+'/quarantine/supercharge-test-note.md'
if os.path.exists(q): os.unlink(q)
print('cleaned',n)
