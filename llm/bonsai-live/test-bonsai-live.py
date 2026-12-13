import os,time,http.client,json,sys
def request(url,body=None):
    c=http.client.HTTPConnection("127.0.0.1",18097,timeout=75)
    c.request("GET" if body is None else "POST",url,None if body is None else json.dumps(body).encode(),{"Content-Type":"application/json"})
    r=c.getresponse()
    data=r.read().decode()
    c.close()
    if r.status!=200: raise RuntimeError((r.status,data[:350]))
    return json.loads(data)
for i in range(90):
    try:
        if request('/health')['status']=='ok':break
    except Exception:time.sleep(.5)
else: raise RuntimeError('Not ready')
path='/bonsai/settings'
print(request(path),flush=True)
def apply(**settings):
    r=request(path,dict(key=os.environ["BONSAI_LIVE_KEY"],**settings))
    print(settings, 'erased',r["erased"],'recomputed',r["recomputed"],'window',r["settings"]["n_ctx"],flush=True)
    assert request("/props")["default_generation_settings"]["n_ctx"]==r["settings"]["n_ctx"]
    assert request("/v1/models")["data"][0]["meta"]["n_ctx"]==r["settings"]["n_ctx"]
    return r
def ask(i):
    r=request('/completion',dict(prompt='User: Count from one to ten. Round '+str(i)+'\nAssistant: One,',n_predict=16,temperature=0,cache_prompt=True))
    print(i,r['content'][:60],r['timings'].get('draft_n',0),flush=True)
    assert r['tokens_predicted']>0
ask(1)
assert apply(adaptive=False,chain=True)['erased']==0
ask(2)
r=apply(chain=False,htrc=False,cache='recompute')
assert r['recomputed']==r['erased']>0
ask(3)
r=apply(mtp=False,factor=1,kv='84',ram=False,cache='clear')
assert r['erased']>0 and not r['recomputed']
ask(4)
r=apply(mtp=True,adaptive=True,factor=2,kv='88',ram=True,htrc=True,cache='recompute')
assert r['recomputed']>0
ask(5)
apply(factor=4,kv="44",deepthink=True,branches=2,branch_tokens=12)
r=request('/v1/chat/completions',dict(messages=[dict(role="user",content="What is 2+3? Answer with a single number.")],temperature=0,max_tokens=24,chat_template_kwargs={"enable_thinking":False}))
print(r['choices'][0]['message'],flush=True)
apply(deepthink=False,clear=True)
ask(6)
for params in [{"key":"wrong"},{"key":os.environ["BONSAI_LIVE_KEY"],"factor":3},{"key":os.environ["BONSAI_LIVE_KEY"],"kv":"00"}]:
    try:request(path,params)
    except RuntimeError as err: assert err.args[0][0]==400
    else:raise AssertionError("invalid configuration accepted")
c=http.client.HTTPConnection("127.0.0.1",18097,timeout=40)
c.request("POST","/completion",json.dumps(dict(prompt="List all integers from 1 to 300: 1, 2,",temperature=0,n_predict=80,stream=True)),{"Content-Type":"application/json"})
stream=c.getresponse()
assert stream.status==200 and stream.readline()
assert request(path)["busy"]
try:apply(factor=1)
except RuntimeError as err:
    print("busy",err.args[0][0],flush=True)
    assert err.args[0][0]==503
else:raise AssertionError("changed during stream")
stream.read()
c.close()
time.sleep(.2)
assert not request(path)["busy"]
assert request(path)["factor"]==4
print("PASS",flush=True)
