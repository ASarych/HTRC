"""CPU protocol test. No model, GPU or network. Fake per-slot KV, real backend."""
import runpy,sys,json,os
from pathlib import Path
from threading import Barrier, get_ident
from concurrent.futures import ThreadPoolExecutor
from collections import deque
m=runpy.run_path(str(Path(__file__).with_name("Strata-DeepThink.py")))
class Codec:
    def encode(self,s,parse_special=False): return list(s.encode())
    def decode(self,v): return bytes(v).decode()

class Resident:
    pid=os.getpid()
    def __init__(self, fault=""):
        self.stdin=self.stdout=self
        self.lines=deque()
        self.fault=fault
        self.final=[]
        self.calls=0
    def flush(self): pass
    def readline(self): return self.lines.popleft()
    def write(self,s):
        w=s.split()
        push=self.lines.append
        if w[0]=="LIVE":
            push("LIVE ctx=2048 adaptive=1" if "adaptive=1" in w else "ERR LIVE MTP unavailable")
        elif w[0]=="BTEAM":
            self.kv={}
            push("TEAM 8 4096 256")
        elif w[0]=="BGEN":
            i=int(w[1])
            assert i not in self.kv
            ids=list(map(int,w[-1].split(",")))
            assert m["ANGLES"][i] in bytes(ids).decode()
            self.kv[i]=ids
            push(f"T {65+i}")
            push("DONE 1")
            push(f"BADM {i} 1")
        elif w[0]=="BRELEASE":
            push("RELEASED")
            n=len(self.kv)
            if not n: return
            gate=Barrier(n,timeout=5)
            def step(i):
                self.kv[i].append(97+i)
                gate.wait()
                assert all(self.kv[j][-1]==97+j for j in range(n))
                return get_ident()
            with ThreadPoolExecutor(max_workers=n) as pool:
                assert len(set(pool.map(step,range(n))))==n
            for i in reversed(range(n)):
                push(f"BT {i} {self.kv[i][-1]}")
                push(f"BT {i} 0")
                push(f"BDONE {i} 3 stop 1.0")
            slots=list(range(n))
            if self.fault=="partial": slots.pop()
            if self.fault=="duplicate": slots[1]=0
            push(f"BWINDOW {len(slots)} "+" ".join(map(str,slots)))
        elif w[0]=="GEN":
            self.final.append(bytes(map(int,w[-1].split(","))).decode())
            self.calls+=1
            push("T 89")
            push("DONE 1")
        else: raise AssertionError(s)

r=Resident()
b=m["Backend"](r,Codec())
assert b.request({"live":{"adaptive":1}})["live"]["adaptive"]=="1" and b.ctx==2048
for cfg in [{"draft":"mtp"},{"now":"recompute"},{"ctx":"10\nQUIT"}]:
    try: b.request({"live":cfg})
    except m["InputError"]: pass
    else: raise AssertionError(cfg)
for n in [0,*range(2,9),0]:
    b.request({"deepthink":n})
    a=b.request({"prompt":"test","branch_tokens":3})
    assert a=={"answer":"Y","joint_slots":list(range(n)),"engine_pid":r.pid}
    if n:
        assert json.dumps([chr(65+i)+chr(97+i) for i in range(n)]) in r.final[-1]
    else: assert r.final[-1]=="test"
assert r.calls==9
for bad in [1,9,-1,True,"2"]:
    try: b.request({"deepthink":bad})
    except m["InputError"]: pass
    else: raise AssertionError(bad)
    assert b.branches==0
for bad in ["partial","duplicate"]:
    r=Resident(bad)
    b=m["Backend"](r,Codec())
    b.request({"deepthink":2})
    try: b.request({"prompt":"test"})
    except m["ProtocolError"]: pass
    else: raise AssertionError(bad)
    assert not r.final
print("PASS CPU simulated engine: 0 -> 2..8 -> 0, concurrent isolated lists, reordered slots, synthesis, invalid settings, rejected partial/duplicate windows")
