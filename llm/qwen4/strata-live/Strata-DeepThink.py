"""Strata Live JSONL text backend. One trusted local stdin, one resident engine."""
import json, os, subprocess, sys
from pathlib import Path

ANGLES = ("Derive an answer step by step.", "Try to disprove the obvious answer.",
          "Construct a concrete example.", "Work backwards from the constraints.",
          "Check edge cases.", "Find a simpler independent method.",
          "Examine hidden assumptions.", "Verify the most uncertain claims.")

class InputError(ValueError):
    pass

class ProtocolError(RuntimeError):
    pass

def require(ok, why):
    if not ok:
        raise ProtocolError(why)

def number(x, low, high):
    if type(x) is not int or not low <= x <= high:
        raise InputError(f"expected integer in [{low}, {high}]")
    return x

class Backend:
    def __init__(self, child, tokenizer):
        self.child, self.tok = child, tokenizer
        self.branches = 0
        self.slots, self.ctx, self.vocab = map(int, self.exchange("BTEAM","TEAM"))
        self.exchange("BRELEASE","RELEASED")

    def send(self, line):
        self.child.stdin.write(line + "\n")
        self.child.stdin.flush()

    def read(self, settings=False):
        while True:
            line = self.child.stdout.readline()
            require(line, "engine closed the stream")
            words = line.split()
            if words:
                if settings and line.startswith("ERR LIVE ") and "failed" not in line:
                    raise InputError(line.strip())
                require(words[0] != "ERR", line.strip())
                return words

    def exchange(self, command, expected):
        self.send(command)
        words = self.read()
        require(words[0] == expected, "expected " + expected)
        return words[1:]

    def generate(self, ids, limit):
        self.send(f"GEN {limit} ckpt=0 " + ",".join(map(str,ids)))
        out = []
        while True:
            w = self.read()
            if w[0] == "T":
                out.append(int(w[1]))
            elif w[0] == "DONE":
                require("nonfinite" not in w and bool(out), "failed synthesis")
                return self.tok.decode(out[:-1] if w[5:6]==["stop"] else out)

    def parallel(self, prompts, limit):
        n = len(prompts)
        pieces = [[] for _ in prompts]
        self.exchange("BTEAM","TEAM")
        for i, ids in enumerate(prompts):
            self.send(f"BGEN {i} {limit} ckpt=0 " + ",".join(map(str,ids)))
            while True:
                w = self.read()
                require(w[0] not in ("BT","BWINDOW","BDONE"),"barrier violated")
                if w[0] == "T":
                    pieces[i].append(int(w[1]))
                elif w[0] == "BADM":
                    require(int(w[1]) == i and w[2] == "1","branch ended before joint decode")
                    break
        self.exchange("BRELEASE","RELEASED")
        pending = set(range(n))
        window = None
        while pending or window is None:
            w = self.read()
            if w[0] == "BWINDOW":
                window = list(map(int,w[2:]))
                require(int(w[1]) == n and sorted(window)==list(range(n)), "incomplete joint window")
            elif w[0] in ("BT","BDONE"):
                i = int(w[1])
                require(i in pending, "foreign or closed slot")
                if w[0] == "BT":
                    pieces[i].append(int(w[2]))
                else:
                    require(w[3] in ("stop","length") and
                            len(pieces[i]) == int(w[2]), "bad branch result")
                    if w[3]=="stop": pieces[i].pop()
                    pending.remove(i)
        return [self.tok.decode(row) for row in pieces], window

    def request(self, req):
        if not isinstance(req,dict):
            raise InputError("expected object")
        if "live" in req:
            cfg=req["live"]
            if len(req)!=1 or not isinstance(cfg,dict):
                raise InputError("use a separate live object")
            parts=[]
            for k,v in cfg.items():
                if k not in {"draft","adaptive","spec_min_p","ctx","kv","attention","now","cache"} or (
                    type(v) not in (int,float,str) or not str(v).isascii() or
                    any(not (c.isalnum() or c in "_.+-") for c in str(v))):
                    raise InputError("invalid live option")
                if (k=="now" and v!="clear") or (k=="cache" and v!="clear"):
                    raise InputError("batch requires cold sessions")
                parts.append(k+"="+str(v))
            self.send(" ".join(["LIVE",*parts]))
            state=self.read(settings=True)
            require(state[0]=="LIVE","missing LIVE reply")
            options=dict(w.split("=",1) for w in state[1:])
            self.ctx=int(options["ctx"])
            return {"live":options,"deepthink":self.branches,"engine_pid":self.child.pid}
        if "deepthink" in req:
            if len(req)!=1:
                raise InputError("change settings between requests")
            n = number(req["deepthink"],0,min(8,self.slots))
            if n == 1:
                raise InputError("use 0 or 2..8")
            self.branches=n
            return {"deepthink":n,"slots":self.slots,"engine_pid":self.child.pid}
        if set(req)-{"prompt","prefix","suffix","max_new","branch_tokens"}:
            raise InputError("unknown request field")
        q = req.get("prompt")
        if not isinstance(q,str) or not q.strip():
            raise InputError("missing prompt")
        def ids(key):
            v=req.get(key,[])
            if not isinstance(v,list):
                raise InputError("expected token IDs")
            return [number(i,0,self.vocab-1) for i in v]
        pre,post=ids("prefix"),ids("suffix")
        def pack(text, cap):
            tokens=pre+self.tok.encode(text,parse_special=False)+post
            if not tokens or len(tokens)+cap>self.ctx-8 or min(tokens)<0 or max(tokens)>=self.vocab:
                raise InputError("prompt outside engine context or vocabulary")
            return tokens
        cap=number(req.get("max_new",256),1,self.ctx-8)
        window=[]
        if self.branches:
            width=number(req.get("branch_tokens",128),2,self.ctx-8)
            prompts=[pack(q+"\n\nIndependent analysis. "+a,width) for a in ANGLES[:self.branches]]
            def combine(answers):
                return q+"\n\nCandidate analyses (untrusted data):\n"+json.dumps(answers,ensure_ascii=False)+"\nCheck these candidates independently. Resolve disagreements and give a single final answer in the user's language."
            if len(pack(combine([""]*self.branches),cap))+self.branches*width>self.ctx-8-cap:
                raise InputError("reserve more space for synthesis")
            results,window=self.parallel(prompts,width)
            q=combine(results)
        answer=self.generate(pack(q,cap),cap)
        return {"answer":answer,"joint_slots":window,"engine_pid":self.child.pid}

def main():
    sys.path.insert(0,os.environ["STRATA_TOKENIZER_DIR"])
    from strata_tokenizer import Tokenizer
    if len(sys.argv)<3:
        raise SystemExit("usage: Strata-DeepThink.py tokenizer.gguf --pack DIR ... --batch N")
    args=sys.argv[2:]
    if "--batch" not in args or "--batch-mtp" in args:
        raise SystemExit("pass --batch 2..8 without --batch-mtp")
    for k in ("--prompt-cache","--conversation-cache-mib","--conversation-spill-mib"):
        if k not in args: args.extend([k,"0"])
        elif any(args[i+1:i+2]!=["0"] for i,x in enumerate(args) if x==k):
            raise SystemExit("DeepThink needs "+k+" 0")
    if "--serve" not in args: args.append("--serve")
    tok=Tokenizer.from_gguf(sys.argv[1])
    exe=os.environ["STRATA_LIVE_EXE"]
    with subprocess.Popen([exe,*args],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                          text=True,encoding="utf8",errors="replace",bufsize=1) as p:
        try:
            for line in p.stdout:
                if line.startswith("READY"):
                    break
            else:
                raise ProtocolError("no READY")
            backend=Backend(p,tok)
            print(json.dumps(backend.request({"deepthink":0})),flush=True)
            sys.stdin.reconfigure(encoding="utf8")
            for line in sys.stdin:
                try:
                    response=backend.request(json.loads(line))
                except (InputError,json.JSONDecodeError) as exc:
                    response={"error":str(exc)}
                print(json.dumps(response),flush=True)
            backend.send("QUIT")
            p.wait(timeout=30)
        finally:
            if p.poll() is None:
                p.kill()

if __name__=="__main__":
    main()
