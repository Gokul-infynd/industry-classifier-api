import json, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

BODY = json.dumps({"content": "Our practice outsources insurance claims processing, reimbursement coordination, claim denial appeals and medical coding accuracy to a specialist billing company."}).encode()

def load(conc=28, dur=8):
    stop = time.time() + dur
    n = 0
    def one(_):
        req = urllib.request.Request("http://localhost:20128/classify", data=BODY, headers={"Content-Type":"application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                json.loads(r.read())
        except Exception:
            pass
    with ThreadPoolExecutor(max_workers=conc) as ex:
        fs = set()
        while time.time() < stop:
            while len(fs) < conc:
                fs.add(ex.submit(one, 0))
            done = {f for f in fs if f.done()}
            fs -= done
            n += len(done)
            time.sleep(0.002)
        for f in fs: f.result()
    return n

n = load()
print(f"{n} requests in 8s -> {n/8:.1f} req/s @ 28 concurrency")
