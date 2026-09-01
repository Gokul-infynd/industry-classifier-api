import json, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "http://localhost:20128/classify"
BODY = json.dumps({"content": "Our practice outsources insurance claims processing, reimbursement coordination, claim denial appeals and medical coding accuracy to a specialist billing company."}).encode()

def one(i):
    req = urllib.request.Request(URL, data=BODY, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            json.loads(r.read())
        return time.time() - t0
    except Exception as e:
        return None

for concurrency in [1, 7, 14, 28]:
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        lats = [f.result() for f in [ex.submit(one, i) for i in range(concurrency)]]
    wall = time.time() - t0
    ok = [l for l in lats if l is not None]
    print(f"concurrency={concurrency:2d} | {concurrency} requests in {wall:.1f}s | throughput={concurrency/wall:.2f} req/s | p50={sorted(ok)[len(ok)//2]:.2f}s")
    time.sleep(1)
