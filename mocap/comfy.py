"""Comfy Router as the video provider, with the same four calls as mocap/fal.py: run, upload, download and MODELS.

Chosen with ANYMOVE_VIDEO_PROVIDER=comfy (mocap/generate.py); fal stays the default. The key comes from COMFY_API_KEY
(or a COMFY_API_KEY= line in the repo's .env, which git ignores). Requests go through Router's queue: the request id is
logged as soon as the run is admitted, so a clip that outlives this process can still be collected (collect()). Every
request is appended to runs/comfy_log.jsonl with Router's price estimate and, when Router reports it, the credits
charged (211 credits = $1). Set ANYMOVE_COMFY_BUDGET_USD to refuse a clip once the logged spend plus its estimate would
pass that many dollars.
"""
import base64, json, os, pathlib, time, uuid

import requests

from mocap.fal import TYPES, download, retry  # noqa: F401  (download is part of the provider interface)

ROOT = pathlib.Path(__file__).resolve().parents[1]
LOG = pathlib.Path(os.environ.get("MOCAP_COMFY_LOG", ROOT / "runs" / "comfy_log.jsonl"))
API = os.environ.get("COMFY_API_URL", "https://api.comfy.org")
CREDITS_PER_USD = 211


# Router's bodies have no switch for a model's own prompt rewriting (fal's prompt_expansion_mode), so the prompt says it.
KEEP = (" Follow this description literally and do not reinterpret it: keep the two-camera split screen exactly as"
        " described for the whole clip, the front view on the left and the side view on the right of the fixed dark"
        " vertical divider, both views the same size as in the image.")


def _content(prompt, image):
    return [{"type": "text", "text": prompt + KEEP},
            {"type": "image_url", "image_url": {"url": image}, "role": "first_frame"}]


# name -> (Router model id, request body). Bodies are each model maker's own; Router forwards them unchanged. With a
# first frame the clip takes the frame's aspect ratio, so no ratio is sent. MiniMax H3 Max isn't on Router.
MODELS = {
    "h3": ("minimax/minimax-h3",
           lambda p, u, s: {"content": _content(p, u), "duration": s, "resolution": "768P"}),
    "seedance": ("byteplus/dreamina-seedance-2-5-260628",
                 lambda p, u, s: {"content": _content(p, u), "duration": s, "resolution": "720p", "generate_audio": False}),
    "kling": ("kling/kling-v3",
              lambda p, u, s: {"prompt": p + KEEP, "image": u.split(",", 1)[-1], "duration": str(s), "mode": "std"}),
}


def key():
    k = os.environ.get("COMFY_API_KEY")
    env = ROOT / ".env"
    if not k and env.exists():
        k = next((line.split("=", 1)[1].strip() for line in env.read_text().splitlines()
                  if line.startswith("COMFY_API_KEY=")), None)
    if not k:
        raise SystemExit("set COMFY_API_KEY (or put COMFY_API_KEY=... in .env)")
    return k


def headers(**extra):
    return {"X-API-Key": key(), "Content-Type": "application/json", **extra}


def log(row):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), **row}) + "\n")


def spent():
    """Dollars the log holds: the charge Router reported, or its estimate for a request with no reported charge."""
    rows = {}
    if LOG.exists():
        for line in LOG.read_text().splitlines():
            r = json.loads(line)
            rows.setdefault(r["request_id"], {}).update({k: v for k, v in r.items() if v is not None})
    return sum(r["usd"] if "usd" in r else r.get("estimate_usd", 0) for r in rows.values() if not r.get("error_type"))


def estimate(model, payload):
    """Router's list price for this body in dollars (the upper bound of a range), or None when it gives no figure."""
    r = retry(lambda: requests.post(f"{API}/v2/models/{model}/estimate", headers=headers(), json=payload, timeout=60))
    e = r.json() if r.status_code == 200 else {}
    cents = e.get("amount_cents", e.get("max_amount_cents"))
    return None if cents is None else cents / 100


def submit(model, payload):
    usd = estimate(model, payload)
    budget = os.environ.get("ANYMOVE_COMFY_BUDGET_USD")
    if budget:
        if usd is None:
            raise RuntimeError(f"{model}: Router gave no price estimate, and ANYMOVE_COMFY_BUDGET_USD is set")
        if spent() + usd > float(budget):
            raise RuntimeError(f"{model}: ${usd:.2f} on top of ${spent():.2f} logged would pass the ${float(budget):.2f} budget")
    idem = str(uuid.uuid4())  # one key for every retry of this submit, so a lost response can't queue a second clip
    for attempt in range(4):
        r = retry(lambda: requests.post(f"{API}/v2/models/{model}/requests", headers=headers(**{"Idempotency-Key": idem}),
                                        json=payload, timeout=120))
        if r.status_code < 500:
            break
        time.sleep(2 + 4 * attempt)
    if r.status_code >= 400:
        raise RuntimeError(f"submit {model} -> {r.status_code} {r.headers.get('X-Comfy-Error-Type', '')}: {r.text[:800]}")
    sub = {**r.json(), "endpoint": model}
    log({"endpoint": model, "request_id": sub["request_id"], "status": "submitted", "estimate_usd": usd,
         "seconds": payload.get("duration"), "resolution": payload.get("resolution") or payload.get("mode")})
    return sub


def _url(out):
    """The clip's URL in a model's own result document."""
    task = out.get("task") or {}
    videos = ((out.get("data") or {}).get("task_result") or {}).get("videos") or [{}]
    content = out.get("content") or {}
    return (task.get("content") or {}).get("url") or content.get("video_url") or videos[0].get("url")


def wait(sub, timeout=1800):
    t0, started, credits = time.time(), None, None
    model, rid = sub["endpoint"], sub["request_id"]
    base = f"{API}/v2/models/{model}/requests/{rid}"
    while True:
        r = retry(lambda: requests.get(f"{base}/status", headers=headers(), timeout=60))
        s = r.json()
        credits = r.headers.get("X-Comfy-Credits-Used", credits)
        if s.get("status") == "IN_PROGRESS" and started is None:
            started = time.time()
        if s.get("status") == "COMPLETED":
            break
        if time.time() - t0 > timeout:
            raise TimeoutError(f"{model} {rid}: still running; collect it later with mocap.comfy.collect")
        time.sleep(min(max(float(r.headers.get("Retry-After", 5)), 2), 30))
    r = retry(lambda: requests.get(base, headers=headers(), timeout=120))
    credits = r.headers.get("X-Comfy-Credits-Used", credits)
    if r.status_code == 200 and not credits:  # the charge can be posted a moment after the result: read it once more
        time.sleep(5)
        credits = retry(lambda: requests.get(f"{base}/status", headers=headers(), timeout=60)).headers.get("X-Comfy-Credits-Used")
    info = {"wall_s": time.time() - t0, "run_s": (time.time() - started) if started else None}
    log({"endpoint": model, "request_id": rid, "status": r.status_code, "error_type": s.get("error_type"),
         "credits": float(credits) if credits else None, "usd": float(credits) / CREDITS_PER_USD if credits else None, **info})
    if r.status_code >= 400 or s.get("error_type"):
        raise RuntimeError(f"{model} {rid} -> {r.status_code} {s.get('error_type', '')}: {r.text[:800]}")
    out = r.json()
    return {**out, "video": {"url": _url(out)}}, {**info, "request_id": rid}


def run(endpoint, payload, **kw):
    if endpoint.startswith("kling/"):
        payload.pop("seed", None)  # Kling's body has no seed
    return wait(submit(endpoint, payload), **kw)


def collect(model, request_id, dest):
    """Fetch a finished request's clip by its id (kept by Router for 24 hours): for a run that outlived its process."""
    res, _ = wait({"endpoint": model, "request_id": request_id})
    return download(res["video"]["url"], dest)


def upload(path):
    """Router takes the reference frame inline, so "uploading" is encoding it as a data URI."""
    p = pathlib.Path(path)
    return f"data:{TYPES[p.suffix[1:].lower()]};base64,{base64.b64encode(p.read_bytes()).decode()}"
