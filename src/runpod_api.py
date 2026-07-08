"""
RunPod control plane — optional auto-launch of the GPU pod when the app starts.

Model (extends src.remote's "connect to a running pod"): if a RunPod API key is in
the environment, we use the RunPod GraphQL API to make sure your pod is RUNNING
(resuming it if it's stopped), derive its HTTPS proxy URL from the pod id, and wait
for the compute server's /health to answer — then point src.remote at it by setting
EXO2EGO_REMOTE_URL in-process. After that, VGGT + gsplat offload exactly as before.

All of this is OPTIONAL and non-fatal: no key -> this module no-ops and the app uses
whatever EXO2EGO_REMOTE_URL you set manually (or stays fully local).

If the pod is up but the compute server isn't answering, we go further and SSH in to
start it (runpod_serve.sh) — fully zero-touch. SSH host/port come from the RunPod API
(a public TCP port mapped to 22, else the ssh.runpod.io proxy via podHostId), so you
paste nothing; we use ~/.ssh/id_ed25519 by default.

Config (env, or a remote.json in the repo root):
    RUNPOD_API_KEY=...            (or EXO2EGO_RUNPOD_API_KEY)   <- the only required bit
    RUNPOD_POD_ID=...             which pod to use; optional if you have exactly one
    RUNPOD_POD_NAME=...           alternatively pick a pod by name
    EXO2EGO_REMOTE_PORT=8000      port the compute server listens on (proxy-exposed)
    EXO2EGO_RUNPOD_SSH=0          disable the SSH auto-start of the server (default on)
    EXO2EGO_SSH_KEY=~/.ssh/id_ed25519   private key for the pod
    EXO2EGO_RUNPOD_REPO=/workspace/exo2ego   repo path on the pod

No heavy deps — stdlib urllib + json only, so it imports fine on the Mac venv.

GOTCHA (RunPod ephemeral container disk): a stop/resume wipes anything pip-installed
to the container disk. For auto-resume to actually serve, the repo + deps must live on
the persistent /workspace volume and the pod's start command must launch the server
(see runpod_serve.sh / RUNPOD.md). If you stop/resume a lot, it's simpler to keep the
pod running and just set EXO2EGO_REMOTE_URL.
"""
import os
import json
import time
import shlex
import subprocess
import urllib.request

from src.utils import logger

REST = "https://rest.runpod.io/v1"   # api.runpod.io/graphql is Cloudflare-blocked for urllib (err 1010)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------
def api_key():
    """RunPod API key from env or remote.json. Accepts a few common names, and is
    case-INsensitive about them (so `export runpod_api_key=...` works too)."""
    names = {'runpod_api_key', 'exo2ego_runpod_api_key', 'runpod_key', 'runpod_token'}
    for k, val in os.environ.items():
        if k.lower() in names and val:
            return val
    cfg = os.path.join(ROOT, 'remote.json')
    if os.path.isfile(cfg):
        try:
            with open(cfg) as f:
                return json.load(f).get('runpod_api_key')
        except Exception:
            pass
    return None


def _port_pref():
    """Preferred compute-server port from env (None if unset -> auto-pick from pod)."""
    v = os.environ.get('EXO2EGO_REMOTE_PORT')
    return int(v) if v else None


def pod_http_port(pod):
    """Which exposed HTTP port to run the compute server on. Honors EXO2EGO_REMOTE_PORT
    if it's actually exposed; else the first exposed non-SSH port; else 8000."""
    exposed = [int(x.split('/')[0]) for x in (pod.get('ports') or []) if '/' in x]
    pref = _port_pref()
    if pref and (pref in exposed or not exposed):
        return pref
    http = [p for p in exposed if p != 22]
    return http[0] if http else (pref or 8000)


def proxy_url(pod_id, port):
    """RunPod HTTPS proxy URL for an exposed HTTP port on a pod."""
    return f"https://{pod_id}-{port}.proxy.runpod.net"


# -----------------------------------------------------------------------------
# REST API (rest.runpod.io/v1, Bearer auth)
# -----------------------------------------------------------------------------
def _rest(method, path, body=None, timeout=30):
    key = api_key()
    if not key:
        raise RuntimeError("no RunPod API key in environment")
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        f"{REST}{path}", data=data, method=method,
        headers={'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return json.loads(raw) if raw else {}


def list_pods():
    pods = _rest('GET', '/pods')
    return pods if isinstance(pods, list) else (pods.get('pods') or [])


def get_pod(pod_id):
    return _rest('GET', f'/pods/{pod_id}')


def resume_pod(pod_id, gpu_count=1):
    return _rest('POST', f'/pods/{pod_id}/start')


# 24GB+ GPUs that fit VGGT-1B + gsplat; RunPod picks the first AVAILABLE one.
DEFAULT_GPUS = ["NVIDIA GeForce RTX 4090", "NVIDIA RTX A5000", "NVIDIA RTX A6000",
                "NVIDIA A40", "NVIDIA L40S", "NVIDIA L40", "NVIDIA GeForce RTX 3090"]
# devel image ships nvcc (gsplat compiles a CUDA extension against it)
DEFAULT_IMAGE = "runpod/pytorch:2.1.0-py3.10-cuda11.8.0-devel-ubuntu22.04"


def create_pod(name='exo2ego', gpu_types=None, image=None, cloud='COMMUNITY',
               container_gb=60, volume_gb=40, ports=None, env=None, timeout=120):
    """Create a fresh on-demand pod. Returns the created pod dict (incl. id).

    Pass env={'PUBLIC_KEY': '<your id_ed25519.pub>'} so the official images authorize
    your local key for SSH (the account key RunPod injects may differ)."""
    body = {
        'name': name,
        'imageName': image or DEFAULT_IMAGE,
        'gpuTypeIds': gpu_types or DEFAULT_GPUS,
        'gpuTypePriority': 'availability',
        'cloudType': cloud,                 # COMMUNITY = cheaper + more 4090 stock
        'dataCenterPriority': 'availability',
        'gpuCount': 1,
        'containerDiskInGb': container_gb,
        'volumeInGb': volume_gb,
        'volumeMountPath': '/workspace',
        'ports': ports or ['8000/http', '22/tcp'],
        'supportPublicIp': True,            # needed for SSH (public IP + mapped 22)
    }
    if env:
        body['env'] = env
    return _rest('POST', '/pods', body, timeout=timeout)


def delete_pod(pod_id):
    return _rest('DELETE', f'/pods/{pod_id}')


def update_pod(pod_id, **fields):
    """Patch pod fields, e.g. update_pod(id, name='exo2ego RTX4090')."""
    return _rest('PATCH', f'/pods/{pod_id}', fields)


# Ordered preference: MAIN first, BACKUP second. Override with EXO2EGO_PODS
# (comma-separated names or ids). Pods NOT in this list are ignored (so a stray
# 'molmo' pod is never touched). RUNPOD_POD_ID still forces a single specific pod.
DEFAULT_POD_PRIORITY = ["exo2ego RTX4090", "exo2ego A40 (backup)", "exo2ego RTX4000PRO"]


def pod_priority():
    raw = os.environ.get('EXO2EGO_PODS')
    return [s.strip() for s in raw.split(',') if s.strip()] if raw else DEFAULT_POD_PRIORITY


def pick_pod(pods, pod_id=None, name=None):
    """Resolve a SINGLE pod: explicit id > explicit name > the only pod if unambiguous."""
    if pod_id:
        return next((p for p in pods if p['id'] == pod_id), None)
    if name:
        return next((p for p in pods if p.get('name') == name), None)
    return pods[0] if len(pods) == 1 else None


def ordered_candidates(pods):
    """Pods matching the priority list, in priority order (main first). Each priority
    entry matches by exact name or id; unmatched entries are skipped."""
    out = []
    for key in pod_priority():
        m = next((p for p in pods if p.get('name') == key or p['id'] == key), None)
        if m and m not in out:
            out.append(m)
    return out


# -----------------------------------------------------------------------------
# SSH — auto-start the compute server on the pod (zero-touch)
# -----------------------------------------------------------------------------
def _ssh_key_path():
    return os.path.expanduser(os.environ.get('EXO2EGO_SSH_KEY', '~/.ssh/id_ed25519'))


def ssh_targets(pod):
    """Ordered SSH routes to try -> list of (host, port, user).

    1) Direct public IP + mapped 22 (works on the devel pytorch images; supports scp).
    2) RunPod SSH proxy `<podId>@ssh.runpod.io` (works on Jupyter-template pods whose
       direct 22 is dead; no scp — pipe a tarball over stdin instead).
    """
    targets = []
    ip = pod.get('publicIp')
    pub22 = (pod.get('portMappings') or {}).get('22')
    if ip and pub22:
        targets.append((ip, int(pub22), 'root'))
    targets.append(('ssh.runpod.io', 22, pod['id']))
    return targets


def ssh_target(pod):
    """First/best SSH route (back-compat). See ssh_targets()."""
    t = ssh_targets(pod)
    return t[0] if t else None


def start_server_via_ssh(pod, timeout=60):
    """SSH into the pod and launch runpod_serve.sh detached. Tries each SSH route
    (direct, then proxy). Returns (ok, message)."""
    key = _ssh_key_path()
    repo = os.environ.get('EXO2EGO_RUNPOD_REPO', '/workspace/exo2ego')
    srv_port = _port()
    remote = (f"cd {shlex.quote(repo)} && EXO2EGO_REMOTE_PORT={srv_port} "
              f"setsid nohup bash runpod_serve.sh > /workspace/exo2ego_serve.log 2>&1 < /dev/null &")
    errs = []
    for host, port, user in ssh_targets(pod):
        cmd = ['ssh', '-p', str(port),
               '-o', 'StrictHostKeyChecking=no', '-o', 'UserKnownHostsFile=/dev/null',
               '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15']
        if os.path.isfile(key):
            cmd += ['-i', key]
        cmd += [f'{user}@{host}', remote]
        logger.info(f"RunPod: starting compute server via ssh {user}@{host}:{port}")
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except Exception as e:
            errs.append(f"{host}:{port} ssh failed ({e})"); continue
        if r.returncode == 0:
            return True, f"launched runpod_serve.sh via {host}:{port}"
        errs.append(f"{host}:{port} exited {r.returncode}: {(r.stderr or r.stdout).strip()[:120]}")
    return False, "; ".join(errs) or "no SSH route"


# -----------------------------------------------------------------------------
# High-level: ensure a pod is up and serving, then point src.remote at it
# -----------------------------------------------------------------------------
def _bring_up_pod(p, wait, poll):
    """Make ONE pod serving; set EXO2EGO_REMOTE_URL/PORT. Returns (health|None, note)."""
    from src.remote import remote_health
    pid = p['id']
    cport = pod_http_port(p)
    os.environ['EXO2EGO_REMOTE_PORT'] = str(cport)
    url = proxy_url(pid, cport)
    os.environ['EXO2EGO_REMOTE_URL'] = url
    auto_ssh = os.environ.get('EXO2EGO_RUNPOD_SSH', '1') != '0'

    if p.get('desiredStatus') != 'RUNNING':
        logger.info(f"RunPod: starting pod {p.get('name')} ({pid})...")
        try:
            resume_pod(pid)
        except Exception as e:
            # capacity errors ("not enough free GPUs") -> let caller try the next pod
            return None, f"could not start ({e})"
        end = time.time() + 120
        while time.time() < end:
            time.sleep(poll)
            try:
                fresh = get_pod(pid)
            except Exception:
                continue
            if fresh.get('desiredStatus') == 'RUNNING' and fresh.get('publicIp'):
                p = fresh
                break

    def _wait_health(seconds):
        end = time.time() + seconds
        while time.time() < end:
            h = remote_health(timeout=poll)
            if h and h.get('cuda'):
                return h
            time.sleep(poll)
        return None

    h = _wait_health(poll)
    if not h and auto_ssh:
        ok, msg = start_server_via_ssh(p)
        logger.info(f"RunPod: {msg}")
        if ok:
            h = _wait_health(wait)
        else:
            return None, f"server didn't start ({msg})"
    if h:
        return h, f"{h.get('gpu') or 'GPU'} at {url}"
    return None, f"running but /health silent at {url}"


def ensure_pod(wait=240, poll=5):
    """Bring up a pod (MAIN first, then BACKUP) and point src.remote at it. Sets
    EXO2EGO_REMOTE_URL. Returns a status string, or None if there's no API key.
    Never raises — failures come back as a human-readable status string.
    """
    if not api_key():
        return None
    try:
        pods = list_pods()
    except Exception as e:
        return f"RunPod: API key present but the API call failed ({e})."
    if not pods:
        return "RunPod: API key valid but you have no pods — create one (see RUNPOD.md)."

    # explicit single-pod override
    forced = os.environ.get('RUNPOD_POD_ID') or os.environ.get('RUNPOD_POD_NAME')
    if forced:
        p = pick_pod(pods, os.environ.get('RUNPOD_POD_ID'), os.environ.get('RUNPOD_POD_NAME'))
        if p is None:
            return f"RunPod: no pod matching {forced!r}."
        h, note = _bring_up_pod(p, wait, poll)
        return (f"RunPod: {p.get('name')} up — {note}. VGGT + gsplat offload here." if h
                else f"RunPod: {p.get('name')} unavailable — {note}.")

    # priority failover: main -> backup
    candidates = ordered_candidates(pods)
    if not candidates:
        listing = ", ".join(f"{x.get('name')!r}" for x in pods)
        return (f"RunPod: none of your pods {listing} match the priority list "
                f"{pod_priority()}. Rename one or set EXO2EGO_PODS.")
    notes = []
    for i, p in enumerate(candidates):
        role = 'main' if i == 0 else f'backup{i}'
        h, note = _bring_up_pod(p, wait, poll)
        if h:
            extra = f" (failed over from {notes[0][0]})" if notes else ""
            return (f"RunPod: {role} {p.get('name')} up — {note}{extra}. "
                    "VGGT + gsplat offload here.")
        notes.append((p.get('name'), note))
        logger.warning(f"RunPod: {role} {p.get('name')} unavailable — {note}; trying next.")
    detail = "; ".join(f"{n}: {m}" for n, m in notes)
    return f"RunPod: no pod available (tried {len(notes)} in priority order) — {detail}."


if __name__ == '__main__':
    # one-stop diagnostic: key visible? pods? is each pod's compute server answering?
    import urllib.request
    if not api_key():
        print("✗ No RunPod API key visible in THIS process.\n"
              "  Export it and run from the SAME terminal, e.g.:\n"
              "      export RUNPOD_API_KEY=...    (lower/upper case both fine)\n"
              "      .venv/bin/python -m src.runpod_api")
        raise SystemExit(1)
    print(f"✓ API key visible (…{api_key()[-4:]}). Pods:")
    try:
        pods = list_pods()
    except Exception as e:
        print(f"✗ API call failed: {e}")
        raise SystemExit(1)
    if not pods:
        print("  (none) — create a pod first; see RUNPOD.md.")
        raise SystemExit(1)
    for p in pods:
        port = pod_http_port(p)
        url = proxy_url(p['id'], port)
        if p.get('desiredStatus') != 'RUNNING':
            serving = "⚪ pod is stopped (EXITED) — `./gui` will start it on launch"
        else:
            os.environ['EXO2EGO_REMOTE_URL'] = url   # so remote_health (UA-correct) targets it
            from src.remote import remote_health
            health = remote_health(timeout=8)
            serving = (f"🟢 serving {health}" if health
                       else "🔴 /health not answering — server not started on the pod?")
        print(f"  {p['id']:>16}  {p.get('desiredStatus'):<10} {p.get('name')}  "
              f"ports={p.get('ports')}")
        print(f"      {url}  ->  {serving}")
