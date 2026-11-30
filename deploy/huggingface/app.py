"""Hosted public demo adapter; the research model and local API stay unchanged.

Supports two safe public modes:
1. Per-visitor ephemeral sandboxes (``X-Plastic-Sandbox: <token>`` header): each browser tab gets
   isolated ``pub_<token>_*`` sessions (up to 3 per visitor, 32 active globally with LRU eviction),
   full guarded/observational session creation, fork, reset, delete, counterfactual inspection, and
   bounded Sleep when a TTT fast-weight model is active.
2. Shared fallback (no sandbox header): exposes the fixed ``demo_text`` (+ research/child) sessions
   with bounded chat, counterfactual, reset, resume, and Sleep.

Concurrent mutating requests enter a short async FIFO queue rather than immediately failing with 503.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
import re
import secrets
import time

from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from deploy.huggingface.pretrained import GUARDED_HARNESS, MODEL_ID, NATIVE_HARNESS, active_spec

MAX_BODY = 8192
DEMO_SESSION = 'demo_text'

SANDBOX_HEADER = b'x-plastic-sandbox'
SANDBOX_TOKEN_RE = re.compile(r'^[A-Za-z0-9_-]{6,32}$')
MAX_SANDBOX_PER_VISITOR = 3
MAX_SANDBOX_TOTAL = 32
SANDBOX_TTL_SECONDS = 1800
SANDBOX_MAX_POS = 2048
SHARED_MAX_POS = 4096

# Hosted sleep is bounded: cheap methods, the fast-weight target, a few steps, a few probes. The GPU is
# shared with chat, so one run at a time. Everything else uses the server's defaults.
SLEEP_LIMITS = {'methods': ('anchor', 'replay'), 'target': 'w0', 'steps': 10, 'seq_len': 256, 'batch_size': 1,
                'replay_rows': 8, 'heldout_rows': 2, 'probes': 6, 'probe_chars': 300}
SLEEP_DEFAULTS = {'method': 'anchor', 'target': 'w0', 'steps': 5, 'seq_len': 256, 'batch_size': 1, 'replay_rows': 8, 'heldout_rows': 2, 'anchor_lambda': 0.5}
SLEEP_KEYS = set(SLEEP_DEFAULTS) | {'sessions', 'probes'}

VALID_CF_ARMS = {'frozen', 'anchor', 'unguarded', 'adapted'}


def _integer(value, low, high):
    return type(value) is int and low <= value <= high


def _number(value, low, high):
    return type(value) in (int, float) and math.isfinite(value) and low <= value <= high


def _valid_body(action, body):
    if not isinstance(body, dict):
        return False
    if action in ('reset', 'resume'):
        return not body
    if action == 'fork':
        return set(body) <= {'child_session_id'} and body.get('child_session_id') is None
    if not (body.get('seed') is None or _integer(body['seed'], 0, 2**32 - 1)):
        return False
    if action == 'chat':
        return (
            set(body) <= {'prompt', 'max_new_tokens', 'temperature', 'top_k', 'seed'}
            and isinstance(body.get('prompt'), str) and len(body['prompt']) <= 1024
            and _integer(body.get('max_new_tokens', 128), 0, 128)
            and _number(body.get('temperature', 0.7), 0.01, 5)
            and _integer(body.get('top_k', 50), 0, 8192)
        )
    if action == 'counterfactual':
        arms = body.get('arms')
        if arms is not None:
            if not (isinstance(arms, list) and 1 <= len(arms) <= 3 and all(isinstance(a, str) and a in VALID_CF_ARMS for a in arms)):
                return False
        tx_start = body.get('turn_tx_start')
        if tx_start is not None and not _integer(tx_start, 0, 10**9):
            return False
        return (
            set(body) <= {'prompt', 'turn_tx_start', 'arms', 'max_new_tokens', 'temperature', 'top_k', 'seed'}
            and isinstance(body.get('prompt'), str) and 0 < len(body['prompt']) <= 1024
            and _integer(body.get('max_new_tokens', 64), 0, 96)
            and _number(body.get('temperature', 0.7), 0.01, 5)
            and _integer(body.get('top_k', 40), 0, 8192)
        )
    return False


def _sandbox_create_body(body, allowed_models, token):
    """Validate and rewrite a sandbox POST /api/sessions payload to a bounded pub_<token>_* session."""
    if not isinstance(body, dict) or not set(body) <= {'model_id', 'harness'}:
        return None
    mid = body.get('model_id')
    if not isinstance(mid, str) or mid not in allowed_models:
        return None
    raw_h = body.get('harness') or {}
    if not isinstance(raw_h, dict) or not set(raw_h) <= {'log_only', 'freeze_on_alarm', 'alarm_cooldown', 'learn_from_generation', 'enable_budget'}:
        return None
    log_only = bool(raw_h.get('log_only', False))
    cooldown = raw_h.get('alarm_cooldown', 3 if not log_only else 0)
    if not _integer(cooldown, 0, 10):
        return None
    base = NATIVE_HARNESS.to_dict() if log_only else GUARDED_HARNESS.to_dict()
    base['log_only'] = log_only
    base['alarm_cooldown'] = cooldown
    if 'freeze_on_alarm' in raw_h:
        base['freeze_on_alarm'] = bool(raw_h['freeze_on_alarm'])
    if 'learn_from_generation' in raw_h:
        base['learn_from_generation'] = bool(raw_h['learn_from_generation'])
    if 'enable_budget' in raw_h:
        base['enable_budget'] = bool(raw_h['enable_budget'])
    sid = f'pub_{token}_{secrets.token_hex(4)}'
    return {'model_id': mid, 'session_id': sid, 'harness': base}


def public_sleep_body(body, public_sessions):
    """The body actually forwarded for a hosted sleep, or None when the visitor's body is invalid. Every bounded
    field is materialized from the public defaults so the server never applies its richer local defaults;
    omitted sessions mean every public session."""
    L = SLEEP_LIMITS
    if not isinstance(body, dict) or not set(body) <= SLEEP_KEYS:
        return None
    out = {**SLEEP_DEFAULTS, **{k: v for k, v in body.items() if k in SLEEP_DEFAULTS}}
    if out['method'] not in L['methods'] or out['target'] != L['target']:
        return None
    if not (_integer(out['steps'], 1, L['steps']) and _integer(out['seq_len'], 32, L['seq_len'])
            and _integer(out['batch_size'], 1, L['batch_size']) and _integer(out['replay_rows'], 0, L['replay_rows'])
            and _integer(out['heldout_rows'], 0, L['heldout_rows']) and _number(out['anchor_lambda'], 0, 1)):
        return None
    sessions = body.get('sessions')
    if sessions is not None and not (isinstance(sessions, list) and sessions and set(sessions) <= set(public_sessions)):
        return None
    out['sessions'] = list(sessions) if sessions else list(public_sessions)
    probes = body.get('probes')
    if probes is not None:
        if not (isinstance(probes, list) and 1 <= len(probes) <= L['probes']):
            return None
        for p in probes:
            if not (isinstance(p, dict) and set(p) <= {'question', 'answer', 'paraphrase'}
                    and isinstance(p.get('question'), str) and 0 < len(p['question']) <= L['probe_chars']
                    and isinstance(p.get('answer'), str) and 0 < len(p['answer']) <= 100
                    and (p.get('paraphrase') is None or (isinstance(p['paraphrase'], str) and len(p['paraphrase']) <= L['probe_chars']))):
                return None
        out['probes'] = probes
    return out


# Hosted research models listed beside the pinned model when present (and not already the pinned model).
PUBLIC_RESEARCH_SESSIONS = {'lm_wikitext_l4': 'demo_core'}


def research_harness():
    from plastic.harness.config import HarnessConfig
    return HarnessConfig(log_only=False, freeze_on_alarm=False, learn_from_generation=True)


def ensure_research_sessions(store, *, root_model_id: str | None = None):
    """Create each hosted research session once; preserve compatible state and refuse a silent switch."""
    if store is None:
        return
    known = {rec['model_id'] for rec in store.list_models()}
    harness = research_harness()
    for mid, sid in PUBLIC_RESEARCH_SESSIONS.items():
        if mid not in known or mid == root_model_id:
            continue
        if not store.session_exists(sid):
            store.create_session(sid, model_id=mid, domain='text', harness_cfg=harness)
        else:
            meta = store.load_session_meta(sid)
            if meta['model_id'] != mid or meta['domain'] != 'text':
                raise ValueError(f'{sid} belongs to another model or domain; choose a fresh ARTIFACTS_ROOT')
            if meta['harness'] != harness.to_dict():
                raise ValueError(f'Existing {sid} has different controls; choose a fresh ARTIFACTS_ROOT')
            store.verify_session_model(sid)


# Shared demo (no X-Plastic-Sandbox header) vs private visitor sandbox capabilities.
PUBLIC_CAPABILITIES = {
    'create_session': False, 'fork': False, 'reset': True, 'delete': False,
    'resume': True, 'calibrate': False, 'sleep': False, 'counterfactual': True,
}
SANDBOX_CAPABILITIES = {
    'create_session': True, 'fork': True, 'reset': True, 'delete': True,
    'resume': True, 'calibrate': False, 'sleep': False, 'counterfactual': True,
}


def _extract_sandbox_token(scope) -> str | None:
    for k, v in scope.get('headers') or ():
        if k.lower() == SANDBOX_HEADER:
            val = v.decode('latin-1', errors='ignore').strip()
            if SANDBOX_TOKEN_RE.fullmatch(val):
                return val
            return ''  # explicitly invalid token
    return None


class PublicDemoGate:
    """Expose the hosted workbench without changing the local research API.

    Supports ephemeral per-visitor sandboxes (``X-Plastic-Sandbox``) with LRU eviction and an async
    FIFO queue so concurrent visitors wait briefly instead of receiving immediate 503 errors.
    """

    def __init__(
        self,
        app,
        store=None,
        device='cpu',
        model_id=MODEL_ID,
        *,
        sandbox_enabled: bool = True,
        queue_timeout: float = 15.0,
        max_queue: int = 4,
    ):
        self.app = app
        self.store = store
        self.device = device
        self.model_id = model_id
        self.sandbox_enabled = bool(sandbox_enabled)
        self.queue_timeout = float(queue_timeout)
        self.max_queue = int(max_queue)
        self.busy = asyncio.Lock()
        self._waiters = 0
        self._sandbox_touch: dict[str, float] = {}

    # ------------------------------------------------------------------ the public catalog
    def public_models(self):
        """The pinned model's lineage, then the hosted research models present in the store."""
        lineage = self.lineage_models()
        if self.store is None:
            return lineage
        known = {rec['model_id'] for rec in self.store.list_models()}
        return lineage + [m for m in PUBLIC_RESEARCH_SESSIONS if m in known and m not in lineage]

    def lineage_models(self):
        """The pinned model and every model sleep derived from it, root first."""
        if self.store is None:
            return [self.model_id]
        by_parent = {}
        for rec in self.store.list_models():
            by_parent.setdefault(rec.get('parent_model_id'), []).append(rec['model_id'])
        out, queue = [], [self.model_id]
        while queue:
            mid = queue.pop(0)
            if mid in out:
                continue
            out.append(mid)
            queue.extend(sorted(by_parent.get(mid, [])))
        return out

    def public_sessions(self, models=None):
        models = self.public_models() if models is None else models
        if self.store is None:
            return [DEMO_SESSION]
        records = {rec['session_id']: rec for rec in self.store.list_sessions()}
        out = []
        for mid in models:
            sid = DEMO_SESSION if mid == self.model_id else PUBLIC_RESEARCH_SESSIONS.get(mid, f'demo_{mid}')
            if sid in records and records[sid].get('model_id') == mid:
                out.append(sid)
        return out

    def _sandbox_prefix(self, token: str) -> str:
        return f'pub_{token}_'

    def _evict_sandboxes(self) -> None:
        """Evict idle or over-cap ephemeral sandbox sessions (LRU)."""
        if self.store is None:
            return
        now = time.time()
        all_pub = [s for s in self.store.list_sessions() if str(s['session_id']).startswith('pub_')]
        for rec in all_pub:
            sid = rec['session_id']
            self._sandbox_touch.setdefault(sid, float(rec.get('updated_at_unix') or now))
        # drop expired
        to_drop: list[str] = [
            rec['session_id'] for rec in all_pub
            if now - self._sandbox_touch.get(rec['session_id'], now) > SANDBOX_TTL_SECONDS
        ]
        remaining = [rec['session_id'] for rec in all_pub if rec['session_id'] not in to_drop]
        if len(remaining) > MAX_SANDBOX_TOTAL:
            remaining.sort(key=lambda sid: self._sandbox_touch.get(sid, 0.0))
            to_drop.extend(remaining[: len(remaining) - MAX_SANDBOX_TOTAL])
        reg = getattr(getattr(self.app, 'state', None), 'registry', None)
        for sid in to_drop:
            self._sandbox_touch.pop(sid, None)
            if reg is not None:
                reg.close(sid)
            try:
                self.store.delete_session(sid)
            except FileNotFoundError:
                pass

    def sandbox_sessions(self, token: str, models=None, *, auto_provision: bool = True) -> list[str]:
        if self.store is None:
            return [f'pub_{token}_main']
        models = self.public_models() if models is None else models
        prefix = self._sandbox_prefix(token)
        self._evict_sandboxes()
        records = [
            rec for rec in self.store.list_sessions()
            if str(rec['session_id']).startswith(prefix) and rec.get('model_id') in models
        ]
        if not records and auto_provision and self.model_id in {m['model_id'] for m in self.store.list_models()}:
            main_sid = f'{prefix}main'
            mrec = self.store.load_model_record(self.model_id)
            h = NATIVE_HARNESS if mrec.get('backend') == 'qwen' else GUARDED_HARNESS
            if not self.store.session_exists(main_sid):
                self.store.create_session(main_sid, model_id=self.model_id, domain='text', harness_cfg=h)
            self._sandbox_touch[main_sid] = time.time()
            self._evict_sandboxes()
            return [main_sid]
        # root model's sessions first, then newest
        model_rank = {m: i for i, m in enumerate(models)}
        records.sort(key=lambda r: (model_rank.get(r['model_id'], 999), -int(r.get('created_at_unix') or 0)))
        for r in records:
            self._sandbox_touch[r['session_id']] = time.time()
        return [r['session_id'] for r in records]

    def sleep_enabled(self):
        if self.store is None:
            return False
        try:
            return self.store.load_model_record(self.model_id).get('backend') == 'ttt'
        except (FileNotFoundError, KeyError):
            return False

    def capabilities(self, *, sandbox: bool = False):
        base = SANDBOX_CAPABILITIES if sandbox else PUBLIC_CAPABILITIES
        return {**base, 'sleep': self.sleep_enabled()}

    def ensure_child_sessions(self):
        """A demo session for every accepted sleep child, so a visitor can ask the child what the parent was taught."""
        if self.store is None:
            return
        for mid in self.lineage_models()[1:]:
            sid = f'demo_{mid}'
            if not self.store.session_exists(sid):
                self.store.create_session(sid, model_id=mid, domain='text', harness_cfg=GUARDED_HARNESS)

    def sleep_running(self):
        jobs = getattr(getattr(self.app, 'state', None), 'sleep_jobs', None)
        return jobs is not None and any(j.get('status') == 'running' for j in jobs.list())

    # ------------------------------------------------------------------ the gate
    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or not scope['path'].startswith('/api'):
            return await self.app(scope, receive, send)
        path, method = scope['path'], scope['method']

        async def reject(status, message):
            await JSONResponse({'detail': message}, status_code=status)(scope, receive, send)

        raw_token = _extract_sandbox_token(scope) if self.sandbox_enabled else None
        if raw_token == '':
            return await reject(400, 'Invalid X-Plastic-Sandbox header format.')
        sandbox_mode = raw_token is not None

        models = self.public_models()
        sleep_on = self.sleep_enabled()
        if sleep_on and not sandbox_mode:
            self.ensure_child_sessions()
        sessions = self.sandbox_sessions(raw_token, models) if sandbox_mode else self.public_sessions(models)

        reads = ('/api/health', '/api/models', '/api/sessions')
        session_read = re.fullmatch(r'/api/sessions/([^/]+)(?:/(state|transactions))?', path)
        session_read_ok = bool(session_read and session_read.group(1) in sessions)
        model_read = re.fullmatch(r'/api/models/([^/]+)', path)
        model_read_ok = bool(model_read and model_read.group(1) in models)
        sleep_read_ok = bool(sleep_on and re.fullmatch(r'/api/sleep(?:/[^/]+)?', path))

        if method in ('GET', 'HEAD'):
            if path not in reads and not session_read_ok and not model_read_ok and not sleep_read_ok:
                return await reject(404, 'Not available in this demo.')
            if self.store is not None and path in reads:
                from plastic.api.service import model_summary, sanitize
                by_id = {rec['model_id']: rec for rec in self.store.list_models()}
                recs = [by_id[m] for m in models if m in by_id]
                by_session = {rec['session_id']: rec for rec in self.store.list_sessions()}
                sess = [by_session[sid] for sid in sessions if sid in by_session]
                if path == '/api/models':
                    result = [model_summary(self.store, rec) for rec in recs]
                elif path == '/api/sessions':
                    result = sess
                else:
                    result = {
                        'ok': True, 'artifacts_root': self.store.root, 'device': self.device,
                        'n_models': len(recs), 'n_sessions': len(sess),
                        'capabilities': self.capabilities(sandbox=sandbox_mode),
                        'public': True,
                        'sandbox': sandbox_mode,
                        'default_model': self.model_id,
                    }
                return await JSONResponse(sanitize(result))(scope, receive, send)
            return await self.app(scope, receive, send)

        # DELETE /api/sessions/{sid} (sandbox only, strictly own session)
        delete_match = re.fullmatch(r'/api/sessions/([^/]+)', path)
        if method == 'DELETE':
            if sandbox_mode and delete_match and delete_match.group(1) in sessions:
                self._sandbox_touch.pop(delete_match.group(1), None)
                return await self.app(scope, receive, send)
            return await reject(403, 'This action is unavailable in the shared demo.')

        # POST actions
        create_match = sandbox_mode and path == '/api/sessions'
        action_match = re.fullmatch(r'/api/sessions/([^/]+)/(chat|counterfactual|reset|resume|fork)', path)
        sleep_match = sleep_on and re.fullmatch(rf'/api/models/({re.escape(self.model_id)})/sleep', path)

        action_allowed = False
        sid, action = None, None
        if create_match:
            action, action_allowed = 'create', True
        elif action_match and action_match.group(1) in sessions:
            sid, action = action_match.groups()
            action_allowed = (action != 'fork') or sandbox_mode
        elif sleep_match:
            action, action_allowed = 'sleep', True

        if method != 'POST' or not action_allowed:
            return await reject(403, 'This action is unavailable in the shared demo.')

        raw = bytearray()
        while True:
            msg = await receive()
            if msg['type'] == 'http.disconnect':
                return
            raw.extend(msg.get('body', b''))
            if len(raw) > MAX_BODY:
                return await reject(413, 'The public demo accepts request bodies up to 8 KiB.')
            if not msg.get('more_body', False):
                break
        try:
            body = json.loads(raw or b'{}')
            if action == 'create':
                if len(sessions) >= MAX_SANDBOX_PER_VISITOR:
                    return await reject(409, f'Sandbox limit reached ({MAX_SANDBOX_PER_VISITOR} sessions). Delete or reset a session first.')
                rewritten = _sandbox_create_body(body, models, raw_token)
                valid = rewritten is not None
                if valid:
                    raw = bytearray(json.dumps(rewritten).encode('utf-8'))
            elif action == 'fork':
                if len(sessions) >= MAX_SANDBOX_PER_VISITOR:
                    return await reject(409, f'Sandbox limit reached ({MAX_SANDBOX_PER_VISITOR} sessions). Delete a session before forking.')
                valid = _valid_body('fork', body)
                if valid:
                    child_sid = f'pub_{raw_token}_{secrets.token_hex(4)}'
                    raw = bytearray(json.dumps({'child_session_id': child_sid}).encode('utf-8'))
            elif action == 'sleep':
                root_sessions = [
                    s for s in sessions
                    if self.store is None or self.store.load_session_meta(s).get('model_id') == self.model_id
                ]
                forwarded = public_sleep_body(body, root_sessions)
                valid = forwarded is not None
                if valid:
                    raw = bytearray(json.dumps(forwarded).encode('utf-8'))
            else:
                valid = _valid_body(action, body)
        except (ValueError, TypeError, OverflowError):
            valid = False
        if not valid:
            if action == 'sleep':
                return await reject(422, 'Hosted sleep accepts anchor or replay on W0, up to 10 steps, 256 tokens, batch 1, 8 replay rows, 2 held-out rows and 6 probes, over the public sessions.')
            if action == 'create':
                return await reject(422, 'Choose a listed model and valid guarded/observational harness settings.')
            if action == 'counterfactual':
                return await reject(422, 'Use a prompt up to 1024 characters, 0–96 output tokens, valid arms, and finite sampling settings.')
            return await reject(422, 'Use a prompt up to 1024 characters, 0–128 output tokens, and valid numeric settings.')
        if action == 'sleep' and self.sleep_running():
            return await reject(409, 'A sleep run is already in progress. Wait for its card to finish.')

        # Async FIFO queue with bounded depth & wait timeout (eliminates instant 503 contention)
        if self.busy.locked():
            if self._waiters >= self.max_queue:
                return await reject(429, 'Too many concurrent requests queued. Retry shortly.')
            self._waiters += 1
            try:
                await asyncio.wait_for(self.busy.acquire(), timeout=self.queue_timeout)
            except asyncio.TimeoutError:
                return await reject(503, 'Another visitor is using the demo worker. Retry shortly.')
            finally:
                self._waiters -= 1
        else:
            await self.busy.acquire()

        try:
            if self.store is not None and action == 'chat' and sid is not None:
                meta = self.store.load_session_meta(sid)
                max_pos = SANDBOX_MAX_POS if sandbox_mode else SHARED_MAX_POS
                if int(meta.get('pos', 0)) >= max_pos:
                    return await reject(409, 'This session reached its context limit. Reset it before continuing.')
            if sid is not None and sandbox_mode:
                self._sandbox_touch[sid] = time.time()
            sent = False

            async def replay():
                nonlocal sent
                if not sent:
                    sent = True
                    return {'type': 'http.request', 'body': bytes(raw), 'more_body': False}
                return await receive()

            return await self.app(scope, replay, send)
        finally:
            self.busy.release()


def pick_device() -> str:
    import torch
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def create_demo(artifacts_root: str, dashboard_dist: str, device: str = 'cpu', *, model_id: str | None = None):
    from plastic.api.app import create_app
    root_model = model_id or active_spec().model_id
    app = create_app(artifacts_root, device=device, public=True, capabilities=PUBLIC_CAPABILITIES)
    dist = Path(dashboard_dist)
    page = (dist / 'index.html').read_text(encoding='utf-8')
    app.mount('/assets', StaticFiles(directory=dist / 'assets'), name='assets')

    @app.get('/', response_class=HTMLResponse)
    def index():
        return page

    ensure_research_sessions(app.state.store, root_model_id=root_model)
    sandbox_enabled = os.environ.get('PUBLIC_SANDBOX', '1').strip().lower() not in ('0', 'false', 'no')
    return PublicDemoGate(app, app.state.store, device, model_id=root_model, sandbox_enabled=sandbox_enabled)


def init_demo_store(source: Path, root: Path, spec):
    """Prepare the demo store. On CPU PlasticCore (or when Hub-owned text/ exists), register text/;
    on GPU Cloud Run built from GitHub (no text/ directory), initialize a clean ArtifactStore."""
    from deploy.huggingface.prepare import prepare_store
    from plastic.store import ArtifactStore

    if spec.kind == 'plastic' or (source / 'text' / 'manifest.json').exists():
        return prepare_store(source, root, seed_sessions=False)
    store = ArtifactStore(str(root))
    store.ensure()
    store.ensure_sessions()
    return store


def _cpu_threads() -> int:
    """Choose PyTorch CPU thread count without oversubscribing cgroup-limited containers (e.g. HF cpu-basic 2 vCPU)."""
    env = os.environ.get('PUBLIC_THREADS', '').strip()
    if env.isdigit() and int(env) > 0:
        return int(env)
    # Linux cgroup v2 quota (e.g. "200000 100000" -> 2 vCPUs) prevents 8-thread OpenMP thrashing on 2-vCPU hosts
    try:
        raw = Path('/sys/fs/cgroup/cpu.max').read_text(encoding='utf-8').strip().split()
        if len(raw) == 2 and raw[0] != 'max':
            quota, period = int(raw[0]), int(raw[1])
            if quota > 0 and period > 0:
                return max(1, min(4, quota // period))
    except OSError:
        pass
    return max(1, min(2, os.cpu_count() or 2))


def main():
    import torch
    import uvicorn
    from deploy.huggingface.pretrained import prepare_pretrained_sessions
    torch.set_num_threads(_cpu_threads())
    device = pick_device()
    spec = active_spec()
    print(f'[demo] model {spec.model_id} ({spec.kind}), device {device}, torch {torch.__version__}, threads {torch.get_num_threads()}', flush=True)
    root = os.environ.get('ARTIFACTS_ROOT', '/tmp/plastic-demo')
    store = init_demo_store(Path('.'), Path(root), spec)
    prepare_pretrained_sessions(store, Path(os.environ.get('PUBLIC_CHECKPOINT', os.environ.get('QWEN_CHECKPOINT', '/opt/public-model'))), spec=spec)
    app = create_demo(root, os.environ.get('DASHBOARD_DIST', 'dashboard/dist'), device, model_id=spec.model_id)
    uvicorn.run(app, host='0.0.0.0', port=int(os.environ.get('PORT', '7860')), access_log=False)


if __name__ == '__main__':
    main()
