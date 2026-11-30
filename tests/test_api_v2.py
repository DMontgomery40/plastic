"""Contract and regression tests for Plastic v2 API, Counterfactual Inspector, Sandbox isolation, and Deployment artifacts."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient

from deploy.huggingface.app import PublicDemoGate
from plastic.api.app import create_app
from plastic.api.registry import ModelCachingStore, SessionRegistry
from plastic.config import ModelConfig
from plastic.data.text import encode_documents_to_bin
from plastic.harness.canary import CanarySuite
from plastic.harness.config import HarnessConfig
from plastic.store import ArtifactStore
from plastic.tokenizer.bpe import Tokenizer
from plastic.train.loop import TrainConfig, train

DOCS = [
    "alpha beta gamma delta epsilon zeta eta theta " * 60,
    "one two three four five six seven eight nine " * 60,
]
PROMPT_A = "alpha beta gamma delta epsilon alpha beta gamma"
PROMPT_B = "one two three four five six one two three"


@pytest.fixture(scope="module")
def v2_env(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("api_v2"))
    data_dir = os.path.join(root, "data", "tiny")
    os.makedirs(data_dir)
    tok = Tokenizer.train(DOCS, vocab_size=300)
    tok.save(os.path.join(data_dir, "tokenizer.json"))
    n_train = encode_documents_to_bin(tok, DOCS, os.path.join(data_dir, "train.bin"))
    n_val = encode_documents_to_bin(tok, DOCS, os.path.join(data_dir, "validation.bin"))
    with open(os.path.join(data_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "corpus": "tiny",
                "vocab_size": tok.vocab_size,
                "splits": {"train": n_train, "validation": n_val, "test": 0},
                "created_at_unix": int(time.time()),
                "tokenizer_lines": len(DOCS),
            },
            f,
        )
    mid = train(
        TrainConfig(
            domain="text",
            model=ModelConfig(d_model=32, n_heads=2, n_layers=2, chunk=8, vocab_size=tok.vocab_size),
            artifacts_root=root, model_id="lm_wikitext_l4", data_dir=data_dir, steps=4, batch_size=2,
            seq_len=32, warmup_steps=1, eval_every=0, save_every=0, eval_batches=1, log_every=1,
            device="cpu", mqar_frac=0.0,
        ),
        log=lambda s: None,
    )
    store = ArtifactStore(root)
    CanarySuite.default_text(
        os.path.join(data_dir, "validation.bin"), vocab_size=tok.vocab_size, n_probe=2, probe_len=16
    ).save(store.canary_path(mid))
    app = create_app(root, device="cpu")
    with TestClient(app) as client:
        yield SimpleNamespace(client=client, app=app, store=store, root=root, model_id=mid)


def test_b2_reset_emits_trace_marker_and_preserves_monotonic_tx_ranges(v2_env):
    sid = "b2_reset_chronology"
    r = v2_env.client.post("/api/sessions", json={
        "model_id": v2_env.model_id,
        "session_id": sid,
        "harness": {"enable_projection": False, "budget_chunk": 0.4},
    })
    assert r.status_code == 200
    c1 = v2_env.client.post(f"/api/sessions/{sid}/chat", json={"prompt": PROMPT_A, "max_new_tokens": 4, "seed": 1}).json()
    assert c1["summary"]["budget_chunk"] == 0.4
    c2 = v2_env.client.post(f"/api/sessions/{sid}/chat", json={"prompt": PROMPT_B, "max_new_tokens": 4, "seed": 2}).json()
    assert v2_env.client.post(f"/api/sessions/{sid}/reset").status_code == 200
    c3 = v2_env.client.post(f"/api/sessions/{sid}/chat", json={"prompt": PROMPT_A, "max_new_tokens": 4, "seed": 3}).json()

    detail = v2_env.client.get(f"/api/sessions/{sid}").json()
    trace = detail["trace"]
    assert [t["kind"] for t in trace] == ["chat", "chat", "reset", "chat"]
    assert trace[0]["tx_start"] == 0 and trace[0]["tx_end"] > 0
    assert trace[1]["tx_start"] == trace[0]["tx_end"] and trace[1]["tx_end"] > trace[1]["tx_start"]
    assert trace[2]["tx_index"] == trace[1]["tx_end"] and trace[2]["pos_end"] == 0
    assert trace[3]["tx_start"] == trace[1]["tx_end"] and trace[3]["tx_end"] > trace[3]["tx_start"]
    assert c2["summary"]["n_transactions"] == trace[2]["tx_index"]
    assert c3["summary"]["n_transactions"] == trace[3]["tx_end"]


def test_transactions_tail_query_returns_newest_slice(v2_env):
    sid = "b2_reset_chronology"
    all_tx = v2_env.client.get(f"/api/sessions/{sid}/transactions", params={"limit": 500}).json()
    assert all_tx["total"] >= 3
    tail = v2_env.client.get(f"/api/sessions/{sid}/transactions", params={"tail": 2}).json()
    assert tail["total"] == all_tx["total"]
    assert len(tail["items"]) == 2
    assert [x["index"] for x in tail["items"]] == [x["index"] for x in all_tx["items"][-2:]]


def test_counterfactual_is_non_mutating_and_deterministic(v2_env):
    sid = "cf_non_mutating"
    v2_env.client.post("/api/sessions", json={
        "model_id": v2_env.model_id,
        "session_id": sid,
        "harness": {"enable_projection": False, "log_only": False},
    })
    chat_res = v2_env.client.post(f"/api/sessions/{sid}/chat", json={"prompt": PROMPT_A, "max_new_tokens": 6, "seed": 42}).json()
    before_detail = v2_env.client.get(f"/api/sessions/{sid}").json()
    before_state = v2_env.client.get(f"/api/sessions/{sid}/state").json()
    tx_start = chat_res["transactions"][0]["index"]

    req = {"prompt": PROMPT_A, "turn_tx_start": tx_start, "arms": ["frozen", "anchor", "unguarded"], "max_new_tokens": 6, "seed": 42}
    cf1 = v2_env.client.post(f"/api/sessions/{sid}/counterfactual", json=req)
    assert cf1.status_code == 200, cf1.text
    b1 = cf1.json()
    cf2 = v2_env.client.post(f"/api/sessions/{sid}/counterfactual", json=req).json()

    # Exact determinism across repeated calls with same seed
    assert b1["seed"] == 42 and b1["matched_snapshot"] is True
    assert b1["arms"]["frozen"]["completion"] == cf2["arms"]["frozen"]["completion"]
    assert b1["arms"]["anchor"]["completion"] == cf2["arms"]["anchor"]["completion"]
    assert b1["arms"]["unguarded"]["completion"] == cf2["arms"]["unguarded"]["completion"]
    assert b1["actual_completion"] == chat_res["completion"]
    assert len(b1["per_layer_delta_w"]) == 2
    assert b1["turn_delta_w_norm"] > 0.0
    assert b1["delta_logp_vs_frozen"] is None or isinstance(b1["delta_logp_vs_frozen"], float)

    # Strictly non-mutating: session state, pos, and transaction count unchanged
    after_detail = v2_env.client.get(f"/api/sessions/{sid}").json()
    after_state = v2_env.client.get(f"/api/sessions/{sid}/state").json()
    assert after_detail["summary"]["pos"] == before_detail["summary"]["pos"]
    assert after_detail["summary"]["n_transactions"] == before_detail["summary"]["n_transactions"]
    assert after_state == before_state


def test_counterfactual_matched_seed_on_unseeded_readonly_turn(v2_env):
    """Regression: chat(seed=None) draws and records an explicit RNG seed so counterfactual(seed=None)
    replays with the exact same seed — on a read-only (zero-write) turn, Frozen must match Actual bit-for-bit."""
    sid = "cf_unseeded_readonly"
    v2_env.client.post("/api/sessions", json={
        "model_id": v2_env.model_id,
        "session_id": sid,
        "harness": {"enable_projection": False, "log_only": False},
    })
    # Force session into read_only before the turn so Actual writes nothing (identical to Frozen)
    with v2_env.app.state.registry.use(sid) as sess:
        sess.runner.read_only = True
        sess.runner.read_only_reason = "manual_test"
        sess._persist([])

    chat_res = v2_env.client.post(
        f"/api/sessions/{sid}/chat",
        json={"prompt": PROMPT_A, "max_new_tokens": 8, "temperature": 0.8, "top_k": 40, "seed": None},
    ).json()
    tx_start = chat_res["transactions"][0]["index"]
    cf = v2_env.client.post(
        f"/api/sessions/{sid}/counterfactual",
        json={
            "prompt": PROMPT_A,
            "turn_tx_start": tx_start,
            "arms": ["frozen"],
            "max_new_tokens": 8,
            "temperature": 0.8,
            "top_k": 40,
            "seed": None,
        },
    ).json()

    assert cf["matched_snapshot"] is True
    assert isinstance(cf["seed"], int) and cf["seed"] >= 0
    assert cf["turn_delta_w_norm"] == 0.0
    assert cf["arms"]["frozen"]["completion"] == cf["actual_completion"] == chat_res["completion"]
    if cf["delta_logp_vs_frozen"] is not None:
        assert abs(cf["delta_logp_vs_frozen"]) < 1e-5


def test_b7_model_caching_store_shares_pretrained_backend_across_sessions(tmp_path, monkeypatch):
    import sys
    import types

    load_calls = []

    class _FakeModel:
        pass

    class _FakeTokenizer:
        eos_token_id = 2

    class _FakeTTTBackend:
        def __init__(self, ckpt_dir, device, dtype):
            self.model = _FakeModel()
            self.tokenizer = _FakeTokenizer()
            self.checkpoint_digest = "digest-abc"
            self.ckpt_dir = ckpt_dir
            self.device = device
            self.dtype = dtype

        def signal_names(self):
            return ("chunk_loss", "surprise_mean", "log_delta_norm", "log_write_norm")

        def writes_for_source(self, source):
            return True

        def init_state(self):
            return SimpleNamespace(pos=0)

        def clone(self, s):
            return SimpleNamespace(pos=s.pos)

        def position(self, s):
            return s.pos

        def state_norms(self, s):
            return {"fast_weight_norm": [1.0], "fast_weight_norm_total": 1.0}

        def state_delta(self, a, b):
            return [torch.zeros(1)]

        @classmethod
        def load(cls, ckpt_dir, *, device="cpu", dtype=torch.float32, scan_checkpoint_groups=0):
            load_calls.append((ckpt_dir, str(device), dtype))
            return cls(ckpt_dir, device, dtype)

    fake_pkg = types.ModuleType("plastic.backends.ttt_lm")
    fake_mod = types.ModuleType("plastic.backends.ttt_lm.backend")
    fake_mod.TTTBackend = _FakeTTTBackend  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "plastic.backends.ttt_lm", fake_pkg)
    monkeypatch.setitem(sys.modules, "plastic.backends.ttt_lm.backend", fake_mod)

    ckpt = tmp_path / "ttt_ckpt"
    ckpt.mkdir()
    reg = SessionRegistry(str(tmp_path / "store"), device="cpu")
    reg.store.register_model("ttt_cached", {
        "backend": "ttt", "domain": "text", "status": "completed",
        "params": 100, "checkpoint_dir": str(ckpt), "checkpoint_digest": "digest-abc", "chunk": 16,
    })
    s1 = reg.create(model_id="ttt_cached", session_id="s1", harness=HarnessConfig())
    s2 = reg.create(model_id="ttt_cached", session_id="s2", harness=HarnessConfig())
    s3 = reg.create(model_id="ttt_cached", session_id="s3", harness=HarnessConfig())

    assert len(load_calls) == 1
    assert s1.backend is s2.backend is s3.backend
    assert id(s1.backend.model) == id(s2.backend.model) == id(s3.backend.model)

    # drop_model evicts the cached pretrained backend
    reg.invalidate_model("ttt_cached")
    s4 = reg.create(model_id="ttt_cached", session_id="s4", harness=HarnessConfig())
    assert len(load_calls) == 2
    assert s4.backend is not s1.backend


def test_b8_sandbox_isolation_and_per_visitor_caps(v2_env):
    gate = PublicDemoGate(v2_env.app, v2_env.store, device="cpu", model_id=v2_env.model_id, sandbox_enabled=True)
    hdr_a = {"X-Plastic-Sandbox": "visitorA_1234"}
    hdr_b = {"X-Plastic-Sandbox": "visitorB_5678"}

    with TestClient(gate) as client:
        # Invalid sandbox token rejected
        assert client.get("/api/health", headers={"X-Plastic-Sandbox": "bad!"}).status_code == 400

        # Visitor A auto-provisions an isolated pub_visitorA_1234_main session in Guarded mode
        ha = client.get("/api/health", headers=hdr_a).json()
        assert ha["public"] is True and ha["sandbox"] is True
        assert ha["capabilities"]["create_session"] is True and ha["capabilities"]["counterfactual"] is True

        sa = client.get("/api/sessions", headers=hdr_a).json()
        sb = client.get("/api/sessions", headers=hdr_b).json()
        assert len(sa) == 1 and sa[0]["session_id"].startswith("pub_visitorA_1234_")
        assert len(sb) == 1 and sb[0]["session_id"].startswith("pub_visitorB_5678_")
        sid_a = sa[0]["session_id"]
        sid_b = sb[0]["session_id"]

        # Cross-visitor isolation: B cannot read, chat, reset, or delete A's session
        assert client.get(f"/api/sessions/{sid_a}", headers=hdr_b).status_code == 404
        assert client.post(f"/api/sessions/{sid_a}/chat", json={"prompt": "hi"}, headers=hdr_b).status_code == 403
        assert client.post(f"/api/sessions/{sid_a}/reset", json={}, headers=hdr_b).status_code == 403
        assert client.delete(f"/api/sessions/{sid_a}", headers=hdr_b).status_code == 403

        # Visitor A can chat, compare counterfactuals, create up to 3 sessions, fork, and delete
        r_chat = client.post(f"/api/sessions/{sid_a}/chat", json={"prompt": PROMPT_A, "max_new_tokens": 4, "seed": 7}, headers=hdr_a)
        assert r_chat.status_code == 200
        r_cf = client.post(
            f"/api/sessions/{sid_a}/counterfactual",
            json={"prompt": PROMPT_A, "arms": ["frozen"], "max_new_tokens": 4, "seed": 7},
            headers=hdr_a,
        )
        assert r_cf.status_code == 200 and "frozen" in r_cf.json()["arms"]

        c2 = client.post("/api/sessions", json={"model_id": v2_env.model_id, "harness": {"log_only": True}}, headers=hdr_a)
        assert c2.status_code == 200 and c2.json()["session_id"].startswith("pub_visitorA_1234_")
        c3 = client.post(f"/api/sessions/{sid_a}/fork", json={}, headers=hdr_a)
        assert c3.status_code == 200 and c3.json()["session_id"].startswith("pub_visitorA_1234_")
        # 4th session hits per-visitor cap (3)
        assert client.post("/api/sessions", json={"model_id": v2_env.model_id}, headers=hdr_a).status_code == 409
        # Deleting own session frees a slot
        assert client.delete(f"/api/sessions/{c3.json()['session_id']}", headers=hdr_a).status_code == 200
        assert client.get(f"/api/sessions/{sid_b}", headers=hdr_b).status_code == 200


def test_deployment_artifacts_dockerfile_and_cloudflare_worker():
    root = Path(__file__).resolve().parents[1]
    dockerfile = (root / "deploy" / "huggingface" / "Dockerfile").read_text(encoding="utf-8")
    # Default final stage is CPU with CPU-only PyTorch wheel to prevent HF Space exit 137 OOMKill
    assert "AS gpu" in dockerfile and "AS cpu" in dockerfile
    assert dockerfile.rindex("AS cpu") > dockerfile.rindex("AS gpu")
    assert "https://download.pytorch.org/whl/cpu" in dockerfile
    assert "ARG PUBLIC_MODEL=plastic" in dockerfile
    assert "ARG PUBLIC_MODEL=ttt" in dockerfile

    wrangler = (root / "deploy" / "cloudflare" / "wrangler.jsonc").read_text(encoding="utf-8")
    assert "plastic.dtmont.com" in wrangler
    assert '"custom_domain": true' in wrangler
    assert '"/api/*"' in wrangler
    assert "API_ORIGIN" in wrangler

    worker = (root / "deploy" / "cloudflare" / "worker.ts").read_text(encoding="utf-8")
    assert "env.ASSETS.fetch" in worker
    assert "env.API_ORIGIN" in worker
    assert "X-Plastic-Cold-Start" in worker
