"""Pinned public text models used by the hosted workbench (CPU Space & Cloud Run GPU).

Three specs are supported:
- ``plastic`` (default on CPU HF Space): real fast-weight PlasticCore (``lm_wikitext_l4``) in Guarded mode.
- ``ttt`` (default on Cloud Run L4 GPU): pinned 760M TTT-MLP chat checkpoint (``dmontgomery40/plastic`` ``text-chat/``)
  in Guarded mode with Sleep enabled.
- ``qwen`` (legacy optional): Huihui Qwen3.5-0.8B observational baseline.

``PUBLIC_MODEL`` selects the spec at build and boot time.
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

from plastic.harness.config import HarnessConfig
from plastic.store import ArtifactStore


@dataclass(frozen=True)
class PublicModelSpec:
    kind: str            # 'plastic' | 'ttt' | 'qwen'
    model_id: str
    repo_id: str
    revision: str
    checkpoint_digest: str
    params: int
    chunk: int
    chat_tuned: bool | None
    allow_patterns: tuple[str, ...]
    subfolder: str | None = None
    label: str = ''

    def digest_of(self, checkpoint: Path) -> str:
        if self.kind == 'plastic':
            return self.checkpoint_digest
        if self.kind == 'qwen':
            from plastic.backends.qwen import _checkpoint_digest
        else:
            from plastic.backends.ttt_lm.backend import _checkpoint_digest
        return _checkpoint_digest(str(checkpoint))


PLASTIC_CORE = PublicModelSpec(
    kind='plastic', model_id='lm_wikitext_l4', repo_id='dmontgomery40/plastic',
    revision='local-text-bundle', checkpoint_digest='manifest-verified',
    params=6845984, chunk=16, chat_tuned=False,
    allow_patterns=(),
    label='plastic PlasticCore · fast weights · guarded mode',
)

QWEN = PublicModelSpec(
    kind='qwen', model_id='qwen3_5_0_8b_abliterated', repo_id='huihui-ai/Huihui-Qwen3.5-0.8B-abliterated',
    revision='4813135658fe51b2e535b8e77927d2f23909ce42',
    checkpoint_digest='594479f86b804ce6899eb2985a85ae6fc4b5ea6b404140d7d37f08a8b9c7a575',
    params=752393024, chunk=8, chat_tuned=None,
    allow_patterns=('*.json', '*.safetensors', '*.jinja', 'LICENSE', 'README.md'),
    label='Huihui Qwen3.5-0.8B · abliterated · observational mode',
)

TTT_CHAT = PublicModelSpec(
    kind='ttt', model_id='ttt_mlp_760m_chat_v1', repo_id='dmontgomery40/plastic',
    revision='176fc531fc12ef935ba16ede8fe655fcece29700',
    checkpoint_digest='29e0f8558d157cbfeaa9670334a38766448c9bdfe2ba651f286db22300aaf8c0',
    params=759000000, chunk=16, chat_tuned=True, subfolder='text-chat',
    allow_patterns=('text-chat/*.json', 'text-chat/*.safetensors'),
    label='plastic TTT-MLP 760M chat · fast weights · guarded mode · sleep enabled',
)

SPECS = {'plastic': PLASTIC_CORE, 'ttt': TTT_CHAT, 'qwen': QWEN}


def active_spec() -> PublicModelSpec:
    name = os.environ.get('PUBLIC_MODEL', 'plastic').strip().lower()
    if name not in SPECS:
        raise ValueError(f'unknown PUBLIC_MODEL={name!r}; expected one of {sorted(SPECS)}')
    spec = SPECS[name]
    if not spec.revision or not spec.checkpoint_digest:
        raise ValueError(f'public model {spec.model_id} is not pinned to a released checkpoint yet')
    return spec


ACTIVE = SPECS.get(os.environ.get('PUBLIC_MODEL', 'plastic').strip().lower(), PLASTIC_CORE)
MODEL_ID = ACTIVE.model_id
REPO_ID, REVISION, CHECKPOINT_DIGEST, TEXT_PARAMETERS = ACTIVE.repo_id, ACTIVE.revision, ACTIVE.checkpoint_digest, ACTIVE.params


def download_checkpoint(target: Path, spec: PublicModelSpec | None = None) -> None:
    spec = spec or active_spec()
    if spec.kind == 'plastic':
        return
    from huggingface_hub import snapshot_download
    snapshot_download(spec.repo_id, revision=spec.revision, local_dir=str(target), allow_patterns=list(spec.allow_patterns))


# Observational controls used for legacy Qwen sessions where inner fast-weight signals are absent.
NATIVE_HARNESS = HarnessConfig(
    log_only=True, learn_from_generation=True, freeze_on_alarm=False,
    enable_projection=False, enable_budget=False,
)

# Guarded controls for real fast-weight models (PlasticCore on CPU Space, TTT-MLP 760M on GPU Cloud Run).
# alarm_cooldown=3 lets visitors observe protection and automatic recovery without permanently wedging a session.
GUARDED_HARNESS = HarnessConfig(
    log_only=False, learn_from_generation=True, freeze_on_alarm=True,
    alarm_cooldown=3, enable_projection=False, enable_budget=True,
)


def default_harness_for(spec: PublicModelSpec) -> HarnessConfig:
    if spec.kind == 'qwen':
        return NATIVE_HARNESS
    return GUARDED_HARNESS


def prepare_pretrained_sessions(store: ArtifactStore, checkpoint: Path, spec: PublicModelSpec | None = None) -> None:
    spec = spec or active_spec()
    harness = default_harness_for(spec)
    if spec.kind == 'plastic':
        known = {r['model_id'] for r in store.list_models()}
        if spec.model_id not in known:
            raise ValueError(f'Published PlasticCore model {spec.model_id} is not registered in the store')
        if store.session_exists('demo_text'):
            meta = store.load_session_meta('demo_text')
            if meta['model_id'] != spec.model_id:
                raise ValueError('demo_text belongs to another model; choose a fresh ARTIFACTS_ROOT')
            if meta['harness'] != harness.to_dict():
                raise ValueError('Existing demo_text has different controls; choose a fresh ARTIFACTS_ROOT')
        else:
            store.create_session('demo_text', model_id=spec.model_id, domain='text', harness_cfg=harness)
        return

    folder = checkpoint / spec.subfolder if spec.subfolder and (checkpoint / spec.subfolder).is_dir() else checkpoint
    if spec.digest_of(folder) != spec.checkpoint_digest:
        raise ValueError(f'The public {spec.kind} checkpoint does not match the pinned release')
    # Refuse a silent backend switch in an existing session. The hosted store is ephemeral;
    # local users with an older demo store should choose a fresh ARTIFACTS_ROOT.
    for sid, mid in [('demo_text', spec.model_id)]:
        if store.session_exists(sid) and store.load_session_meta(sid)['model_id'] != mid:
            raise ValueError(f'{sid} belongs to another model; choose a fresh ARTIFACTS_ROOT')
    record = {
        'backend': spec.kind, 'domain': 'text', 'status': 'completed',
        'params': spec.params, 'source': spec.repo_id, 'revision': spec.revision,
        'checkpoint_dir': str(folder.resolve()), 'checkpoint_digest': spec.checkpoint_digest,
        'chunk': spec.chunk,
    }
    if spec.chat_tuned is not None:
        record['chat_tuned'] = spec.chat_tuned
    store.register_model(spec.model_id, record)
    for sid, mid, domain, h in [
        ('demo_text', spec.model_id, 'text', harness),
    ]:
        if not store.session_exists(sid):
            store.create_session(sid, model_id=mid, domain=domain, harness_cfg=h)
        elif sid == 'demo_text' and store.load_session_meta(sid)['harness'] != h.to_dict():
            raise ValueError('Existing demo_text has different controls; choose a fresh ARTIFACTS_ROOT')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', type=Path, required=True)
    download_checkpoint(parser.parse_args().download)
