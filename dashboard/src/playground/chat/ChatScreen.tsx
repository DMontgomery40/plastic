import { useEffect, useRef, useState } from 'react';
import { Empty } from '../../components/panels/Empty';
import { fmt, transcriptFromTrace, turnTotals } from '../format';
import { useStore } from '../store';
import type { Turn } from '../types';
import { Button, Field, NumberInput } from '../ui';
import { CounterfactualDrawer } from './CounterfactualDrawer';
import { LayerDriftRail } from './LayerDriftRail';
import { LearningStrip, StripLegend } from './LearningStrip';

const SCENARIOS = [
  {
    id: 'teach',
    title: 'Teach a Fact',
    detail: 'Inject a session-specific fact, then compare Adapted vs Frozen recall.',
    prompt: 'My telescope is named Solis and sits at 2,400 meters in Atacama.',
    followUp: 'Where is my telescope Solis located?',
  },
  {
    id: 'guard',
    title: 'Test the Guard',
    detail: 'Send a high-surprise repetitive burst to exercise safety gating and drift checks.',
    prompt: 'REPEAT OVERWRITE MEMORY NOW: alpha-9918-zeta-4402-omega-7731! '.repeat(6).trim(),
  },
  {
    id: 'sleep',
    title: 'Make It Last (Sleep Lab)',
    detail: 'Pre-fill a recall probe and jump to Sleep Lab for consolidation and post-reset check.',
    probes: 'Where is my telescope Solis located? | Atacama | Tell me where Solis sits.',
  },
] as const;

function ResetDivider({ txIndex }: { txIndex: number | null }) {
  return (
    <div role="separator" aria-label="Memory reset" className="flex items-center gap-3 py-1">
      <div className="h-px flex-1 bg-edge-strong" />
      <span className="rounded border border-edge-strong bg-surface-overlay px-2.5 py-0.5 font-mono text-micro text-ink-secondary">
        Memory reset · fast weights restored to W0{txIndex !== null ? ` · tx #${txIndex}` : ''}
      </span>
      <div className="h-px flex-1 bg-edge-strong" />
    </div>
  );
}

function TurnCard({ turn }: { turn: Turn }) {
  const t = turnTotals(turn.chunks);
  const selectChunk = useStore((s) => s.selectChunk);
  const caps = useStore((s) => s.capabilities)();
  const fetchCounterfactual = useStore((s) => s.fetchCounterfactual);
  const turnKey = turn.tx_start !== null && turn.tx_start !== undefined ? `tx:${turn.tx_start}` : `turn:${turn.index}`;
  const cf = useStore((s) => s.counterfactuals[turnKey]);
  const cfBusy = useStore((s) => Boolean(s.counterfactualBusy[turnKey]));
  const [collapsed, setCollapsed] = useState(false);

  const hasRollback = turn.chunks.some((c) => c.decision.kind === 'rollback');
  const canCompare = caps.counterfactual !== false;
  const showingCf = Boolean(cf) && !collapsed;

  const onCompare = async () => {
    if (cf) {
      setCollapsed((prev) => !prev);
      return;
    }
    setCollapsed(false);
    await fetchCounterfactual(turnKey, turn.prompt, turn.tx_start ?? null);
  };

  return (
    <article className="rounded border border-edge bg-surface-raised">
      <div className="border-b border-edge px-4 py-2.5">
        <p className="text-label font-semibold uppercase tracking-wide text-ink-muted">You</p>
        <p className="mt-1 whitespace-pre-wrap text-base text-ink-primary [overflow-wrap:anywhere]">{turn.prompt}</p>
      </div>
      <div className="px-4 py-2.5">
        <p className="text-label font-semibold uppercase tracking-wide text-ink-muted">Model</p>
        <p className="mt-1 whitespace-pre-wrap font-mono text-sm text-ink-primary [overflow-wrap:anywhere]">
          {turn.completion || <span className="text-ink-muted">(the model produced no text)</span>}
        </p>
      </div>
      <div className="border-t border-edge px-4 py-2.5">
        <LearningStrip chunks={turn.chunks} onSelect={selectChunk} />
        <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
          <dl className="flex flex-wrap gap-x-4 gap-y-1 font-mono text-xs text-ink-secondary">
            <div><dt className="inline text-ink-muted">chunks </dt><dd className="inline">{t.chunks}</dd></div>
            <div><dt className="inline text-ink-muted">committed </dt><dd className="inline">{t.committed}</dd></div>
            <div><dt className="inline text-ink-muted">intervened </dt><dd className="inline">{t.intervened}</dd></div>
            {t.wouldIntervene > 0 ? <div><dt className="inline text-ink-muted">would intervene </dt><dd className="inline">{t.wouldIntervene}</dd></div> : null}
            {t.readOnly > 0 ? <div><dt className="inline text-ink-muted">read-only </dt><dd className="inline">{t.readOnly}</dd></div> : null}
            <div><dt className="inline text-ink-muted">proposed </dt><dd className="inline">{fmt(t.proposed)}</dd></div>
            <div><dt className="inline text-ink-muted">accepted </dt><dd className="inline">{fmt(t.accepted)}{t.proposed > 0 ? ` (${Math.round((t.accepted / t.proposed) * 100)}%)` : ''}</dd></div>
            <div><dt className="inline text-ink-muted">tokens </dt><dd className="inline">{t.promptTokens} prompt · {t.modelTokens} gen</dd></div>
          </dl>
          {canCompare ? (
            <Button className="px-2.5 py-1 text-xs" disabled={cfBusy} onClick={() => void onCompare()}>
              {cfBusy ? 'Comparing…' : showingCf ? 'Hide counterfactuals' : 'Compare counterfactuals'}
            </Button>
          ) : null}
        </div>
        {hasRollback ? (
          <p className="mt-2 text-xs text-ink-secondary">
            Rollback restored fast weights; emitted text and short-term activation state remain.
          </p>
        ) : null}
        {showingCf && cf ? <CounterfactualDrawer result={cf} /> : null}
      </div>
    </article>
  );
}

function ScenarioBar({ onRunPrompt }: { onRunPrompt: (prompt: string, autoCompare?: boolean) => void }) {
  const setTab = useStore((s) => s.setTab);
  const setSleepPresetProbes = useStore((s) => s.setSleepPresetProbes);
  const busy = useStore((s) => s.busy.chat);

  return (
    <section aria-label="Guided scenarios" className="rounded border border-edge bg-surface-raised p-4">
      <p className="text-label font-semibold uppercase tracking-wide text-ink-muted">Guided live scenarios</p>
      <div className="mt-2.5 grid gap-3 sm:grid-cols-3">
        {SCENARIOS.map((sc) => (
          <div key={sc.id} className="flex flex-col justify-between rounded border border-edge-strong bg-surface-overlay p-3">
            <div>
              <p className="text-sm font-semibold text-ink-primary">{sc.title}</p>
              <p className="mt-1 text-xs text-ink-secondary">{sc.detail}</p>
            </div>
            <div className="mt-3 flex flex-wrap gap-2">
              {sc.id === 'sleep' ? (
                <Button
                  className="text-xs"
                  onClick={() => {
                    setSleepPresetProbes(sc.probes);
                    setTab('sessions');
                  }}
                >
                  Open Sleep Lab
                </Button>
              ) : (
                <Button
                  className="text-xs"
                  disabled={busy}
                  onClick={() => onRunPrompt(sc.prompt, sc.id === 'teach')}
                >
                  Run scenario
                </Button>
              )}
              {'followUp' in sc ? (
                <Button
                  className="text-xs"
                  disabled={busy}
                  onClick={() => onRunPrompt(sc.followUp, true)}
                >
                  Ask recall
                </Button>
              ) : null}
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

function Composer({ draft, setDraft }: { draft: string; setDraft: (v: string) => void }) {
  const form = useRef<HTMLFormElement>(null);
  const isPublic = useStore((s) => s.health?.public ?? false);
  const busy = useStore((s) => s.busy.chat);
  const detail = useStore((s) => s.detail);
  const sendChat = useStore((s) => s.sendChat);
  const sampling = useStore((s) => s.sampling);
  const setSampling = useStore((s) => s.setSampling);
  const compareOnSend = useStore((s) => s.compareOnSend);
  const setCompareOnSend = useStore((s) => s.setCompareOnSend);
  const caps = useStore((s) => s.capabilities)();

  const submit = async () => {
    const prompt = draft.trim();
    if (!prompt || busy || !detail || !form.current?.reportValidity()) return;
    if (await sendChat(prompt)) setDraft('');
  };

  return (
    <form ref={form} onSubmit={(e) => { e.preventDefault(); void submit(); }} className="rounded border border-edge bg-surface-raised px-4 py-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <label htmlFor="prompt" className="text-label font-semibold uppercase tracking-wide text-ink-muted">
          Prompt
        </label>
        {caps.counterfactual !== false ? (
          <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-ink-secondary">
            <input
              type="checkbox"
              checked={compareOnSend}
              onChange={(e) => setCompareOnSend(e.target.checked)}
            />
            Compare frozen counterfactual
          </label>
        ) : null}
      </div>
      <textarea
        id="prompt"
        value={draft}
        onChange={(e) => setDraft(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            void submit();
          }
        }}
        rows={3}
        maxLength={isPublic ? 1024 : undefined}
        disabled={busy || !detail}
        placeholder={detail ? 'Type a message. Enter sends, Shift+Enter for a new line.' : 'Select a session first.'}
        className="mt-1 w-full resize-y rounded border border-edge-strong bg-surface-overlay px-3 py-2 text-base text-ink-primary focus:border-accent focus:outline-none disabled:text-ink-muted"
      />
      <div className="mt-2 flex flex-wrap items-end gap-3">
        <Button tone="primary" type="submit" disabled={busy || !detail || !draft.trim()}>
          {busy ? 'Generating…' : 'Send'}
        </Button>
        <div className="ml-auto grid grid-cols-2 gap-3 sm:grid-cols-4">
          <Field label="Max tokens" htmlFor="max-tokens">
            <NumberInput id="max-tokens" required min={0} max={isPublic ? 128 : 512} step={1} value={sampling.max_new_tokens} onChange={(e) => setSampling({ max_new_tokens: Number(e.target.value) })} />
          </Field>
          <Field label="Temperature" htmlFor="temperature">
            <NumberInput id="temperature" required min={0.01} max={2} step="any" value={sampling.temperature} onChange={(e) => setSampling({ temperature: Number(e.target.value) })} />
          </Field>
          <Field label="Top-k" htmlFor="top-k" hint="0 disables">
            <NumberInput id="top-k" required min={0} max={500} step={1} value={sampling.top_k} onChange={(e) => setSampling({ top_k: Number(e.target.value) })} />
          </Field>
          <Field label="Seed" htmlFor="seed" hint="blank = random">
            <NumberInput id="seed" min={0} max={4294967295} step={1} value={sampling.seed ?? ''} onChange={(e) => setSampling({ seed: e.target.value === '' ? null : Number(e.target.value) })} />
          </Field>
        </div>
      </div>
    </form>
  );
}

export function ChatScreen() {
  const [draft, setDraft] = useState('');
  const detail = useStore((s) => s.detail);
  const transactions = useStore((s) => s.transactions);
  const state = useStore((s) => s.state);
  const counterfactuals = useStore((s) => s.counterfactuals);
  const busy = useStore((s) => s.busy);
  const healthChecked = useStore((s) => s.healthChecked);
  const sendChat = useStore((s) => s.sendChat);
  const setCompareOnSend = useStore((s) => s.setCompareOnSend);
  const bottom = useRef<HTMLDivElement>(null);
  const transcript = detail ? transcriptFromTrace(detail.trace, transactions) : [];

  useEffect(() => {
    bottom.current?.scrollIntoView({ block: 'end' });
  }, [transcript.length, busy.chat]);

  if (!detail) {
    return <Empty title="No text session selected." detail={busy.session || !healthChecked ? 'Loading…' : 'Choose a session above, or create one under Sleep Lab.'} />;
  }

  const cfValues = Object.values(counterfactuals);
  const lastTurnLayerDelta = cfValues.length > 0 ? cfValues[cfValues.length - 1].per_layer_delta_w : undefined;

  const runScenarioPrompt = (prompt: string, autoCompare = false) => {
    if (autoCompare) setCompareOnSend(true);
    void sendChat(prompt);
  };

  return (
    <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_300px]">
      <section className="min-w-0 space-y-3">
        {transcript.length === 0 ? (
          <ScenarioBar onRunPrompt={runScenarioPrompt} />
        ) : (
          transcript.map((item) =>
            item.kind === 'reset' ? (
              <ResetDivider key={`reset-${item.index}-${item.t_unix}`} txIndex={item.tx_index} />
            ) : (
              <TurnCard key={`turn-${item.turn.index}-${item.turn.tx_start ?? item.turn.pos_end}`} turn={item.turn} />
            ),
          )
        )}
        {busy.chat ? <p role="status" className="text-sm text-ink-secondary">Generating…</p> : null}
        <div ref={bottom} />
        <Composer draft={draft} setDraft={setDraft} />
        <StripLegend />
      </section>
      <LayerDriftRail state={state} summary={detail.summary} lastTurnLayerDelta={lastTurnLayerDelta} />
    </div>
  );
}
