import { useState } from 'react';
import { KeyValue } from '../../components/panels/KeyValue';
import { Panel } from '../../components/panels/Panel';
import { fmt, fmtInt, isFinite_, summaryEWealth, summaryWriteAuthority, thresholdSource } from '../format';
import type { RunnerSummary, SessionState } from '../types';

interface LayerBar {
  index: number;
  norm: number | null;
  drift: number | null;
}

function extractLayers(state: SessionState | null): LayerBar[] {
  if (!state) return [];
  if (state.kind === 'plastic' && state.layers) {
    return state.layers.map((l, i) => ({
      index: i,
      norm: Math.sqrt(l.s_norm_per_head.reduce((a, v) => a + v * v, 0)),
      drift: isFinite_(l.drift_from_anchor) ? l.drift_from_anchor : null,
    }));
  }
  const units = state.units ?? [];
  if (units.length === 0) return [];
  const per = state.kind === 'fast_weight' ? 4 : 1;
  const count = Math.ceil(units.length / per);
  return Array.from({ length: count }, (_, idx) => {
    const group = units.slice(idx * per, (idx + 1) * per);
    const missingNorm = group.some((u) => !isFinite_(u.recurrent_norm));
    const missingDrift = group.some((u) => !isFinite_(u.drift_from_anchor));
    return {
      index: idx,
      norm: missingNorm ? null : Math.sqrt(group.reduce((a, u) => a + (u.recurrent_norm ?? 0) ** 2, 0)),
      drift: missingDrift ? null : Math.sqrt(group.reduce((a, u) => a + (u.drift_from_anchor ?? 0) ** 2, 0)),
    };
  });
}

export function LayerDriftRail({
  state,
  summary,
  lastTurnLayerDelta,
}: {
  state: SessionState | null;
  summary: RunnerSummary;
  lastTurnLayerDelta?: number[];
}) {
  const [view, setView] = useState<'drift' | 'norm'>('drift');
  const bars = extractLayers(state);
  const values = bars.map((b) => (view === 'drift' ? b.drift : b.norm));
  const rawMax = Math.max(0, ...values.filter(isFinite_));
  const maxVal = Math.max(1e-9, rawMax);
  const present = summary.signals_available ?? [];
  const hasWealth = summaryEWealth(summary) !== null;
  const writeAuth = summaryWriteAuthority(summary);

  return (
    <aside className="space-y-4">
      <Panel
        title="Fast-weight drift by layer"
        subtitle={`pos ${fmtInt(summary.pos)} · total drift ${fmt(summary.drift_from_anchor)}`}
        actions={
          <div className="flex rounded border border-edge-strong bg-surface-inset p-0.5 text-micro font-semibold">
            <button
              type="button"
              onClick={() => setView('drift')}
              aria-pressed={view === 'drift'}
              className={`rounded px-2 py-0.5 focus:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
                view === 'drift' ? 'bg-accent-soft text-accent' : 'text-ink-secondary hover:text-ink-primary'
              }`}
            >
              Drift
            </button>
            <button
              type="button"
              onClick={() => setView('norm')}
              aria-pressed={view === 'norm'}
              className={`rounded px-2 py-0.5 focus:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
                view === 'norm' ? 'bg-accent-soft text-accent' : 'text-ink-secondary hover:text-ink-primary'
              }`}
            >
              Norm
            </button>
          </div>
        }
      >
        {bars.length === 0 ? (
          <p className="text-xs text-ink-secondary">Send a turn to measure per-layer fast-weight state.</p>
        ) : (
          <div>
            <ol role="list" aria-label={`Per-layer fast-weight ${view}`} className="flex h-28 items-end gap-1">
              {bars.map((b, i) => {
                const v = view === 'drift' ? b.drift : b.norm;
                const frac = isFinite_(v) && maxVal > 0 ? Math.min(1, v / maxVal) : 0;
                const delta = lastTurnLayerDelta?.[i];
                const deltaMax = lastTurnLayerDelta?.length ? Math.max(1e-9, ...lastTurnLayerDelta) : 0;
                const tickPct = isFinite_(delta) && deltaMax > 0 ? Math.max(4, Math.round((delta / deltaMax) * 100)) : null;
                return (
                  <li
                    key={b.index}
                    title={`Layer ${b.index}: drift ${b.drift === null ? 'n/a' : fmt(b.drift)} · norm ${b.norm === null ? 'n/a' : fmt(b.norm)}${isFinite_(delta) ? ` · last turn Δ ${fmt(delta)}` : ''}`}
                    className="relative flex h-full flex-1 items-end"
                  >
                    <div
                      className={`w-full rounded-sm ${v === null ? 'bg-statusFill-readonly' : view === 'drift' ? 'bg-accent' : 'bg-status-commit'}`}
                      style={{ height: `${Math.max(4, Math.round(frac * 100))}%` }}
                    />
                    {tickPct !== null ? (
                      <div
                        aria-hidden
                        className="absolute inset-x-0 border-t-2 border-status-scale"
                        style={{ bottom: `${Math.min(96, tickPct)}%` }}
                      />
                    ) : null}
                  </li>
                );
              })}
            </ol>
            <div className="mt-1.5 flex items-center justify-between font-mono text-micro text-ink-muted">
              <span>L0</span>
              <span>max {rawMax === 0 ? '0' : fmt(rawMax, 3)}</span>
              <span>L{bars.length - 1}</span>
            </div>
          </div>
        )}
      </Panel>

      <Panel title="Active guard policy">
        <KeyValue
          rows={[
            { label: 'Thresholds', value: thresholdSource(summary) },
            { label: 'Generation writes', value: summary.writes_generation ? 'Writable' : 'Read-only' },
            {
              label: 'Safety controller',
              value: hasWealth
                ? `Anytime-valid wealth${writeAuth !== null ? ` · γ=${fmt(writeAuth, 2)}` : ''}`
                : `Two-sided CUSUM (h=${fmt(summary.cusum?.h, 2)})`,
            },
            { label: 'Signals', value: present.length ? present.join(', ') : 'none' },
          ]}
          mono={false}
        />
      </Panel>
    </aside>
  );
}
