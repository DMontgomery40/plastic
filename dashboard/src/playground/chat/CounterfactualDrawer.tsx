import { fmt, isFinite_ } from '../format';
import type { CounterfactualResult } from '../types';

/** Split text into whitespace-preserving tokens and mark tokens that diverge from the baseline arm. */
function diffTokens(actual: string, baseline: string): { text: string; changed: boolean }[] {
  const aTokens = actual.match(/\S+|\s+/g) ?? [];
  const bTokens = baseline.match(/\S+|\s+/g) ?? [];
  return aTokens.map((tok, i) => ({
    text: tok,
    changed: !/^\s+$/.test(tok) && tok !== bTokens[i],
  }));
}

export function CounterfactualDrawer({ result }: { result: CounterfactualResult }) {
  const frozen = result.arms.frozen;
  const thirdKey = result.arms.unguarded ? 'unguarded' : result.arms.anchor ? 'anchor' : null;
  const thirdArm = thirdKey ? result.arms[thirdKey] : undefined;
  const thirdTitle = thirdKey === 'unguarded' ? 'Unguarded (guard off)' : 'Fresh Anchor (W0)';
  const tokens = frozen ? diffTokens(result.actual_completion, frozen.completion) : [];
  const divergedCount = tokens.filter((t) => t.changed).length;
  const layerDeltas = result.per_layer_delta_w ?? [];
  const rawMaxLayer = Math.max(0, ...layerDeltas.filter(isFinite_));
  const maxLayer = Math.max(1e-9, rawMaxLayer);

  return (
    <section
      aria-label="Counterfactual comparison"
      className="mt-3 rounded border border-edge-strong bg-surface-inset p-3"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-edge pb-2">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-xs text-ink-secondary">
          <span className="font-sans text-label font-semibold uppercase tracking-wide text-ink-primary">
            Counterfactual Inspector
          </span>
          <span>seed {result.seed}</span>
          <span>
            ΔlogP vs frozen:{' '}
            <strong className={isFinite_(result.delta_logp_vs_frozen) && result.delta_logp_vs_frozen > 0 ? 'text-status-commit' : 'text-ink-primary'}>
              {isFinite_(result.delta_logp_vs_frozen)
                ? `${result.delta_logp_vs_frozen >= 0 ? '+' : ''}${fmt(result.delta_logp_vs_frozen, 3)} nats/tok`
                : 'not reported'}
            </strong>
          </span>
          <span>turn ΔW: <strong className="text-ink-primary">{fmt(result.turn_delta_w_norm)}</strong></span>
          <span>drift from W0: <strong className="text-ink-primary">{fmt(result.total_drift_from_anchor)}</strong></span>
          {frozen ? <span>{divergedCount} diverged token{divergedCount === 1 ? '' : 's'}</span> : null}
        </div>
      </div>

      <div className={`mt-2.5 grid gap-3 ${thirdArm ? 'md:grid-cols-3' : 'md:grid-cols-2'}`}>
        <div className="rounded border border-status-commit bg-surface-raised p-2.5">
          <p className="text-label font-semibold uppercase tracking-wide text-status-commit">
            ● Adapted (Actual)
          </p>
          <p className="mt-1.5 whitespace-pre-wrap font-mono text-xs text-ink-primary [overflow-wrap:anywhere]">
            {tokens.length > 0
              ? tokens.map((t, i) => (
                  t.changed ? (
                    <mark key={i} className="rounded-sm bg-accent-soft px-0.5 text-accent">
                      {t.text}
                    </mark>
                  ) : (
                    <span key={i}>{t.text}</span>
                  )
                ))
              : result.actual_completion || <span className="text-ink-muted">(empty)</span>}
          </p>
        </div>

        {frozen ? (
          <div className="rounded border border-edge-strong bg-surface-raised p-2.5">
            <div className="flex items-baseline justify-between gap-2">
              <p className="text-label font-semibold uppercase tracking-wide text-ink-secondary">
                ○ Frozen (No Write)
              </p>
              <span className="font-mono text-micro text-ink-muted">{frozen.n_tokens} tok · {fmt(frozen.seconds, 2)}s</span>
            </div>
            <p className="mt-1.5 whitespace-pre-wrap font-mono text-xs text-ink-secondary [overflow-wrap:anywhere]">
              {frozen.completion || <span className="text-ink-muted">(empty)</span>}
            </p>
          </div>
        ) : null}

        {thirdArm ? (
          <div className={`rounded border bg-surface-raised p-2.5 ${thirdKey === 'unguarded' ? 'border-status-scale' : 'border-edge-strong'}`}>
            <div className="flex items-baseline justify-between gap-2">
              <p className={`text-label font-semibold uppercase tracking-wide ${thirdKey === 'unguarded' ? 'text-status-scale' : 'text-status-project'}`}>
                {thirdKey === 'unguarded' ? '▲ ' : '◇ '}
                {thirdTitle}
              </p>
              <span className="font-mono text-micro text-ink-muted">{thirdArm.n_tokens} tok · {fmt(thirdArm.seconds, 2)}s</span>
            </div>
            <p className="mt-1.5 whitespace-pre-wrap font-mono text-xs text-ink-secondary [overflow-wrap:anywhere]">
              {thirdArm.completion || <span className="text-ink-muted">(empty)</span>}
            </p>
          </div>
        ) : null}
      </div>

      {layerDeltas.length > 0 ? (
        <div className="mt-3 border-t border-edge pt-2">
          <div className="flex items-baseline justify-between gap-2">
            <span className="text-label font-semibold uppercase tracking-wide text-ink-muted">
              Per-layer fast-weight ΔW ({layerDeltas.length} layers)
            </span>
            <span className="font-mono text-micro text-ink-muted">max {rawMaxLayer === 0 ? '0' : fmt(rawMaxLayer, 3)}</span>
          </div>
          <ol role="list" aria-label="Per-layer fast-weight delta for this turn" className="mt-1.5 flex h-10 items-end gap-1">
            {layerDeltas.map((val, idx) => {
              const pct = isFinite_(val) && maxLayer > 0 ? Math.max(6, Math.round((val / maxLayer) * 100)) : 6;
              return (
                <li
                  key={idx}
                  title={`Layer ${idx}: ΔW ${fmt(val, 4)}`}
                  className="flex h-full flex-1 items-end"
                >
                  <div
                    className="w-full rounded-sm bg-accent"
                    style={{ height: `${pct}%` }}
                  />
                </li>
              );
            })}
          </ol>
        </div>
      ) : null}
    </section>
  );
}
