import { fmt, fmtInt, isFinite_ } from './format';
import { DecisionTimeline } from './DecisionTimeline';
import { normOutcome, sessionStatus } from './status';
import { DecisionTag, GaugeBar, LIGHT_CLASS, LightBadge } from './statusParts';
import { useStore } from './store';
import { Button } from './ui';

/**
 * Compact unified Safety Ribbon (~76px when calm, expanding only on active Lock):
 *   Row 1: traffic light + concise reason + last chunk [Why] + primary safety gauge (v2 Wealth or CUSUM) + budget / write authority.
 *   Row 2: roving-tabstop decision timeline (click or Enter -> WhyDrawer).
 */
export function StatusHeader() {
  const detail = useStore((s) => s.detail);
  const transactions = useStore((s) => s.transactions);
  const stale = useStore((s) => s.stale);
  const busy = useStore((s) => s.busy);
  const selected = useStore((s) => s.selectedChunk);
  const selectChunk = useStore((s) => s.selectChunk);
  const resume = useStore((s) => s.resumeSession);
  const caps = useStore((s) => s.capabilities)();
  const status = sessionStatus(detail, transactions);
  if (!detail || !status) return null;

  const sorted = transactions.slice().sort((a, b) => a.index - b.index);
  const last = sorted[sorted.length - 1] ?? null;
  const norm = last ? normOutcome(last) : null;
  const c = LIGHT_CLASS[status.light];
  const lock = status.lock;
  const primarySafetyGauge = status.wealth ?? status.cusum;

  return (
    <section aria-label="Session status" className={`border-b-2 bg-surface-raised ${c.border}`}>
      <div className="mx-auto max-w-[1500px] px-4 py-2">
        <div className="grid items-center gap-x-5 gap-y-2 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)_minmax(0,1fr)_auto]">
          <div className="flex min-w-0 items-center gap-3">
            <LightBadge light={status.light} label={status.label} />
            <div className="min-w-0 flex-1">
              <p role="status" className="text-sm text-ink-primary">
                {status.sentence}
                {stale ? <span className="ml-2 text-xs font-semibold text-status-scale">Connection lost; this may be out of date.</span> : null}
              </p>
              <div className="mt-0.5 flex flex-wrap items-center gap-x-3 gap-y-0.5 text-xs text-ink-secondary">
                {last && norm ? (
                  <>
                    <span>
                      Last #{last.index}: <DecisionTag tx={last} />
                      {norm.ratio !== null && last.decision.kind !== 'readonly' ? ` (${Math.round(norm.ratio * 100)}% kept)` : ''}
                    </span>
                    <button
                      type="button"
                      onClick={() => selectChunk(last.index)}
                      className="font-semibold text-accent underline focus:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                    >
                      Why
                    </button>
                  </>
                ) : (
                  <span>No chunks yet</span>
                )}
                {isFinite_(status.writeAuthority) ? (
                  <span className="font-mono text-ink-primary">γ={fmt(status.writeAuthority, 2)}</span>
                ) : null}
              </div>
            </div>
          </div>

          <GaugeBar gauge={primarySafetyGauge} />
          <GaugeBar gauge={status.budget} />

          <div className="flex items-center gap-2">
            {lock && caps.resume ? (
              <Button disabled={busy.mutation} onClick={() => void resume(detail.meta.session_id)}>
                Resume learning
              </Button>
            ) : null}
          </div>
        </div>

        {lock ? (
          <div role="alert" className="mt-2 grid gap-x-6 gap-y-1.5 rounded border border-status-rollback bg-surface-overlay px-3 py-2 sm:grid-cols-3">
            <div>
              <p className="text-label font-semibold uppercase tracking-wide text-ink-muted">Locked because</p>
              <p className="mt-0.5 text-sm font-semibold text-ink-primary">{lock.title}</p>
              {lock.reason ? <p className="font-mono text-xs text-ink-muted">{lock.reason}</p> : null}
            </div>
            <div>
              <p className="text-label font-semibold uppercase tracking-wide text-ink-muted">Locked since</p>
              <p className="mt-0.5 font-mono text-sm text-ink-primary">
                {lock.sinceChunk === null ? 'unknown' : `${lock.startedBeforeWindow ? 'before ' : ''}chunk ${lock.sinceChunk}`}
              </p>
              {lock.sinceChunk !== null ? (
                <button type="button" className="text-xs font-semibold text-accent underline focus:outline-none focus-visible:ring-2 focus-visible:ring-accent" onClick={() => selectChunk(lock.sinceChunk)}>
                  Why it locked
                </button>
              ) : null}
            </div>
            <div>
              <p className="text-label font-semibold uppercase tracking-wide text-ink-muted">Read without learning since</p>
              <p className="mt-0.5 font-mono text-sm text-ink-primary">
                {fmtInt(lock.refusedSince)} chunk{lock.refusedSince === 1 ? '' : 's'} · {fmtInt(lock.tokensSince)} tokens
              </p>
              <p className="text-xs text-ink-secondary">The model still answers; spent budget stays spent on resume.</p>
            </div>
          </div>
        ) : null}

        {sorted.length > 0 ? (
          <div className="mt-1.5">
            <DecisionTimeline chunks={sorted} selected={selected} onSelect={selectChunk} limit={40} size="sm" compact />
          </div>
        ) : null}
      </div>
    </section>
  );
}
