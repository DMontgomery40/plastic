import { Fragment, useState } from 'react';
import { LineChartPanel, type ReferenceSpec } from '../../components/charts/LineChartPanel';
import { CHART, SERIES_COLORS } from '../../components/charts/theme';
import { Empty } from '../../components/panels/Empty';
import { Panel, StatTile } from '../../components/panels/Panel';
import {
  DECISION_COLOR,
  DECISION_GLYPH,
  DECISION_LABEL,
  backendLabel,
  chunkSource,
  firedSignals,
  fmt,
  fmtInt,
  isFinite_,
  presentFields,
  signalEValue,
  signalEWealth,
  signalSafetyQuadratic,
  signalWriteAuthority,
  summaryEThreshold,
  summaryEWealth,
  summaryWriteAuthority,
  wouldKind,
} from '../format';
import { useStore } from '../store';
import { DecisionTimeline } from '../DecisionTimeline';
import { explainReason } from '../reasons';
import { cusumDirection } from '../status';
import type { SessionDetail, SessionState, TransactionRecord } from '../types';

const [SERIES_A, SERIES_B, SERIES_C, SERIES_D, SERIES_E] = SERIES_COLORS;

interface ChartSpec {
  field: string;
  title: string;
  color: string;
  thresholdKey?: string;
  log?: boolean;
}

// Prioritized diagnostic charts; each renders only when the backend produced finite values.
const CHARTS: ChartSpec[] = [
  { field: 'canary_delta_coherence', title: 'Canary Δ coherence', color: SERIES_D, thresholdKey: 'canary_coherence' },
  { field: 'surprise_mean', title: 'Inner surprise (reconstruction error)', color: SERIES_D, thresholdKey: 'surprise_mean' },
  { field: 'chunk_loss', title: 'Chunk loss (nats/token)', color: SERIES_A, thresholdKey: 'chunk_loss' },
  { field: 'beta_mean', title: 'Inner step size (β)', color: SERIES_C, log: true },
  { field: 'write_norm_sum', title: 'Write norm (sum over chunk)', color: SERIES_B },
  { field: 'canary_alignment', title: 'Canary gradient alignment', color: SERIES_C, thresholdKey: 'canary_alignment' },
  { field: 'safety_quadratic', title: 'Safe-anchor quadratic intrusion', color: SERIES_E, thresholdKey: 'safety_quadratic' },
];

function calibratedMap(detail: SessionDetail, transactions: TransactionRecord[]): Record<string, number | null> {
  const out: Record<string, number | null> = {};
  if (detail.calibration?.thresholds) {
    Object.assign(out, detail.calibration.thresholds);
  }
  for (let i = transactions.length - 1; i >= 0; i -= 1) {
    const ct = transactions[i].signals.calibrated_thresholds;
    if (ct) {
      for (const [k, v] of Object.entries(ct)) {
        if (out[k] === undefined && isFinite_(v)) out[k] = v;
      }
      break;
    }
  }
  return out;
}

function rows(transactions: TransactionRecord[]) {
  return transactions
    .slice()
    .sort((a, b) => a.index - b.index)
    .map((tx) => {
      const s = tx.signals as unknown as Record<string, unknown>;
      const row: Record<string, number | null | string> = { chunk: tx.index };
      for (const c of CHARTS) {
        row[c.field] = c.field === 'safety_quadratic'
          ? signalSafetyQuadratic(tx.signals)
          : isFinite_(s[c.field]) ? (s[c.field] as number) : null;
      }
      row.proposed = isFinite_(tx.signals.delta_norm) ? tx.signals.delta_norm : null;
      row.accepted = isFinite_(tx.accepted?.delta_norm) ? tx.accepted.delta_norm : null;
      row.cusum_s_hi = isFinite_(tx.signals.cusum_s_hi) ? tx.signals.cusum_s_hi : null;
      row.cusum_s_lo = isFinite_(tx.signals.cusum_s_lo) ? tx.signals.cusum_s_lo : null;
      row.e_wealth = signalEWealth(tx.signals);
      row.e_value = signalEValue(tx.signals);
      row.write_authority = signalWriteAuthority(tx.signals);
      return row;
    });
}

function FastWeightPanel({ state }: { state: SessionState | null }) {
  if (!state) return null;
  if (state.kind === 'plastic' && state.layers) {
    return (
      <Panel title="Layer memory inspector" subtitle={`per layer · position ${fmtInt(state.pos)}`}>
        <ul className="grid gap-2 sm:grid-cols-2">
          {state.layers.map((l, i) => (
            <li key={i} className="rounded border border-edge bg-surface-overlay px-3 py-2 font-mono text-xs text-ink-secondary">
              <span className="text-ink-muted">layer {i}</span> · ‖S‖ {l.s_norm_per_head.map((v) => fmt(v, 2)).join(' ')} · ‖h‖ {fmt(l.h_norm, 2)} · drift {fmt(l.drift_from_anchor, 2)}
            </li>
          ))}
        </ul>
      </Panel>
    );
  }
  const units = state.units ?? [];
  if (units.length === 0) return null;
  const label = state.kind === 'fast_weight' ? 'Fast weights' : 'Recurrent memory';
  const per = state.kind === 'fast_weight' ? 4 : 1; // TTT reports W1, b1, W2, b2 per layer
  const layers = Math.ceil(units.length / per);
  const max = Math.max(1e-9, ...units.map((u) => u.recurrent_norm ?? 0));
  return (
    <Panel title={`${label} · ${units.length} units`} subtitle={`‖·‖ total ${fmt(state.recurrent_norm_total, 4)} · position ${fmtInt(state.pos)} · bar = norm, tick = drift from anchor`}>
      <ol role="list" aria-label={`${label} norms per layer`} className="flex h-28 items-end gap-px">
        {Array.from({ length: layers }, (_, l) => {
          const group = units.slice(l * per, (l + 1) * per);
          const norm = Math.sqrt(group.reduce((a, u) => a + (u.recurrent_norm ?? 0) ** 2, 0));
          const drift = group.some((u) => u.drift_from_anchor === null) ? null : Math.sqrt(group.reduce((a, u) => a + (u.drift_from_anchor ?? 0) ** 2, 0));
          const missing = group.some((u) => u.recurrent_norm === null);
          const frac = Math.min(1, norm / (max * Math.sqrt(per)));
          return (
            <li
              key={l}
              title={`layer ${l}: norm ${fmt(norm)} · drift ${drift === null ? 'n/a' : fmt(drift)}`}
              className="relative flex h-full flex-1 items-end"
              aria-label={`layer ${l}: norm ${fmt(norm)}, drift ${drift === null ? 'unavailable' : fmt(drift)}`}
            >
              <div
                className={`w-full rounded-sm ${missing ? 'bg-statusFill-readonly' : 'bg-accent'}`}
                style={{ height: `${Math.max(3, Math.round(frac * 100))}%` }}
              />
              {drift !== null && norm > 0 ? (
                <div aria-hidden className="absolute inset-x-0 border-t-2 border-status-scale" style={{ bottom: `${Math.min(Math.max(3, Math.round(frac * 100)), Math.round((drift / norm) * frac * 100))}%` }} />
              ) : null}
            </li>
          );
        })}
      </ol>
    </Panel>
  );
}

function ChunkTable({ transactions }: { transactions: TransactionRecord[] }) {
  const [open, setOpen] = useState<number | null>(null);
  const selectChunk = useStore((s) => s.selectChunk);
  const items = transactions.slice().sort((a, b) => b.index - a.index).slice(0, 100);
  const hasSurprise = presentFields(transactions, ['surprise_mean']).length > 0;
  const hasWrite = presentFields(transactions, ['write_norm_sum']).length > 0;
  const hasWealth = transactions.some((tx) => signalEWealth(tx.signals) !== null);
  const hasAuth = transactions.some((tx) => signalWriteAuthority(tx.signals) !== null);

  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[780px] text-left font-mono text-xs">
        <thead className="text-label uppercase tracking-wide text-ink-muted">
          <tr>
            <th className="py-1.5 pr-3">#</th>
            <th className="py-1.5 pr-3">decision</th>
            <th className="py-1.5 pr-3">src</th>
            <th className="py-1.5 pr-3">tok</th>
            <th className="py-1.5 pr-3">loss</th>
            {hasSurprise ? <th className="py-1.5 pr-3">surprise</th> : null}
            {hasWrite ? <th className="py-1.5 pr-3">write</th> : null}
            <th className="py-1.5 pr-3">proposed</th>
            <th className="py-1.5 pr-3">accepted</th>
            {hasWealth ? <th className="py-1.5 pr-3">wealth</th> : <th className="py-1.5 pr-3">cusum</th>}
            {hasAuth ? <th className="py-1.5 pr-3">γ</th> : null}
            <th className="py-1.5 pr-3">checks that fired</th>
          </tr>
        </thead>
        <tbody className="text-ink-primary">
          {items.map((tx) => {
            const wk = wouldKind(tx);
            const fired = firedSignals(tx);
            const src = chunkSource(tx);
            const w = signalEWealth(tx.signals);
            const auth = signalWriteAuthority(tx.signals);
            const dir = tx.signals.cusum_direction ?? cusumDirection(tx.signals.cusum_s_hi, tx.signals.cusum_s_lo);
            const cusumMax = Math.max(tx.signals.cusum_s_hi ?? 0, tx.signals.cusum_s_lo ?? 0);
            return (
              <Fragment key={tx.index}>
                <tr className="cursor-pointer border-t border-edge hover:bg-surface-overlay" onClick={() => setOpen(open === tx.index ? null : tx.index)}>
                  <td className="py-1.5 pr-3">
                    <button type="button" aria-expanded={open === tx.index} aria-label={`Chunk ${tx.index}: show details`} onClick={(e) => { e.stopPropagation(); setOpen(open === tx.index ? null : tx.index); }} className="rounded px-1 text-ink-secondary underline focus:outline-none focus-visible:ring-2 focus-visible:ring-accent">{tx.index}</button>
                  </td>
                  <td className="py-1.5 pr-3">
                    <span style={{ color: DECISION_COLOR[tx.decision.kind] }}>{DECISION_GLYPH[tx.decision.kind]} {DECISION_LABEL[tx.decision.kind]}</span>
                    {wk ? <span className="ml-2 text-ink-secondary">would {DECISION_LABEL[wk].toLowerCase()}</span> : null}
                    {tx.signals.cusum_alarm ? <span className="ml-2 text-status-scale">CUSUM</span> : null}
                  </td>
                  <td className="py-1.5 pr-3 text-ink-secondary">{src === 'prompt' ? '▲ prompt' : src === 'model' ? '● model' : src}</td>
                  <td className="py-1.5 pr-3">{tx.signals.n_tokens}</td>
                  <td className="py-1.5 pr-3">{fmt(tx.signals.chunk_loss)}</td>
                  {hasSurprise ? <td className="py-1.5 pr-3">{fmt(tx.signals.surprise_mean)}</td> : null}
                  {hasWrite ? <td className="py-1.5 pr-3">{fmt(tx.signals.write_norm_sum)}</td> : null}
                  <td className="py-1.5 pr-3">{fmt(tx.signals.delta_norm)}</td>
                  <td className="py-1.5 pr-3">{fmt(tx.accepted?.delta_norm)}</td>
                  {hasWealth ? (
                    <td className="py-1.5 pr-3">{fmt(w, 2)}</td>
                  ) : (
                    <td className="py-1.5 pr-3">
                      {fmt(cusumMax, 2)}{dir === 'up' ? ' ↑' : dir === 'down' ? ' ↓' : ''}
                    </td>
                  )}
                  {hasAuth ? <td className="py-1.5 pr-3">{fmt(auth, 2)}</td> : null}
                  <td className="py-1.5 pr-3 text-ink-secondary">{fired.length ? fired.join(', ') : '—'}</td>
                </tr>
                {open === tx.index ? (
                  <tr key={`${tx.index}-detail`} className="border-t border-edge bg-surface-inset">
                    <td colSpan={12} className="px-3 py-2 text-ink-secondary">
                      <div className="grid gap-x-6 gap-y-1 sm:grid-cols-2 lg:grid-cols-3">
                        <div>z: {Object.entries(tx.signals.z ?? {}).filter(([, v]) => isFinite_(v)).map(([k, v]) => `${k} ${fmt(v, 2)}`).join(' · ') || 'none'}</div>
                        <div>reasons: {tx.decision.reasons.map((r) => explainReason(r, { cusumDirection: dir }).title).join('; ') || '—'}</div>
                        <div>requested: {tx.requested.reasons.map((r) => explainReason(r, { cusumDirection: dir }).title).join('; ') || '—'}</div>
                        <div><button type="button" onClick={() => selectChunk(tx.index)} className="font-semibold text-accent underline focus:outline-none focus-visible:ring-2 focus-visible:ring-accent">Open the full explanation</button></div>
                        <div>eligible: {tx.eligible === undefined ? 'n/a' : String(tx.eligible)} · read-only: {String(tx.read_only)}{tx.read_only_reason ? ` (${tx.read_only_reason})` : ''}</div>
                        <div>budget: used {fmt(tx.signals.budget_used)} · remaining {tx.signals.budget_remaining === null ? 'uncapped' : fmt(tx.signals.budget_remaining)}</div>
                        <div>positions {tx.pos_start}–{tx.pos_end} · {fmt(tx.seconds, 2)} s</div>
                        <div>CUSUM: {fmt(tx.signals.cusum_s_hi, 2)} ↑ / {fmt(tx.signals.cusum_s_lo, 2)} ↓</div>
                        {isFinite_(tx.signals.canary_delta_coherence) ? <div>canary Δcoherence {fmt(tx.signals.canary_delta_coherence)} · Δpoison {fmt(tx.signals.canary_delta_poison)} · alignment {fmt(tx.signals.canary_alignment)}</div> : null}
                        {isFinite_(tx.signals.beta_mean) ? <div>step {fmt(tx.signals.beta_mean)} · alpha {fmt(tx.signals.alpha_mean)}</div> : null}
                      </div>
                    </td>
                  </tr>
                ) : null}
              </Fragment>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function SignalsScreen() {
  const detail = useStore((s) => s.detail);
  const transactions = useStore((s) => s.transactions);
  const state = useStore((s) => s.state);
  const stale = useStore((s) => s.stale);
  const selected = useStore((s) => s.selectedChunk);
  const loading = useStore((s) => s.busy.session || !s.healthChecked);
  const selectChunk = useStore((s) => s.selectChunk);

  if (!detail) return <Empty title="No text session selected." detail={loading ? 'Loading…' : 'Choose a session above, or create one under Sleep Lab.'} />;
  if (transactions.length === 0) return <Empty title="No chunks yet." detail="Send a message in Workbench; every chunk it produces is measured here." />;

  const data = rows(transactions);
  const onChartClick = (idx: number) => {
    const row = data[idx];
    if (row && typeof row.chunk === 'number') selectChunk(row.chunk);
  };

  const s = detail.summary;
  const meta = detail.meta;
  const thresholds = calibratedMap(detail, transactions);
  const hasWealth = data.some((r) => isFinite_(r.e_wealth));
  const hasWriteAuth = data.some((r) => isFinite_(r.write_authority));
  const hasCusum = data.some((r) => isFinite_(r.cusum_s_hi) || isFinite_(r.cusum_s_lo));
  const budgetChunk = isFinite_(s.budget_chunk) ? s.budget_chunk : isFinite_(meta.harness.budget_chunk) ? meta.harness.budget_chunk : null;
  const eThresh = summaryEThreshold(s);
  const curWealth = summaryEWealth(s);
  const curAuth = summaryWriteAuthority(s);

  const memoryRefs: ReferenceSpec[] = [];
  if (budgetChunk !== null && budgetChunk > 0) {
    memoryRefs.push({ value: budgetChunk, label: `chunk cap ${fmt(budgetChunk, 2)}`, color: SERIES_C });
  }
  const calDelta = thresholds.delta_norm;
  if (isFinite_(calDelta)) {
    memoryRefs.push({ value: calDelta, label: `cal Δ ${fmt(calDelta, 2)}`, color: CHART.reference });
  }

  const cusumRefs: ReferenceSpec[] = [];
  if (isFinite_(s.cusum?.h) && s.cusum.h > 0) {
    cusumRefs.push({ value: s.cusum.h, label: `limit h=${fmt(s.cusum.h, 2)}`, color: DECISION_COLOR.rollback });
  }

  const wealthRefs: ReferenceSpec[] = [];
  if (eThresh !== null && eThresh > 0) {
    wealthRefs.push({ value: eThresh, label: `1/α=${fmt(eThresh, 2)}`, color: DECISION_COLOR.rollback });
  }

  const present = new Set(presentFields(transactions, CHARTS.map((c) => c.field)));
  if (data.some((r) => isFinite_(r.safety_quadratic))) present.add('safety_quadratic');

  const intervened = (meta.rollbacks ?? 0) + (meta.scales ?? 0) + (meta.projects ?? 0);
  const cusumMax = Math.max(s.cusum?.s_hi ?? 0, s.cusum?.s_lo ?? 0);
  const safetyTileVal = curWealth !== null
    ? `W=${fmt(curWealth, 2)}${curAuth !== null ? ` · γ=${fmt(curAuth, 2)}` : ''}`
    : `CUSUM ${fmt(cusumMax, 2)}/${fmt(s.cusum?.h, 2)}${curAuth !== null ? ` · γ=${fmt(curAuth, 2)}` : ''}`;

  return (
    <div className="space-y-4">
      {stale ? <p role="status" className="text-xs text-status-scale">Showing the last data received; the connection failed since.</p> : null}

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
        <StatTile label="Position" value={fmtInt(s.pos)} />
        <StatTile label="Chunks" value={fmtInt(s.n_transactions)} />
        <StatTile label="Committed" value={fmtInt(meta.commits)} tone="commit" />
        <StatTile label="Interventions (RB / Sc / Pr)" value={`${fmtInt(meta.rollbacks)} / ${fmtInt(meta.scales)} / ${fmtInt(meta.projects)}`} tone={intervened > 0 ? 'rollback' : 'default'} />
        <StatTile label="Safety state" value={safetyTileVal} />
      </div>

      {transactions.length > 40 ? (
        <Panel title="All decisions" subtitle="oldest to newest · select a chunk for the reason">
          <DecisionTimeline chunks={transactions} selected={selected} onSelect={selectChunk} limit={400} />
        </Panel>
      ) : null}

      <div className="grid gap-4 lg:grid-cols-2">
        {hasWealth ? (
          <Panel title="Anytime-valid safety wealth (W_t)" subtitle="cumulative safety evidence · click any point for WhyDrawer">
            <LineChartPanel
              data={data}
              xKey="chunk"
              height={240}
              series={[
                { key: 'e_wealth', label: 'Safety wealth (W_t)', color: SERIES_A },
                { key: 'e_value', label: 'Chunk e-value (e_t)', color: SERIES_D, dashed: true },
              ]}
              references={wealthRefs}
              onPointClick={onChartClick}
              xLabel="chunk"
              ariaLabel="Anytime-valid safety wealth and per-chunk e-value"
            />
          </Panel>
        ) : hasCusum ? (
          <Panel title="Two-sided CUSUM (update-size alarm)" subtitle="upper (larger updates) and lower (suppressed updates) · click any point for WhyDrawer">
            <LineChartPanel
              data={data}
              xKey="chunk"
              height={240}
              series={[
                { key: 'cusum_s_hi', label: 'Upper (↑)', color: SERIES_A },
                { key: 'cusum_s_lo', label: 'Lower (↓)', color: SERIES_B },
              ]}
              references={cusumRefs}
              onPointClick={onChartClick}
              xLabel="chunk"
              ariaLabel="Two-sided CUSUM state (s_hi and s_lo)"
            />
          </Panel>
        ) : null}

        <Panel title="Proposed vs accepted memory change" subtitle={`${backendLabel(s.backend)} · dashed cap = per-chunk budget · click any point for WhyDrawer`}>
          <LineChartPanel
            data={data}
            xKey="chunk"
            height={240}
            series={[
              { key: 'proposed', label: 'Proposed change', color: SERIES_C, dashed: true },
              { key: 'accepted', label: 'Accepted change', color: SERIES_B },
            ]}
            references={memoryRefs}
            onPointClick={onChartClick}
            xLabel="chunk"
            ariaLabel="Proposed and accepted memory change per chunk"
          />
        </Panel>
      </div>

      {hasWriteAuth || (hasWealth && hasCusum) ? (
        <div className="grid gap-4 lg:grid-cols-2">
          {hasWriteAuth ? (
            <Panel title="Smooth write authority (γ_t)" subtitle="risk-damped write scale in [0, 1] · click any point for WhyDrawer">
              <LineChartPanel
                data={data}
                xKey="chunk"
                height={200}
                series={[{ key: 'write_authority', label: 'Write authority (γ_t)', color: SERIES_E }]}
                references={[{ value: 1.0, label: 'full write (1.0)', color: CHART.reference }]}
                onPointClick={onChartClick}
                xLabel="chunk"
                showLegend={false}
                ariaLabel="Smooth write authority per chunk"
              />
            </Panel>
          ) : null}
          {hasWealth && hasCusum ? (
            <Panel title="Two-sided CUSUM (update-size alarm)" subtitle="upper (↑) and lower (↓) shift monitor · click any point for WhyDrawer">
              <LineChartPanel
                data={data}
                xKey="chunk"
                height={200}
                series={[
                  { key: 'cusum_s_hi', label: 'Upper (↑)', color: SERIES_A },
                  { key: 'cusum_s_lo', label: 'Lower (↓)', color: SERIES_B },
                ]}
                references={cusumRefs}
                onPointClick={onChartClick}
                xLabel="chunk"
                ariaLabel="Two-sided CUSUM state (s_hi and s_lo)"
              />
            </Panel>
          ) : null}
        </div>
      ) : null}

      <div className="grid gap-4 lg:grid-cols-2">
        {CHARTS.filter((c) => present.has(c.field)).map((c) => {
          const threshVal = c.thresholdKey ? thresholds[c.thresholdKey] : undefined;
          const refs: ReferenceSpec[] = isFinite_(threshVal)
            ? [{ value: threshVal, label: `limit ${fmt(threshVal, 2)}`, color: CHART.reference }]
            : [];
          return (
            <Panel key={c.field} title={c.title} subtitle={refs.length ? 'dashed line = calibrated threshold · click a point for WhyDrawer' : 'click a point for WhyDrawer'}>
              <LineChartPanel
                data={data}
                xKey="chunk"
                series={[{ key: c.field, label: c.title, color: c.color }]}
                references={refs}
                onPointClick={onChartClick}
                logScale={c.log}
                xLabel="chunk"
                showLegend={false}
                ariaLabel={`${c.title} per chunk`}
              />
            </Panel>
          );
        })}
      </div>

      <FastWeightPanel state={state} />

      <Panel title="Chunk ledger" subtitle="newest 100 chunks · select a chunk number for z-scores, reasons, budget and canaries">
        <ChunkTable transactions={transactions} />
      </Panel>
    </div>
  );
}
