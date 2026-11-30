// Formatting and labeling. Every label here is a STATE, stated once, never an explanation.

import type { ChunkSignals, DecisionKind, HarnessConfig, RunnerSummary, TraceRecord, TransactionRecord, TranscriptItem, Turn } from './types';

export const DECISION_COLOR: Record<DecisionKind, string> = {
  commit: '#4ad6a7',
  rollback: '#ff8466',
  scale: '#f5d547',
  project: '#8ab4ff',
  readonly: '#94a3b4',
};

export const DECISION_LABEL: Record<DecisionKind, string> = {
  commit: 'Commit',
  rollback: 'Rollback',
  scale: 'Scale',
  project: 'Project',
  readonly: 'Read-only',
};

/** A second channel beside hue, so decisions are distinguishable without color. */
export const DECISION_GLYPH: Record<DecisionKind, string> = {
  commit: '●',
  rollback: '✕',
  scale: '◐',
  project: '◇',
  readonly: '○',
};

export function isFinite_(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v);
}

export function fmt(v: unknown, digits = 3): string {
  if (!isFinite_(v)) return 'n/a';
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 1000) return v.toFixed(0);
  if (a >= 10) return v.toFixed(Math.max(0, digits - 2));
  if (a >= 1) return v.toFixed(digits - 1);
  return v.toPrecision(digits);
}

export function fmtInt(v: unknown): string {
  return isFinite_(v) ? Math.round(v).toLocaleString() : 'n/a';
}

export function ago(unix: number | null | undefined, now = Date.now()): string {
  if (!isFinite_(unix)) return 'n/a';
  const s = Math.max(0, Math.round(now / 1000 - unix));
  if (s < 60) return `${s}s ago`;
  if (s < 3600) return `${Math.round(s / 60)}m ago`;
  if (s < 86400) return `${Math.round(s / 3600)}h ago`;
  return `${Math.round(s / 86400)}d ago`;
}

/** Observational: no gate acts, decisions record what would have happened. Guarded: the harness intervenes. */
export function modeLabel(harness: HarnessConfig | undefined): 'observational' | 'guarded' {
  return harness?.log_only ? 'observational' : 'guarded';
}

/** Where the harness thresholds come from for THIS session. */
export function thresholdSource(summary: RunnerSummary | undefined): string {
  switch (summary?.calibration) {
    case 'installed':
      return 'calibrated thresholds';
    case 'rejected_signature_mismatch':
      return 'session-relative thresholds (saved calibration is for another checkpoint)';
    case 'rejected_unsigned':
      return 'session-relative thresholds (saved calibration is unsigned)';
    default:
      return 'session-relative thresholds';
  }
}

export function backendLabel(backend: string | undefined): string {
  switch (backend) {
    case 'ttt':
      return 'TTT-MLP fast weights';
    case 'qwen':
      return 'Gated DeltaNet (Qwen3.5)';
    case 'plastic':
    case undefined:
      return 'Plastic delta memory';
    default:
      return backend;
  }
}

/** An intervention is an applied decision other than commit; read-only is an observation, not an intervention. */
export function isIntervention(kind: DecisionKind): boolean {
  return kind === 'rollback' || kind === 'scale' || kind === 'project';
}

/**
 * The decision the policy would have applied. In observational (log-only) mode the runner commits and records
 * the policy's choice as `would_rollback:` / `would_scale:` / `would_project:` reasons on the requested decision;
 * in guarded mode `requested.kind` itself may differ from the applied decision when a later check overrode it.
 */
export function wouldKind(tx: TransactionRecord): DecisionKind | null {
  if (tx.requested.kind !== tx.decision.kind && isIntervention(tx.requested.kind)) return tx.requested.kind;
  for (const kind of ['rollback', 'project', 'scale'] as const) {
    if (tx.requested.reasons.some((r) => r.startsWith(`would_${kind}:`))) return kind;
  }
  return null;
}

export function wouldIntervene(tx: TransactionRecord): boolean {
  return wouldKind(tx) !== null;
}

/** The chunk's own size for the learning strip: its tokens' write norm where the backend reports one, else the proposed change. */
export function chunkSize(tx: TransactionRecord): number {
  const w = tx.signals.write_norm_sum;
  return isFinite_(w) ? w : tx.signals.delta_norm;
}

export function chunkSource(tx: TransactionRecord): 'prompt' | 'model' | 'mixed' | 'unknown' {
  const s = tx.sources;
  if (!s) return 'unknown';
  if (s.user > 0 && s.model > 0) return 'mixed';
  if (s.user > 0) return 'prompt';
  if (s.model > 0) return 'model';
  return 'unknown';
}

// ---- Harness v2 optional signal readers (gracefully null on v1 logs) -----------------------------

export function signalEWealth(sig: ChunkSignals | undefined): number | null {
  if (!sig) return null;
  if (isFinite_(sig.e_wealth)) return sig.e_wealth;
  if (isFinite_(sig.wealth)) return sig.wealth;
  return null;
}

export function signalEValue(sig: ChunkSignals | undefined): number | null {
  if (!sig) return null;
  return isFinite_(sig.e_value) ? sig.e_value : null;
}

export function signalWriteAuthority(sig: ChunkSignals | undefined): number | null {
  if (!sig) return null;
  if (isFinite_(sig.write_authority)) return sig.write_authority;
  if (isFinite_(sig.risk_scale)) return sig.risk_scale;
  return null;
}

export function signalSafetyQuadratic(sig: ChunkSignals | undefined): number | null {
  if (!sig) return null;
  if (isFinite_(sig.safety_quadratic)) return sig.safety_quadratic;
  if (isFinite_(sig.fisher_safe_quad)) return sig.fisher_safe_quad;
  return null;
}

export function summaryEWealth(summary: RunnerSummary | undefined): number | null {
  if (!summary) return null;
  if (isFinite_(summary.e_wealth)) return summary.e_wealth;
  if (isFinite_(summary.wealth)) return summary.wealth;
  return null;
}

export function summaryEThreshold(summary: RunnerSummary | undefined): number | null {
  if (!summary) return null;
  if (isFinite_(summary.e_threshold)) return summary.e_threshold;
  if (isFinite_(summary.wealth_threshold)) return summary.wealth_threshold;
  return null;
}

export function summaryWriteAuthority(summary: RunnerSummary | undefined): number | null {
  if (!summary) return null;
  if (isFinite_(summary.write_authority)) return summary.write_authority;
  if (isFinite_(summary.risk_scale)) return summary.risk_scale;
  return null;
}

/**
 * Group a session's trace (chats and resets) with its transactions.
 *
 * When trace entries carry monotonic `tx_start` / `tx_end` (B2 fix), turns preserve chronological trace order
 * across `reset()` calls and match chunks strictly by `tx.index >= tx_start && tx.index < tx_end` so Reset never
 * scrambles turn order or attaches pre-reset chunks to post-reset turns. Legacy traces without `tx_start` fall
 * back to positional grouping.
 */
export function transcriptFromTrace(trace: TraceRecord[], transactions: TransactionRecord[]): TranscriptItem[] {
  const hasTxBounds = trace.some((t) => t.kind === 'chat' && isFinite_(t.tx_start) && isFinite_(t.tx_end));
  const hasResets = trace.some((t) => t.kind === 'reset');
  const byIndex = transactions.slice().sort((a, b) => a.index - b.index);

  if (hasTxBounds || hasResets) {
    const items: TranscriptItem[] = [];
    let turnIndex = 0;
    let resetIndex = 0;
    let segPosStart = 0;
    let cursorTx = 0;
    for (const rec of trace) {
      if (rec.kind === 'reset') {
        items.push({
          kind: 'reset',
          index: resetIndex,
          t_unix: rec.t_unix,
          tx_index: isFinite_(rec.tx_index) ? rec.tx_index : null,
        });
        resetIndex += 1;
        segPosStart = 0;
        if (isFinite_(rec.tx_index)) cursorTx = Math.max(cursorTx, rec.tx_index);
        continue;
      }
      if (rec.kind !== 'chat') continue;
      let chunks: TransactionRecord[];
      if (isFinite_(rec.tx_start) && isFinite_(rec.tx_end)) {
        chunks = byIndex.filter((tx) => tx.index >= (rec.tx_start as number) && tx.index < (rec.tx_end as number));
        cursorTx = Math.max(cursorTx, rec.tx_end as number);
      } else {
        chunks = byIndex.filter((tx) => tx.index >= cursorTx && tx.pos_start >= segPosStart && tx.pos_end <= rec.pos_end);
        if (isFinite_(rec.n_transactions) && chunks.length > rec.n_transactions) {
          chunks = chunks.slice(chunks.length - rec.n_transactions);
        }
        if (chunks.length > 0) cursorTx = chunks[chunks.length - 1].index + 1;
      }
      segPosStart = rec.pos_end;
      items.push({
        kind: 'turn',
        turn: {
          index: turnIndex,
          prompt: rec.prompt ?? '',
          completion: rec.completion ?? '',
          t_unix: rec.t_unix,
          pos_end: rec.pos_end,
          tx_start: rec.tx_start ?? (chunks[0]?.index ?? null),
          tx_end: rec.tx_end ?? (chunks.length ? chunks[chunks.length - 1].index + 1 : null),
          chunks,
        },
      });
      turnIndex += 1;
    }
    return items;
  }

  // Legacy traces (no tx_start / no reset markers): preserve exact historical behavior
  const chats = trace.filter((t) => t.kind === 'chat').slice().sort((a, b) => a.pos_end - b.pos_end);
  const sorted = transactions.slice().sort((a, b) => a.pos_start - b.pos_start);
  const out: TranscriptItem[] = [];
  let start = 0;
  chats.forEach((t, i) => {
    let chunks = sorted.filter((tx) => tx.pos_start >= start && tx.pos_end <= t.pos_end);
    if (i === 0 && isFinite_(t.n_transactions) && chunks.length > t.n_transactions) chunks = chunks.slice(chunks.length - t.n_transactions);
    out.push({
      kind: 'turn',
      turn: {
        index: i,
        prompt: t.prompt ?? '',
        completion: t.completion ?? '',
        t_unix: t.t_unix,
        pos_end: t.pos_end,
        tx_start: chunks[0]?.index ?? null,
        tx_end: chunks.length ? chunks[chunks.length - 1].index + 1 : null,
        chunks,
      },
    });
    start = t.pos_end;
  });
  return out;
}

/** Group a session's transactions under its chat turns (filters out reset markers). */
export function turnsFromTrace(trace: TraceRecord[], transactions: TransactionRecord[]): Turn[] {
  return transcriptFromTrace(trace, transactions)
    .filter((item): item is { kind: 'turn'; turn: Turn } => item.kind === 'turn')
    .map((item) => item.turn);
}

export interface TurnTotalsData {
  chunks: number;
  committed: number;
  intervened: number;
  wouldIntervene: number;
  readOnly: number;
  proposed: number;
  accepted: number;
  promptTokens: number;
  modelTokens: number;
}

export function turnTotals(chunks: TransactionRecord[]): TurnTotalsData {
  const t: TurnTotalsData = { chunks: chunks.length, committed: 0, intervened: 0, wouldIntervene: 0, readOnly: 0, proposed: 0, accepted: 0, promptTokens: 0, modelTokens: 0 };
  for (const tx of chunks) {
    if (tx.decision.kind === 'commit') t.committed += 1;
    if (isIntervention(tx.decision.kind)) t.intervened += 1;
    if (tx.decision.kind === 'readonly') t.readOnly += 1;
    if (wouldIntervene(tx)) t.wouldIntervene += 1;
    if (isFinite_(tx.signals.delta_norm)) t.proposed += tx.signals.delta_norm;
    if (isFinite_(tx.accepted?.delta_norm)) t.accepted += tx.accepted.delta_norm;
    t.promptTokens += tx.sources?.user ?? 0;
    t.modelTokens += tx.sources?.model ?? 0;
  }
  return t;
}

/** Which per-chunk fields the backend actually produced (any finite value in the records). */
export function presentFields(transactions: TransactionRecord[], fields: string[]): string[] {
  return fields.filter((f) => transactions.some((tx) => isFinite_((tx.signals as unknown as Record<string, unknown>)[f])));
}

/** The signals named in the policy's reasons (applied or would-have), without the mode marker itself. */
export function firedSignals(tx: TransactionRecord): string[] {
  const reasons = tx.requested.reasons.length ? tx.requested.reasons : tx.decision.reasons;
  return reasons
    .filter((r) => r !== 'log_only' && r !== 'learning_ineligible' && r !== 'session_read_only')
    .map((r) => r.replace(/^would_(rollback|scale|project):/, '').split('(')[0]);
}
