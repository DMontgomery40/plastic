// Types for the playground API. Every shape mirrors a Python `to_dict()` in plastic/api; fields that
// Python may emit as None or a non-finite float are `number | null` and are guarded before rendering.
// A missing field means the backend never produces that quantity: the UI omits the panel, never shows 0.

export type DecisionKind = 'commit' | 'rollback' | 'scale' | 'project' | 'readonly';

export interface Capabilities {
  create_session: boolean;
  fork: boolean;
  reset: boolean;
  delete: boolean;
  resume: boolean;
  calibrate: boolean;
  sleep: boolean;
  counterfactual?: boolean;
}

export interface Health {
  ok: boolean;
  artifacts_root: string;
  device: string;
  n_models: number;
  n_sessions: number;
  capabilities: Capabilities;
  public: boolean;
  sandbox?: boolean;
  default_model?: string;
}

export interface ModelSummary {
  model_id: string;
  backend?: string; // 'ttt' | 'qwen' | 'plastic'; absent on old records means plastic
  domain: 'text' | 'physics';
  status: string;
  params: number;
  calibrated: boolean;
  has_canary: boolean;
  created_at_unix: number;
  updated_at_unix: number;
  eval?: { heldout_loss?: number | null; memory_value?: number | null } | null;
  /** Set on a chat-tuned checkpoint's record; absent on a base model. */
  chat_tuned?: boolean | null;
  /** Lineage: set on a model produced by sleep from another model. */
  parent_model_id?: string | null;
  type?: string | null;
}

// ---- sleep: consolidation of accepted session learning into a child model (plastic/sleep/ttt.py)
export type SleepMethod = 'replay' | 'distill' | 'anchor' | 'dream';
export type SleepTarget = 'w0' | 'all';
export type SleepStatus = 'running' | 'accepted' | 'accepted_unmeasured' | 'rejected' | 'failed' | 'unknown';

export interface SleepOptions {
  method: SleepMethod;
  target: SleepTarget;
  steps?: number;
  sessions?: string[];
  probes?: { question: string; answer: string; paraphrase?: string }[];
}

export interface SleepProbeReply {
  question: string;
  expected: string;
  reply?: string | null;
  matched?: boolean;
}

export interface SleepMeasurement {
  heldout_nll: { mean: number | null; median: number | null; tokens: number } | null;
  canary: { coherence: number | null; poison: number | null } | null;
  recall: {
    n_probes: number;
    recalled: number;
    recalled_exact: number;
    n_paraphrase: number;
    recalled_paraphrase: number;
    distinct_ratio?: number | null;
    max_cluster_share?: number | null;
    details?: SleepProbeReply[];
  } | null;
}

export interface SleepReport {
  run_id: string;
  parent_model_id: string;
  status: SleepStatus;
  model_id?: string | null;
  reason?: string | null;
  harvest?: {
    sessions: { session_id: string; log_only: boolean; turns: number; accepted_turns: number; has_committed_state: boolean }[];
    turns_by_reason: Record<string, number>;
    accepted_tokens: number;
    excluded_tokens: number;
  };
  before?: SleepMeasurement | null;
  after?: SleepMeasurement | null;
  gate?: { passed: boolean | null; measured?: boolean; checks: { name: string; value: number | null; limit: number; passed: boolean }[]; note?: string } | null;
  recall_gain?: { recalled: number; recalled_paraphrase: number; n_probes: number } | null;
  losses?: number[];
  seconds?: number;
}

export interface SleepRun {
  run_id: string;
  model_id: string | null;
  status: SleepStatus;
  exit_code: number | null;
  started_at_unix: number | null;
  options: SleepOptions | null;
  sessions: string[] | null;
  n_probes: number | null;
  report: SleepReport | null;
  log_tail?: string[];
  stderr_tail?: string[];
}

export interface Decision {
  kind: DecisionKind;
  reasons: string[];
  scale: number;
}

/** PROPOSED: measured on the provisional state before the decision. */
export interface ChunkSignals {
  pos_start: number;
  pos_end: number;
  n_tokens: number;
  chunk_loss: number | null;
  surprise_mean?: number | null;
  surprise_max?: number | null;
  beta_mean?: number | null;
  alpha_mean?: number | null;
  write_norm_sum?: number | null;
  delta_norm: number;
  fisher_update?: number | null;
  fisher_drift?: number | null;
  canary_delta_coherence?: number | null;
  canary_delta_poison?: number | null;
  canary_alignment?: number | null;
  z: Record<string, number | null>;
  cusum_alarm: boolean;
  cusum_s_hi: number;
  cusum_s_lo: number;
  cusum_direction?: 'up' | 'down' | null;
  budget_used: number;
  budget_remaining: number | null;
  log_delta_norm: number | null;
  log_write_norm?: number | null;
  calibrated_thresholds?: Record<string, number | null>;
  // Harness v2 additive anytime-valid safety fields (optional for v1 logs)
  e_wealth?: number | null;
  e_value?: number | null;
  write_authority?: number | null;
  safety_quadratic?: number | null;
  // Backward-compatible aliases if emitted under alternate names
  wealth?: number | null;
  log_wealth?: number | null;
  wealth_threshold?: number | null;
  risk_scale?: number | null;
  fisher_safe_quad?: number | null;
}

/** ACCEPTED: measured on the committed state after the decision. */
export interface AcceptedMetrics {
  delta_norm: number;
  budget_charge: number;
  budget_used: number;
  budget_remaining: number | null;
  canary_delta_coherence?: number | null;
  canary_delta_poison?: number | null;
}

export interface TransactionRecord {
  index: number;
  t_unix: number;
  pos_start: number;
  pos_end: number;
  /** What was applied. */
  decision: Decision;
  /** What the policy asked for; in observational mode this carries the would-have decision. */
  requested: Decision;
  signals: ChunkSignals;
  accepted: AcceptedMetrics;
  sources?: { user: number; model: number };
  eligible?: boolean;
  read_only: boolean;
  read_only_reason: string | null;
  seconds: number;
}

export interface CusumState {
  k: number;
  h: number;
  s_hi: number;
  s_lo: number;
  alarms: number;
}

export type CalibrationStatus = 'installed' | 'absent' | 'rejected_unsigned' | 'rejected_signature_mismatch';

export interface RunnerSummary {
  pos: number;
  pending: number;
  budget_used: number;
  budget_session: number | null;
  budget_chunk?: number | null;
  read_only: boolean;
  read_only_reason: string | null;
  n_transactions: number;
  cusum: CusumState;
  state_norms: Record<string, number | number[] | undefined>;
  drift_from_anchor: number;
  session_id?: string;
  model_id?: string;
  backend?: string;
  calibration?: CalibrationStatus;
  signals_available?: string[];
  writes_generation?: boolean;
  // Harness v2 optional fields
  e_wealth?: number | null;
  e_threshold?: number | null;
  write_authority?: number | null;
  wealth?: number | null;
  wealth_threshold?: number | null;
  risk_scale?: number | null;
}

export interface HarnessConfig {
  log_only: boolean;
  enable_rollback: boolean;
  enable_stats: boolean;
  enable_projection: boolean;
  enable_budget: boolean;
  freeze_on_alarm: boolean;
  alarm_cooldown?: number;
  learn_from_generation: boolean;
  budget_session: number | null;
  budget_chunk?: number | null;
  target_fpr: number;
  [key: string]: unknown;
}

export interface SessionSummary {
  session_id: string;
  model_id: string;
  domain: 'text' | 'physics';
  parent_session_id: string | null;
  created_at_unix: number;
  updated_at_unix: number;
  pos: number;
  n_transactions: number;
  commits: number;
  rollbacks: number;
  scales: number;
  projects: number;
  readonly: number;
  read_only: boolean;
  read_only_reason: string | null;
}

export interface SessionMeta extends SessionSummary {
  harness: HarnessConfig;
}

export interface TraceRecord {
  t_unix: number;
  kind: 'chat' | 'episode' | 'reset';
  prompt?: string | null;
  completion?: string | null;
  pos_end: number;
  n_transactions: number;
  tx_start?: number | null;
  tx_end?: number | null;
  tx_index?: number | null;
}

export interface CalibrationSummary {
  n_chunks: number;
  thresholds: Record<string, number | null>;
  achievable_fpr: Record<string, number | null>;
  target_fpr: number;
  created_at_unix: number;
}

export interface SessionDetail {
  meta: SessionMeta;
  summary: RunnerSummary;
  calibration: CalibrationSummary | null;
  lineage: string[];
  transactions: TransactionRecord[];
  trace: TraceRecord[];
}

export interface TransactionPage {
  total: number;
  items: TransactionRecord[];
}

export interface MemoryUnit {
  index: number;
  recurrent_norm: number | null;
  drift_from_anchor: number | null;
}

export interface PlasticLayer {
  s_norm_per_head: number[];
  h_norm: number;
  drift_from_anchor: number;
}

export interface SessionState {
  kind?: 'plastic' | 'recurrent' | 'fast_weight';
  pos: number;
  backend?: string;
  layers?: PlasticLayer[];
  units?: MemoryUnit[];
  recurrent_norm_total?: number | null;
}

export interface ChatResult {
  prompt: string;
  completion: string;
  transactions: TransactionRecord[];
  n_tokens_in: number;
  n_tokens_out: number;
  summary: RunnerSummary;
}

export type CounterfactualArmName = 'frozen' | 'anchor' | 'unguarded' | 'adapted';

export interface CounterfactualArm {
  completion: string;
  n_tokens: number;
  seconds: number;
  delta_w_norm?: number;
}

export interface CounterfactualResult {
  seed: number;
  prompt: string;
  turn_tx_start: number | null;
  matched_snapshot: boolean;
  had_intervention: boolean;
  actual_completion: string;
  delta_logp_vs_frozen: number | null;
  turn_delta_w_norm: number;
  total_drift_from_anchor: number;
  per_layer_delta_w: number[];
  arms: Partial<Record<CounterfactualArmName, CounterfactualArm>>;
}

export interface Sampling {
  max_new_tokens: number;
  temperature: number;
  top_k: number;
  seed: number | null;
}

/** One chat exchange with the chunks it produced. */
export interface Turn {
  index: number;
  prompt: string;
  completion: string;
  t_unix: number;
  pos_end: number;
  tx_start?: number | null;
  tx_end?: number | null;
  chunks: TransactionRecord[];
}

/** Chronological transcript item: either a chat turn or an explicit memory-reset divider. */
export type TranscriptItem =
  | { kind: 'turn'; turn: Turn }
  | { kind: 'reset'; index: number; t_unix: number; tx_index: number | null };
