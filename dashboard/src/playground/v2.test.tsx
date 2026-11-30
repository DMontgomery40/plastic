// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { transcriptFromTrace, turnsFromTrace } from './format';
import { explainReason } from './reasons';
import { cusumGauge, sessionStatus, wealthGauge } from './status';
import { TAB_LABELS, useStore } from './store';
import { CounterfactualDrawer } from './chat/CounterfactualDrawer';
import { SessionsScreen } from './sessions/SessionsScreen';
import { SleepPanel } from './sessions/SleepPanel';
import { SignalsScreen } from './signals/SignalsScreen';
import type { CounterfactualResult, ModelSummary, RunnerSummary, SessionDetail, TraceRecord, TransactionRecord } from './types';

const PLAYGROUND_RAW = import.meta.glob(
  ['./**/*.ts', './**/*.tsx', '!./**/*.test.ts', '!./**/*.test.tsx'],
  { eager: true, query: '?raw', import: 'default' },
) as Record<string, string>;

function makeTx(
  index: number,
  posStart: number,
  posEnd: number,
  extra: Partial<TransactionRecord> = {},
): TransactionRecord {
  const decision = extra.decision ?? { kind: 'commit' as const, reasons: [], scale: 1 };
  return {
    index,
    t_unix: 100 + index,
    pos_start: posStart,
    pos_end: posEnd,
    decision,
    requested: extra.requested ?? decision,
    signals: {
      pos_start: posStart,
      pos_end: posEnd,
      n_tokens: posEnd - posStart,
      chunk_loss: 2.1,
      surprise_mean: 0.4,
      delta_norm: 0.3,
      z: {},
      cusum_alarm: false,
      cusum_s_hi: 0.5,
      cusum_s_lo: 0.1,
      budget_used: 0.3,
      budget_remaining: 9.7,
      log_delta_norm: -1.2,
      ...(extra.signals ?? {}),
    },
    accepted: { delta_norm: 0.3, budget_charge: 0.3, budget_used: 0.3, budget_remaining: 9.7, ...(extra.accepted ?? {}) },
    sources: { user: posEnd - posStart, model: 0 },
    eligible: true,
    read_only: false,
    read_only_reason: null,
    seconds: 0.05,
    ...extra,
  };
}

const initial = useStore.getState();

beforeEach(() => {
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify([]))));
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  useStore.setState(initial, true);
});

describe('B2: Reset trace chronology and tx_start/tx_end grouping', () => {
  it('preserves chronological order across Reset and prevents chunk leakage between pre- and post-reset turns', () => {
    const trace: TraceRecord[] = [
      { t_unix: 1, kind: 'chat', prompt: 'turn 1', completion: 'reply 1', pos_end: 16, n_transactions: 2, tx_start: 0, tx_end: 2 },
      { t_unix: 2, kind: 'reset', pos_end: 0, n_transactions: 0, tx_index: 2 },
      { t_unix: 3, kind: 'chat', prompt: 'turn 2', completion: 'reply 2', pos_end: 8, n_transactions: 1, tx_start: 2, tx_end: 3 },
    ];
    const txs = [
      makeTx(0, 0, 8),
      makeTx(1, 8, 16),
      // Post-reset pos restarts at 0!
      makeTx(2, 0, 8),
    ];
    const transcript = transcriptFromTrace(trace, txs);
    expect(transcript.map((item) => item.kind)).toEqual(['turn', 'reset', 'turn']);
    if (transcript[0].kind === 'turn' && transcript[1].kind === 'reset' && transcript[2].kind === 'turn') {
      expect(transcript[0].turn.prompt).toBe('turn 1');
      expect(transcript[0].turn.chunks.map((c) => c.index)).toEqual([0, 1]);
      expect(transcript[1].tx_index).toBe(2);
      expect(transcript[2].turn.prompt).toBe('turn 2');
      expect(transcript[2].turn.chunks.map((c) => c.index)).toEqual([2]);
    }
    const turns = turnsFromTrace(trace, txs);
    expect(turns.map((t) => t.prompt)).toEqual(['turn 1', 'turn 2']);
  });
});

describe('B4: Auto-resume dropdown reachability', () => {
  const model: ModelSummary = {
    model_id: 'lm_wikitext_l4',
    backend: 'plastic',
    domain: 'text',
    status: 'completed',
    params: 6_845_984,
    calibrated: false,
    has_canary: false,
    created_at_unix: 0,
    updated_at_unix: 0,
  };

  it.each([false, true])('renders Auto-resume whenever guarded is selected (public=%s)', (isPublic) => {
    useStore.setState({
      ...initial,
      models: [model],
      sessions: [],
      health: {
        ok: true,
        artifacts_root: '',
        device: 'cpu',
        n_models: 1,
        n_sessions: 0,
        public: isPublic,
        sandbox: isPublic,
        capabilities: {
          create_session: true,
          fork: true,
          reset: true,
          delete: true,
          resume: true,
          calibrate: !isPublic,
          sleep: false,
          counterfactual: true,
        },
      },
    }, true);
    render(<SessionsScreen />);
    const cooldown = screen.getByLabelText('Auto-resume') as HTMLSelectElement;
    expect([...cooldown.options].map((o) => o.value)).toEqual(['0', '3', '5']);
    fireEvent.change(screen.getByLabelText('Mode'), { target: { value: 'observational' } });
    expect(screen.queryByLabelText('Auto-resume')).toBeNull();
  });
});

describe('B5: Two-sided CUSUM and anytime-valid wealth copy', () => {
  const baseSummary = (over: Partial<RunnerSummary> = {}): RunnerSummary => ({
    pos: 32,
    pending: 0,
    budget_used: 0.4,
    budget_session: 10,
    budget_chunk: 0.5,
    read_only: false,
    read_only_reason: null,
    n_transactions: 2,
    cusum: { k: 0.5, h: 5, s_hi: 0.2, s_lo: 3.5, alarms: 0 },
    state_norms: {},
    drift_from_anchor: 0.4,
    ...over,
  });

  it('reports downward shift accurately when s_lo dominates s_hi', () => {
    const s = baseSummary({ cusum: { k: 0.5, h: 5, s_hi: 0.2, s_lo: 3.8, alarms: 0 } });
    const g = cusumGauge(s, false);
    expect(g.direction).toBe('down');
    expect(g.reading).toContain('↓');
    const detail = {
      meta: { session_id: 's', harness: { log_only: false } },
      summary: s,
      calibration: null,
      lineage: [],
      transactions: [],
      trace: [],
    } as unknown as SessionDetail;
    const status = sessionStatus(detail, [makeTx(0, 0, 16)]);
    expect(status?.light).toBe('watch');
    expect(status?.sentence).toContain('trending down (suppressed updates)');
    expect(status?.sentence).not.toContain('trending up');

    expect(explainReason('cusum_alarm', { cusumDirection: 'down' }).sentence).toContain('drifted downward');
    expect(explainReason('cusum_alarm', { cusumDirection: 'up' }).sentence).toContain('drifted upward');
  });

  it('surfaces anytime-valid safety wealth gauge and write authority when reported', () => {
    const s = baseSummary({ e_wealth: 72, e_threshold: 100, write_authority: 0.65, cusum: { k: 0.5, h: 5, s_hi: 0.1, s_lo: 0.1, alarms: 0 } });
    const wg = wealthGauge(s, [makeTx(0, 0, 16)], false);
    expect(wg).not.toBeNull();
    expect(wg!.level).toBe('watch');
    expect(wg!.reading).toContain('72 of 100');
    const detail = {
      meta: { session_id: 's', harness: { log_only: false } },
      summary: s,
      calibration: null,
      lineage: [],
      transactions: [],
      trace: [],
    } as unknown as SessionDetail;
    const status = sessionStatus(detail, [makeTx(0, 0, 16)]);
    expect(status?.light).toBe('watch');
    expect(status?.sentence).toContain('Cumulative safety evidence (wealth)');
    expect(status?.writeAuthority).toBe(0.65);
    expect(explainReason('e_wealth_alarm(120>=100)').sentence).toContain('120');
  });
});

describe('Workbench v2 tabs, Counterfactual Inspector, and Sleep Lab post-reset actions', () => {
  it('uses crisp 4-tab Workbench naming', () => {
    expect(TAB_LABELS).toEqual({
      chat: 'Workbench',
      signals: 'Telemetry',
      sessions: 'Sleep Lab',
      sleep: 'Archive',
    });
  });

  it('renders CounterfactualDrawer with Adapted vs Frozen vs Anchor, diff highlights, ΔlogP, and per-layer ΔW bars', () => {
    const cf: CounterfactualResult = {
      seed: 42,
      prompt: 'Where is Solis?',
      turn_tx_start: 0,
      matched_snapshot: true,
      had_intervention: false,
      actual_completion: 'Solis sits in Atacama.',
      delta_logp_vs_frozen: 1.42,
      turn_delta_w_norm: 0.41,
      total_drift_from_anchor: 1.18,
      per_layer_delta_w: [0.1, 0.25, 0.4, 0.15],
      arms: {
        frozen: { completion: 'Solis sits in Denver.', n_tokens: 4, seconds: 0.12 },
        anchor: { completion: 'Unknown location.', n_tokens: 2, seconds: 0.11 },
      },
    };
    render(<CounterfactualDrawer result={cf} />);
    expect(screen.getByText(/Counterfactual Inspector/)).toBeTruthy();
    expect(screen.getByText(/\+1\.42 nats\/tok/)).toBeTruthy();
    expect(screen.getByText(/Fresh Anchor \(W0\)/)).toBeTruthy();
    expect(screen.getByRole('list', { name: /Per-layer fast-weight delta/ }).children).toHaveLength(4);
    expect(screen.getByText('Atacama.').tagName).toBe('MARK');
  });

  it('offers Open Fresh Child Session and Revert Check buttons on accepted Sleep runs', () => {
    const openChild = vi.fn(async () => {});
    const ttt: ModelSummary = {
      model_id: 'ttt_mlp_760m_chat_v1', backend: 'ttt', domain: 'text', status: 'completed', params: 759_000_000,
      calibrated: false, has_canary: false, created_at_unix: 0, updated_at_unix: 0,
    };
    useStore.setState({
      ...initial,
      models: [ttt],
      sessions: [],
      openChildSession: openChild as never,
      sleepRuns: [{
        run_id: 'sleep_99_anchor_w0',
        model_id: 'ttt_mlp_760m_chat_v1',
        status: 'accepted',
        exit_code: 0,
        started_at_unix: 1000,
        options: { method: 'anchor', target: 'w0' },
        sessions: ['pub_a_main'],
        n_probes: 1,
        report: {
          run_id: 'sleep_99_anchor_w0',
          parent_model_id: 'ttt_mlp_760m_chat_v1',
          status: 'accepted',
          model_id: 'ttt_child_1',
          gate: { passed: true, checks: [{ name: 'heldout_nll_mean_rise', value: 0.01, limit: 0.05, passed: true }] },
        },
      }],
      health: {
        ok: true, artifacts_root: '', device: 'cuda', n_models: 1, n_sessions: 0, public: true, sandbox: true,
        capabilities: { create_session: true, fork: true, reset: true, delete: true, resume: true, calibrate: false, sleep: true, counterfactual: true },
      },
    }, true);
    render(<SleepPanel models={[ttt]} />);
    fireEvent.click(screen.getByRole('button', { name: 'Open Fresh Child Session' }));
    expect(openChild).toHaveBeenCalledWith('ttt_child_1');
    fireEvent.click(screen.getByRole('button', { name: 'Revert Check (Parent)' }));
    expect(openChild).toHaveBeenCalledWith('ttt_mlp_760m_chat_v1');
  });

  it('renders Telemetry wealth & write-authority charts when v2 fields are present', () => {
    const detail = {
      meta: {
        session_id: 's1', model_id: 'lm_tiny', domain: 'text', parent_session_id: null,
        created_at_unix: 0, updated_at_unix: 0, pos: 32, n_transactions: 2,
        commits: 2, rollbacks: 0, scales: 0, projects: 0, readonly: 0, read_only: false, read_only_reason: null,
        harness: { log_only: false, enable_stats: true, budget_chunk: 0.5 },
      },
      summary: {
        pos: 32, pending: 0, budget_used: 0.6, budget_session: 10, budget_chunk: 0.5,
        read_only: false, read_only_reason: null, n_transactions: 2,
        cusum: { k: 0.5, h: 5, s_hi: 0.5, s_lo: 0.1, alarms: 0 },
        e_wealth: 3.2, e_threshold: 100, write_authority: 0.85,
        state_norms: {}, drift_from_anchor: 0.6, backend: 'plastic',
      },
      calibration: { n_chunks: 64, thresholds: { chunk_loss: 4.5, surprise_mean: 1.2 }, achievable_fpr: {}, target_fpr: 0.01, created_at_unix: 0 },
      lineage: ['s1'],
      transactions: [],
      trace: [],
    } as unknown as SessionDetail;
    const txs = [
      makeTx(0, 0, 16, { signals: { e_wealth: 1.4, e_value: 1.4, write_authority: 0.95 } as never }),
      makeTx(1, 16, 32, { signals: { e_wealth: 3.2, e_value: 2.3, write_authority: 0.85 } as never }),
    ];
    useStore.setState({ ...initial, detail, transactions: txs, healthChecked: true }, true);
    render(<SignalsScreen />);
    expect(screen.getByText('Anytime-valid safety wealth (W_t)')).toBeTruthy();
    expect(screen.getByText('Smooth write authority (γ_t)')).toBeTruthy();
    expect(screen.getByText('Proposed vs accepted memory change')).toBeTruthy();
    const table = screen.getByRole('table');
    expect(within(table).getByText('wealth')).toBeTruthy();
    expect(within(table).getByText('γ')).toBeTruthy();
  });
});

describe('AGENTS.md dashboard UI floor on all playground sources', () => {
  const entries = Object.entries(PLAYGROUND_RAW);
  it('checks playground sources', () => expect(entries.length).toBeGreaterThan(10));

  for (const [file, text] of entries) {
    it(`${file}: zero emoji, zero font < 11px, zero opacity text de-emphasis`, () => {
      expect(text.match(/\p{Extended_Pictographic}/gu) ?? []).toEqual([]);
      const px = [...text.matchAll(/text-\[(\d+(?:\.\d+)?)px\]|fontSize[=:]\s*\{?\s*(\d+(?:\.\d+)?)/g)].map((m) => Number(m[1] ?? m[2]));
      expect(px.filter((v) => v < 11)).toEqual([]);
      expect(text.match(/\b(?:text-opacity|opacity)-\d+/g) ?? []).toEqual([]);
    });

    if (!file.endsWith('/format.ts')) {
      it(`${file}: zero ad-hoc hex colors outside token files`, () => {
        expect(text.match(/#[0-9a-fA-F]{3,8}\b/g) ?? []).toEqual([]);
      });
    }
  }
});
