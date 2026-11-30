// One store, three concerns: what the server allows, which session is open, and what it produced.
// Components read slices and call actions; nothing else talks to the API.

import { create } from 'zustand';
import * as api from './client';
import { ApiError } from './client';
import type {
  Capabilities,
  ChatResult,
  CounterfactualArmName,
  CounterfactualResult,
  Health,
  ModelSummary,
  Sampling,
  SessionDetail,
  SessionState,
  SessionSummary,
  SleepOptions,
  SleepRun,
  TransactionRecord,
} from './types';

export const TABS = ['chat', 'signals', 'sessions', 'sleep'] as const;
export type Tab = (typeof TABS)[number];
export const TAB_LABELS: Record<Tab, string> = {
  chat: 'Workbench',
  signals: 'Telemetry',
  sessions: 'Sleep Lab',
  sleep: 'Archive',
};

/** A shared link to the Archive (#archive/... or legacy #sleep/...) opens that tab. */
function initialTab(): Tab {
  if (typeof window === 'undefined') return 'chat';
  const h = window.location.hash;
  return h.startsWith('#archive') || h.startsWith('#sleep') ? 'sleep' : 'chat';
}

/** Most recent chunks kept in memory and drawn. */
export const TX_WINDOW = 400;

const NO_CAPABILITIES: Capabilities = {
  create_session: false,
  fork: false,
  reset: false,
  delete: false,
  resume: false,
  calibrate: false,
  sleep: false,
  counterfactual: false,
};

export interface PlaygroundState {
  health: Health | null;
  healthChecked: boolean;
  /** True while initial /api/health is slow (>2.5s) or waking a scale-to-zero GPU worker. */
  waking: boolean;
  models: ModelSummary[];
  sessions: SessionSummary[];
  currentSessionId: string | null;
  detail: SessionDetail | null;
  transactions: TransactionRecord[];
  state: SessionState | null;
  lastChat: ChatResult | null;
  /** Cached non-mutating counterfactual comparisons keyed by turn key (`tx:<start>` or `turn:<idx>`). */
  counterfactuals: Record<string, CounterfactualResult>;
  counterfactualBusy: Record<string, boolean>;
  /** When enabled, sending a chat turn automatically requests a matched-seed counterfactual comparison. */
  compareOnSend: boolean;
  /** Optional prefilled probes pushed from Workbench scenarios into Sleep Lab. */
  sleepPresetProbes: string;
  /** True after a request failed since the last successful refresh: data shown may be stale. */
  stale: boolean;
  /** Chunk index whose 'why' drawer is open, or null. */
  selectedChunk: number | null;
  sampling: Sampling;
  tab: Tab;
  busy: { chat: boolean; session: boolean; mutation: boolean };
  /** model id whose real-chat calibration is running (it generates every response, so it takes minutes) */
  calibrating: string | null;
  /** sleep runs known to the server, newest first; a running one is polled by the Sleep Lab screen */
  sleepRuns: SleepRun[];
  error: string | null;

  capabilities: () => Capabilities;
  setTab: (tab: Tab) => void;
  selectChunk: (index: number | null) => void;
  setSampling: (patch: Partial<Sampling>) => void;
  setCompareOnSend: (v: boolean) => void;
  setSleepPresetProbes: (text: string) => void;
  clearError: () => void;
  bootstrap: () => Promise<void>;
  refreshSessions: () => Promise<void>;
  refreshModels: () => Promise<void>;
  selectSession: (sessionId: string | null) => Promise<void>;
  reloadCurrent: () => Promise<void>;
  sendChat: (prompt: string) => Promise<boolean>;
  fetchCounterfactual: (
    turnKey: string,
    prompt: string,
    turnTxStart: number | null,
    arms?: CounterfactualArmName[],
  ) => Promise<CounterfactualResult | null>;
  createSession: (modelId: string, guarded: boolean, cooldown?: number) => Promise<string | null>;
  resetSession: (sessionId: string) => Promise<void>;
  resumeSession: (sessionId: string) => Promise<void>;
  forkSession: (sessionId: string) => Promise<string | null>;
  deleteSession: (sessionId: string) => Promise<void>;
  calibrate: (modelId: string) => Promise<void>;
  refreshSleep: () => Promise<void>;
  startSleep: (modelId: string, options: SleepOptions) => Promise<void>;
  openChildSession: (modelId: string) => Promise<void>;
}

function message(err: unknown): string {
  if (err instanceof ApiError) return err.status === 0 ? `Connection failed: ${err.message}` : err.message;
  return err instanceof Error ? err.message : String(err);
}

export const useStore = create<PlaygroundState>((set, get) => ({
  health: null,
  healthChecked: false,
  waking: false,
  models: [],
  sessions: [],
  currentSessionId: null,
  detail: null,
  transactions: [],
  state: null,
  lastChat: null,
  counterfactuals: {},
  counterfactualBusy: {},
  compareOnSend: false,
  sleepPresetProbes: '',
  stale: false,
  selectedChunk: null,
  sampling: { max_new_tokens: 96, temperature: 0.7, top_k: 40, seed: null },
  tab: initialTab(),
  busy: { chat: false, session: false, mutation: false },
  calibrating: null,
  sleepRuns: [],
  error: null,

  capabilities: () => get().health?.capabilities ?? NO_CAPABILITIES,
  setTab: (tab) => set({ tab }),
  selectChunk: (index) => set({ selectedChunk: index }),
  setSampling: (patch) => set({ sampling: { ...get().sampling, ...patch } }),
  setCompareOnSend: (v) => set({ compareOnSend: v }),
  setSleepPresetProbes: (text) => set({ sleepPresetProbes: text }),
  clearError: () => set({ error: null }),

  bootstrap: async () => {
    const wakeTimer = typeof window !== 'undefined'
      ? window.setTimeout(() => {
          if (!get().healthChecked) set({ waking: true });
        }, 2500)
      : null;
    try {
      const [health, models, sessions] = await Promise.all([api.getHealth(), api.getModels(), api.getSessions()]);
      if (wakeTimer !== null) window.clearTimeout(wakeTimer);
      set({ health, models, sessions, healthChecked: true, waking: false, stale: false, error: null });
      const text = sessions.filter((s) => s.domain === 'text');
      const current = get().currentSessionId;
      // open the catalog's first model (the pinned public model comes first), not whichever session sorts first
      const firstModel = models.find((m) => text.some((s) => s.model_id === m.model_id))?.model_id;
      const opening = text.find((s) => s.model_id === firstModel) ?? text[0];
      const pick = current && text.some((s) => s.session_id === current) ? current : opening?.session_id ?? null;
      await get().selectSession(pick);
    } catch (err) {
      if (wakeTimer !== null) window.clearTimeout(wakeTimer);
      const isCold = err instanceof ApiError && (err.coldStart || err.status === 503);
      if (isCold && !get().health) {
        set({ waking: true, error: null });
        window.setTimeout(() => void get().bootstrap(), 2500);
        return;
      }
      set({ healthChecked: true, waking: false, stale: true, error: message(err) });
    }
  },

  refreshSessions: async () => {
    try {
      const sessions = await api.getSessions();
      set({ sessions, stale: false });
    } catch (err) {
      set({ stale: true, error: message(err) });
    }
  },

  refreshModels: async () => {
    try {
      set({ models: await api.getModels() });
    } catch (err) {
      set({ error: message(err) });
    }
  },

  selectSession: async (sessionId) => {
    set({
      currentSessionId: sessionId,
      detail: null,
      transactions: [],
      state: null,
      lastChat: null,
      selectedChunk: null,
      counterfactuals: {},
      counterfactualBusy: {},
    });
    if (!sessionId) return;
    await get().reloadCurrent();
  },

  reloadCurrent: async () => {
    const id = get().currentSessionId;
    if (!id) return;
    set({ busy: { ...get().busy, session: true } });
    try {
      const [detail, first, state] = await Promise.all([
        api.getSession(id),
        api.getTransactions(id, TX_WINDOW, 0),
        api.getSessionState(id),
      ]);
      const page = first.total > first.items.length ? await api.getTransactions(id, TX_WINDOW, first.total - TX_WINDOW) : first;
      if (get().currentSessionId !== id) return;
      set({ detail, transactions: page.items, state, stale: false, error: null });
    } catch (err) {
      set({ stale: true, error: message(err) });
    } finally {
      set({ busy: { ...get().busy, session: false } });
    }
  },

  sendChat: async (prompt) => {
    const id = get().currentSessionId;
    if (!id || !prompt.trim() || get().busy.chat) return false;
    set({ busy: { ...get().busy, chat: true }, error: null });
    try {
      const sampling = get().sampling;
      const result = await api.chat(id, prompt, sampling);
      set({ lastChat: result });
      await Promise.all([get().reloadCurrent(), get().refreshSessions()]);
      if (get().compareOnSend && get().capabilities().counterfactual !== false) {
        const txIndices = result.transactions.map((t) => t.index).filter((n) => typeof n === 'number');
        const txStart = txIndices.length ? Math.min(...txIndices) : null;
        const turnKey = txStart !== null ? `tx:${txStart}` : `prompt:${prompt}`;
        void get().fetchCounterfactual(turnKey, prompt, txStart);
      }
      return true;
    } catch (err) {
      set({ stale: get().stale || !(err instanceof ApiError) || err.status < 400 || err.status >= 500, error: message(err) });
      return false;
    } finally {
      set({ busy: { ...get().busy, chat: false } });
    }
  },

  fetchCounterfactual: async (turnKey, prompt, turnTxStart, arms) => {
    const id = get().currentSessionId;
    if (!id || get().counterfactualBusy[turnKey]) return null;
    set({ counterfactualBusy: { ...get().counterfactualBusy, [turnKey]: true }, error: null });
    try {
      const s = get().sampling;
      const isPublic = get().health?.public ?? false;
      const cf = await api.runCounterfactual(id, {
        prompt,
        turn_tx_start: turnTxStart,
        arms,
        max_new_tokens: Math.min(isPublic ? 96 : 128, s.max_new_tokens),
        temperature: s.temperature,
        top_k: s.top_k,
        seed: s.seed !== null ? s.seed : turnTxStart !== null ? null : 42,
      });
      if (get().currentSessionId !== id) return null;
      set({ counterfactuals: { ...get().counterfactuals, [turnKey]: cf } });
      return cf;
    } catch (err) {
      set({ error: message(err) });
      return null;
    } finally {
      const next = { ...get().counterfactualBusy };
      delete next[turnKey];
      set({ counterfactualBusy: next });
    }
  },

  createSession: async (modelId, guarded, cooldown = 0) => {
    set({ busy: { ...get().busy, mutation: true }, error: null });
    try {
      const harness = guarded
        ? { log_only: false, alarm_cooldown: cooldown }
        : { log_only: true, freeze_on_alarm: false };
      const created = await api.createSession({ model_id: modelId, harness });
      await get().refreshSessions();
      await get().selectSession(created.session_id);
      set({ tab: 'chat' });
      return created.session_id;
    } catch (err) {
      set({ error: message(err) });
      return null;
    } finally {
      set({ busy: { ...get().busy, mutation: false } });
    }
  },

  resetSession: async (sessionId) => {
    set({ busy: { ...get().busy, mutation: true }, error: null });
    try {
      await api.resetSession(sessionId);
      await get().refreshSessions();
      if (get().currentSessionId === sessionId) await get().selectSession(sessionId);
    } catch (err) {
      set({ error: message(err) });
    } finally {
      set({ busy: { ...get().busy, mutation: false } });
    }
  },

  resumeSession: async (sessionId) => {
    set({ busy: { ...get().busy, mutation: true }, error: null });
    try {
      await api.resumeSession(sessionId);
      await get().refreshSessions();
      if (get().currentSessionId === sessionId) await get().reloadCurrent();
    } catch (err) {
      set({ error: message(err) });
    } finally {
      set({ busy: { ...get().busy, mutation: false } });
    }
  },

  forkSession: async (sessionId) => {
    set({ busy: { ...get().busy, mutation: true }, error: null });
    try {
      const child = await api.forkSession(sessionId);
      await get().refreshSessions();
      await get().selectSession(child.session_id);
      return child.session_id;
    } catch (err) {
      set({ error: message(err) });
      return null;
    } finally {
      set({ busy: { ...get().busy, mutation: false } });
    }
  },

  deleteSession: async (sessionId) => {
    set({ busy: { ...get().busy, mutation: true }, error: null });
    try {
      await api.deleteSession(sessionId);
      const sessions = await api.getSessions();
      set({ sessions });
      if (get().currentSessionId === sessionId) {
        const next = sessions.find((s) => s.domain === 'text')?.session_id ?? null;
        await get().selectSession(next);
      }
    } catch (err) {
      set({ error: message(err) });
    } finally {
      set({ busy: { ...get().busy, mutation: false } });
    }
  },

  refreshSleep: async () => {
    if (!get().capabilities().sleep) return;
    try {
      const runs = await api.listSleep();
      const wasRunning = get().sleepRuns.some((r) => r.status === 'running');
      set({ sleepRuns: runs });
      if (wasRunning && !runs.some((r) => r.status === 'running')) {
        await Promise.all([get().refreshModels(), get().refreshSessions()]);
      }
    } catch (err) {
      set({ error: message(err) });
    }
  },

  startSleep: async (modelId, options) => {
    set({ busy: { ...get().busy, mutation: true }, error: null });
    try {
      const run = await api.startSleep(modelId, options);
      set({ sleepRuns: [run, ...get().sleepRuns.filter((r) => r.run_id !== run.run_id)] });
    } catch (err) {
      set({ error: message(err) });
    } finally {
      set({ busy: { ...get().busy, mutation: false } });
    }
  },

  openChildSession: async (modelId) => {
    const caps = get().capabilities();
    if (caps.create_session) {
      await get().createSession(modelId, true, 3);
      return;
    }
    await get().refreshSessions();
    const existing = get().sessions.find((s) => s.model_id === modelId && s.domain === 'text');
    if (existing) {
      await get().selectSession(existing.session_id);
      set({ tab: 'chat' });
    }
  },

  calibrate: async (modelId) => {
    set({ busy: { ...get().busy, mutation: true }, calibrating: modelId, error: null });
    try {
      await api.calibrateModel(modelId);
      const models = await api.getModels();
      set({ models });
      if (get().currentSessionId) await get().reloadCurrent();
    } catch (err) {
      set({ error: message(err) });
    } finally {
      set({ busy: { ...get().busy, mutation: false }, calibrating: null });
    }
  },
}));
