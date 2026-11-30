import { lazy, Suspense, useEffect } from 'react';
import { Empty } from '../components/panels/Empty';
import { ChatScreen } from './chat/ChatScreen';
import { Header } from './Header';
import { StatusHeader } from './StatusHeader';
import { WhyDrawer } from './WhyDrawer';
import { SessionsScreen } from './sessions/SessionsScreen';
import { SignalsScreen } from './signals/SignalsScreen';
import { TABS, useStore } from './store';
import { Button, ErrorBanner } from './ui';

// the Archive observatory is loaded on demand so the live workbench does not carry its code
const ObservatoryScreen = lazy(() => import('../observatory/ObservatoryScreen').then((m) => ({ default: m.ObservatoryScreen })));

function isTyping(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName) || target.isContentEditable;
}

export default function App() {
  const tab = useStore((s) => s.tab);
  const setTab = useStore((s) => s.setTab);
  const error = useStore((s) => s.error);
  const clearError = useStore((s) => s.clearError);
  const bootstrap = useStore((s) => s.bootstrap);
  const health = useStore((s) => s.health);
  const healthChecked = useStore((s) => s.healthChecked);
  const waking = useStore((s) => s.waking);
  const health_public = health?.public ?? false;

  useEffect(() => {
    void bootstrap();
  }, [bootstrap]);

  // number keys switch screens when not typing
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey || isTyping(e.target)) return;
      const n = Number(e.key);
      if (n >= 1 && n <= TABS.length) {
        e.preventDefault();
        setTab(TABS[n - 1]);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [setTab]);

  // Keep #archive/... (and legacy #sleep/...) synchronized with the Archive tab
  useEffect(() => {
    const onHash = () => {
      const h = window.location.hash;
      if (h.startsWith('#sleep') || h.startsWith('#archive')) {
        if (h.startsWith('#sleep')) {
          window.history.replaceState(null, '', '#archive' + h.slice('#sleep'.length));
        }
        setTab('sleep');
      }
    };
    onHash();
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, [setTab]);

  useEffect(() => {
    const h = window.location.hash;
    if (tab !== 'sleep' && (h.startsWith('#sleep') || h.startsWith('#archive'))) {
      window.history.replaceState(null, '', window.location.pathname + window.location.search);
    }
  }, [tab]);

  const offline = healthChecked && health === null && !waking && tab !== 'sleep';
  const View = tab === 'chat' ? ChatScreen : tab === 'signals' ? SignalsScreen : tab === 'sleep' ? ObservatoryScreen : SessionsScreen;

  return (
    <div className="min-h-screen bg-surface">
      <Header />
      {tab !== 'sleep' && !offline && !waking ? <StatusHeader /> : null}
      <main className="mx-auto max-w-[1500px] px-4 py-4">
        {error ? (
          <div className="mb-4">
            <ErrorBanner message={error} onDismiss={clearError} />
          </div>
        ) : null}
        {waking && health === null && tab !== 'sleep' ? (
          <Empty
            title="Waking inference worker…"
            detail="The serverless worker is starting up and loading model weights. Connecting automatically."
          >
            <Button onClick={() => void bootstrap()}>Retry now</Button>
          </Empty>
        ) : offline ? (
          <Empty
            title="Connection unavailable."
            detail={health_public ? 'Try again in a moment.' : 'Start the service and reconnect.'}
            command={health_public ? undefined : 'uv run plastic serve --artifacts-root artifacts --port 13579 --device cpu'}
          >
            <Button onClick={() => void bootstrap()}>Retry</Button>
          </Empty>
        ) : (
          <div key={tab} className="tab-enter">
            <Suspense fallback={<p className="py-8 text-sm text-ink-secondary">Loading…</p>}>
              <View />
            </Suspense>
          </div>
        )}
      </main>
      {tab !== 'sleep' ? <WhyDrawer /> : null}
    </div>
  );
}
