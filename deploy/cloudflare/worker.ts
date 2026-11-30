/**
 * Cloudflare Worker for plastic.dtmont.com.
 *
 * Serves the static React SPA from env.ASSETS and reverse-proxies /api/* to env.API_ORIGIN
 * (Google Cloud Run L4 GPU or repaired HF Space), keeping browser calls same-origin with
 * cold-start-friendly retries and X-Plastic-Sandbox header passthrough.
 */

export interface Env {
  ASSETS: { fetch(request: Request): Promise<Response> };
  API_ORIGIN: string;
}

const HOP_BY_HOP = new Set([
  'connection',
  'keep-alive',
  'proxy-authenticate',
  'proxy-authorization',
  'te',
  'trailer',
  'transfer-encoding',
  'upgrade',
  'host',
]);

const UPSTREAM_TIMEOUT_MS = 45_000;
const RETRYABLE_STATUSES = new Set([502, 503, 504]);

function forwardHeaders(src: Headers): Headers {
  const dst = new Headers();
  src.forEach((value, key) => {
    if (!HOP_BY_HOP.has(key.toLowerCase())) {
      dst.set(key, value);
    }
  });
  return dst;
}

async function fetchWithTimeout(url: string, init: RequestInit, timeoutMs: number): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    if (!url.pathname.startsWith('/api/')) {
      return env.ASSETS.fetch(request);
    }

    const origin = (env.API_ORIGIN || '').replace(/\/+$/, '');
    if (!origin) {
      return new Response(JSON.stringify({ detail: 'API_ORIGIN is not configured.' }), {
        status: 503,
        headers: {
          'Content-Type': 'application/json',
          'Cache-Control': 'no-store',
          'X-Plastic-Cold-Start': '1',
        },
      });
    }

    const targetUrl = `${origin}${url.pathname}${url.search}`;
    const isIdempotent = request.method === 'GET' || request.method === 'HEAD';
    const reqHeaders = forwardHeaders(request.headers);
    const body = isIdempotent ? undefined : await request.arrayBuffer();

    const makeInit = (): RequestInit => ({
      method: request.method,
      headers: reqHeaders,
      body,
      redirect: 'manual',
    });

    let upstream: Response | null = null;
    let lastError: unknown = null;
    const attempts = isIdempotent ? 2 : 1;

    for (let attempt = 0; attempt < attempts; attempt += 1) {
      try {
        upstream = await fetchWithTimeout(targetUrl, makeInit(), UPSTREAM_TIMEOUT_MS);
        if (!isIdempotent || !RETRYABLE_STATUSES.has(upstream.status) || attempt === attempts - 1) {
          break;
        }
        await new Promise((r) => setTimeout(r, 1500));
      } catch (err) {
        lastError = err;
        if (attempt < attempts - 1) {
          await new Promise((r) => setTimeout(r, 1500));
        }
      }
    }

    if (!upstream) {
      const msg = lastError instanceof Error && lastError.name === 'AbortError'
        ? 'Inference worker is waking up. Retry shortly.'
        : 'Inference worker is temporarily unreachable.';
      return new Response(JSON.stringify({ detail: msg }), {
        status: 503,
        headers: {
          'Content-Type': 'application/json',
          'Cache-Control': 'no-store',
          'X-Plastic-Cold-Start': '1',
          'X-Plastic-Proxy': 'cloudflare',
        },
      });
    }

    const resHeaders = forwardHeaders(upstream.headers);
    resHeaders.set('Cache-Control', 'no-store');
    resHeaders.set('X-Plastic-Proxy', 'cloudflare');
    if (RETRYABLE_STATUSES.has(upstream.status)) {
      resHeaders.set('X-Plastic-Cold-Start', '1');
    }

    return new Response(upstream.body, {
      status: upstream.status,
      statusText: upstream.statusText,
      headers: resHeaders,
    });
  },
};
