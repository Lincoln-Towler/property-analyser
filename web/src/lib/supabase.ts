import { createClient } from '@supabase/supabase-js';

/** Cloudflare sits in front of Supabase, and sends one of these when it can't
 *  connect to it: refused, timed out or unreachable. */
const COULD_NOT_CONNECT = [521, 522, 523];

/** The client for all of the site's database access.
 *
 *  The library already retries a failed read up to 3 times, 1, 2 and 4 seconds
 *  apart, but only after a dropped connection, a 503 or a 520. The codes above
 *  fail straight away, and one is enough to fail a whole deploy (it happened
 *  twice on 16 Dec 2026). So hand them over as a 520. Saves are never retried. */
export function supabaseClient(url: string, key: string) {
  return createClient(url, key, {
    auth: { persistSession: false },
    global: {
      fetch: async (input, init) => {
        const res = await fetch(input, init);
        // Headers are left out: a Retry-After could make the library wait minutes
        return COULD_NOT_CONNECT.includes(res.status) ? new Response(res.body, { status: 520 }) : res;
      },
    },
  });
}
