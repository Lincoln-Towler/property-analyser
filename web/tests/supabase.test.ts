// The retry is the Supabase library's own, so these run the real client against
// a fake network. They fail if an update to the library stops it working.

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { supabaseClient } from '../src/lib/supabase';

const rows = () => new Response('[{"value":1}]', { status: 200 });
const couldNotConnect = (status: number) =>
  new Response(`error code: ${status}`, { status, headers: { 'Retry-After': '120' } });
const supabase = () => supabaseClient('https://example.supabase.co', 'key');
const LONG_ENOUGH = 10_000; // the library waits 1, 2 then 4 seconds

let network: ReturnType<typeof vi.fn>;
beforeEach(() => {
  vi.useFakeTimers();
  network = vi.fn();
  vi.stubGlobal('fetch', network);
});
afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe('when Supabase can’t be reached', () => {
  it.each([521, 522, 523])('tries a read again after a %i', async (status) => {
    network.mockResolvedValueOnce(couldNotConnect(status)).mockResolvedValueOnce(rows());
    const read = supabase().from('t').select('value').then((r) => r);
    await vi.advanceTimersByTimeAsync(1000); // not the 120 seconds in Retry-After
    expect(await read).toMatchObject({ data: [{ value: 1 }], error: null });
    expect(network).toHaveBeenCalledTimes(2);
  });

  it('gives up after four tries, and keeps the real reason', async () => {
    network.mockImplementation(async () => couldNotConnect(522));
    const read = supabase().from('t').select('value').then((r) => r);
    await vi.advanceTimersByTimeAsync(LONG_ENOUGH);
    expect(await read).toMatchObject({ data: null, error: { message: 'error code: 522' } });
    expect(network).toHaveBeenCalledTimes(4);
  });

  it('never repeats a save', async () => {
    network.mockImplementation(async () => couldNotConnect(522));
    const save = supabase().from('t').upsert({ value: 1 }).then((r) => r);
    await vi.advanceTimersByTimeAsync(LONG_ENOUGH);
    expect((await save).error).not.toBeNull();
    expect(network).toHaveBeenCalledTimes(1);
  });
});

it('doesn’t retry a request Supabase refused', async () => {
  network.mockImplementation(async () => new Response('{"message":"permission denied"}', { status: 401 }));
  const read = supabase().from('t').select('value').then((r) => r);
  await vi.advanceTimersByTimeAsync(LONG_ENOUGH);
  expect(await read).toMatchObject({ data: null, error: { message: 'permission denied' } });
  expect(network).toHaveBeenCalledTimes(1);
});
