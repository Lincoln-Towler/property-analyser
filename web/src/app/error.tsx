'use client';

// Shown when a page can't be drawn at all, which usually means the database didn't
// answer. A page that worked before keeps its last good copy instead of this.

import { useEffect } from 'react';

export default function PageError({ error, reset }: { error: Error; reset: () => void }) {
  useEffect(() => console.error(error), [error]);
  return (
    <>
      <header className="title">
        <h1>Can’t load this</h1>
        <p>The data didn’t come through. It’s usually back within a minute.</p>
      </header>
      <button type="button" className="push mx-1" onClick={reset}>
        Try again
      </button>
    </>
  );
}
