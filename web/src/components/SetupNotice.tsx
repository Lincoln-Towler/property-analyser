/** Shown when the site has no database to read, as in a fresh checkout. */
export function SetupNotice({ second = 'NEXT_PUBLIC_SUPABASE_ANON_KEY' }: { second?: string }) {
  return (
    <div className="card mt-6">
      <h1 className="text-xl">Supabase isn’t set up</h1>
      <p className="mt-2 text-secondary">
        Set <code>NEXT_PUBLIC_SUPABASE_URL</code> and <code>{second}</code> (see <code>web/.env.example</code>), then reload.
      </p>
    </div>
  );
}
