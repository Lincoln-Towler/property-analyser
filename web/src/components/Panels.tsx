'use client';

// The glass panel that everything tappable opens. There is one <dialog> for the
// whole site, kept in the layout. A page puts <Panel id="…" title="…"> anywhere,
// and a link to #id opens it (PanelLink in ui.tsx).
//
// The address holds which panel is open. So the phone's back button closes it, a
// panel can be bookmarked, and old links such as /indicators#interest_rate still
// land in the right place. Next's router keeps its own notes in history.state and
// reloads the page if they go missing, so entries are only ever added through
// history.pushState and replaceState, which Next patches to carry them along.

import {
  Suspense,
  createContext,
  useCallback,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import { createPortal, flushSync } from 'react-dom';
import { usePathname } from 'next/navigation';
import { BackIcon, CloseIcon } from './icons';
import { dragToDismiss, isCalm } from './panel-drag';

interface View {
  id: string | null;
  /** How many panels deep: 1 for one opened from the page, 2 for one opened from that. */
  depth: number;
}

interface Host extends View {
  dialog: HTMLDialogElement | null;
  /** What each panel was showing (usePanelState), until they're all closed. */
  kept: Map<string, unknown>;
  register(id: string): () => void;
  close(): void;
}

const PanelHost = createContext<Host | null>(null);

const CLOSED: View = { id: null, depth: 0 };
const hashId = () => decodeURIComponent(location.hash.slice(1));
const pushed = (): number => (history.state as { panel?: number } | null)?.panel ?? 0;
const dropHash = () => history.replaceState({}, '', location.pathname + location.search);

/** The tile a panel can grow out of, and shrink back into: a card that's in view. */
function growsFrom(el: HTMLElement | null | undefined): HTMLElement | null {
  if (!el?.isConnected || !el.matches('.card') || isCalm() || !('startViewTransition' in document)) return null;
  const { top, bottom, width } = el.getBoundingClientRect();
  return width && bottom > 0 && top < innerHeight ? el : null;
}

export function PanelRoot({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const [view, setView] = useState<View>(CLOSED);
  const [dialog, setDialog] = useState<HTMLDialogElement | null>(null);
  const now = useRef(view);
  const ids = useRef(new Set<string>());
  /** What opened the panel at each depth, and how far each was scrolled. */
  const openers = useRef<Array<HTMLElement | null>>([]);
  const scrolled = useRef<number[]>([]);
  const [kept] = useState(() => new Map<string, unknown>());
  /** Set while we go back through our own history entries to close everything. */
  const closing = useRef(false);
  /** Set when the sheet was thrown away, so it shouldn't also shrink into its tile. */
  const thrown = useRef(false);
  /** Counts the changes, so one that finishes late can't undo the next. */
  const turn = useRef(0);

  const show = useCallback(
    (next: View, tile: HTMLElement | null) => {
      if (!dialog) return;
      const mine = ++turn.current;
      const opening = next.id !== null;
      const swap = () => {
        if (mine === turn.current) flushSync(() => setView(next));
      };
      if (opening) dialog.toggleAttribute('data-plain', !tile);
      if (!tile) {
        swap();
        return;
      }
      // The tile and the panel share a name on either side of the change, and the
      // browser draws one turning into the other.
      const [before, after] = opening ? [tile, dialog] : [dialog, tile];
      before.style.viewTransitionName = 'morph';
      const change = document.startViewTransition(() => {
        clearTimeout(late);
        before.style.viewTransitionName = '';
        swap();
        after.style.viewTransitionName = 'morph';
      });
      // It waits for the next frame to be drawn. A tap can't, so if that's slow to
      // come, go without the effect.
      const late = setTimeout(() => change.skipTransition(), 250);
      change.ready.catch(() => {});
      change.finished.finally(() => {
        after.style.viewTransitionName = '';
      });
    },
    [dialog],
  );

  const hide = useCallback(
    (plain = false) => {
      const tile = plain || thrown.current ? null : growsFrom(openers.current[1]);
      thrown.current = false;
      show(CLOSED, tile);
    },
    [show],
  );

  const close = useCallback(() => {
    // Already on its way: one press of Escape can arrive as two events.
    if (!now.current.id || closing.current) return;
    const entries = pushed();
    if (entries > 0) {
      closing.current = true;
      history.go(-entries);
    } else {
      dropHash();
      hide();
    }
  }, [hide]);

  const register = useCallback((id: string) => {
    ids.current.add(id);
    // Arrived with this panel in the address.
    if (hashId() === id && now.current.id !== id) setView({ id, depth: Math.max(1, pushed()) });
    return () => {
      ids.current.delete(id);
      if (now.current.id === id) setView(CLOSED);
    };
  }, []);

  // A link to a panel, anywhere on the page or inside another panel.
  useEffect(() => {
    if (!dialog) return;
    const click = (e: MouseEvent) => {
      if (e.defaultPrevented || e.button || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      const link = (e.target as Element).closest<HTMLAnchorElement>('a[data-panel]');
      const id = link && decodeURIComponent(link.hash.slice(1));
      if (!link || !id || !ids.current.has(id)) return;
      e.preventDefault();
      if (id === now.current.id) return;
      const under = now.current.depth;
      if (under) scrolled.current[under] = dialog.querySelector('.panel-body')?.scrollTop ?? 0;
      closing.current = false;
      openers.current[under + 1] = link;
      scrolled.current[under + 1] = 0;
      history.pushState({ panel: pushed() + 1 }, '', `#${encodeURIComponent(id)}`);
      show({ id, depth: under + 1 }, under ? null : growsFrom(link));
    };
    // The back or forward button, or close() going back through our entries.
    const pop = (e: PopStateEvent) => {
      const id = hashId();
      const known = ids.current.has(id);
      if (closing.current || !known) {
        if (closing.current && known) dropHash();
        closing.current = false;
        if (now.current.id) hide(e.hasUAVisualTransition);
      } else if (id !== now.current.id) {
        show({ id, depth: Math.max(1, pushed()) }, null);
      }
    };
    document.addEventListener('click', click);
    addEventListener('popstate', pop);
    return () => {
      document.removeEventListener('click', click);
      removeEventListener('popstate', pop);
    };
  }, [dialog, hide, show]);

  // A link inside a panel can go to another page, which leaves the panel behind.
  useEffect(() => {
    if (!hashId()) setView((v) => (v.id ? CLOSED : v));
  }, [pathname]);

  useLayoutEffect(() => {
    const before = now.current;
    now.current = view;
    if (!dialog) return;
    if (view.id) {
      if (!dialog.open) dialog.showModal();
      dialog.querySelector('.panel-body')?.scrollTo(0, scrolled.current[view.depth] ?? 0);
      // Back in the panel underneath, focus returns to the link that was followed. It
      // may be there more than once, with only one showing.
      const links = before.id && before.depth > view.depth ? dialog.querySelectorAll<HTMLElement>(`a[href="#${encodeURIComponent(before.id)}"]`) : [];
      const followed = [...links].find((link) => getComputedStyle(link).visibility === 'visible');
      const target = followed ?? dialog.querySelector<HTMLElement>('.panel-head h2');
      target?.focus({ preventScroll: true });
    } else if (dialog.open) {
      dialog.close();
      for (const slide of dialog.getAnimations()) slide.cancel();
      const opener = openers.current[1];
      openers.current = [];
      kept.clear();
      if (opener?.isConnected) opener.focus({ preventScroll: true });
    }
  }, [view, dialog, kept]);

  useEffect(() => {
    if (!dialog) return;
    const throwAway = () => {
      thrown.current = true;
      close();
    };
    // The page behind, by its position: the panel's own rounded corners count as it.
    const outside = (e: MouseEvent) => {
      const r = dialog.getBoundingClientRect();
      return e.target === dialog && (e.clientY < r.top || e.clientY > r.bottom || e.clientX < r.left || e.clientX > r.right);
    };
    let pressed = false;
    const off = new AbortController();
    const { signal } = off;
    const undrag = dragToDismiss(dialog, throwAway);
    dialog.addEventListener('pointerdown', (e) => void (pressed = outside(e)), { signal });
    dialog.addEventListener('click', (e) => void (pressed && outside(e) && close()), { signal });
    dialog.addEventListener('cancel', (e) => void (e.preventDefault(), close()), { signal });
    // A second Escape in a row closes a dialog whatever the page says. Catch up.
    dialog.addEventListener('close', () => void (now.current.id && !dialog.open && close()), { signal });
    return () => {
      undrag();
      off.abort();
    };
  }, [dialog, close]);

  const host = useMemo<Host>(() => ({ ...view, dialog, kept, register, close }), [view, dialog, kept, register, close]);

  return (
    <PanelHost.Provider value={host}>
      {children}
      <dialog ref={setDialog} className="panel" aria-labelledby="panel-title">
        <div className="grab" aria-hidden />
      </dialog>
    </PanelHost.Provider>
  );
}

/** State inside a panel that's still there on coming back to it from another panel. */
export function usePanelState<T>(name: string, initial: T): [T, (value: T) => void] {
  const kept = useContext(PanelHost)?.kept;
  const [value, setValue] = useState<T>(() => (kept?.has(name) ? (kept.get(name) as T) : initial));
  return [
    value,
    (next) => {
      kept?.set(name, next);
      setValue(next);
    },
  ];
}

/** What a link to #id opens. It can sit anywhere on the page: nothing shows until
 *  it's open, and then it fills the site's one panel. */
export function Panel({ id, title, children }: { id: string; title: ReactNode; children: ReactNode }) {
  const host = useContext(PanelHost);
  const register = host?.register;
  useEffect(() => register?.(id), [id, register]);
  if (!host?.dialog || host.id !== id) return null;
  return createPortal(
    <>
      <header className="panel-head">
        {host.depth > 1 && (
          <button type="button" className="round" aria-label="Back" onClick={() => history.back()}>
            <BackIcon />
          </button>
        )}
        <h2 id="panel-title" tabIndex={-1}>
          {title}
        </h2>
        <button type="button" className="round" aria-label="Close" onClick={host.close}>
          <CloseIcon />
        </button>
      </header>
      <div className="panel-body">
        <Suspense>{children}</Suspense>
      </div>
    </>,
    host.dialog,
  );
}
