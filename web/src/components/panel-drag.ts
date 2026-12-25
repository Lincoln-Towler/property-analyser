// Dragging a sheet away on a phone: from its bar, from its heading, or from its
// content once that is scrolled to the top. A centred panel on a larger screen
// stays where it is.

const GLIDE = 'cubic-bezier(0.22, 0.9, 0.26, 1)';
/** How far (px) or how fast (px a millisecond) counts as throwing it away. */
const FAR = 110;
const FAST = 0.7;

export const isPhone = () => matchMedia('(max-width: 760px)').matches;
export const isCalm = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

/** Returns a function that takes the listeners off again. */
export function dragToDismiss(sheet: HTMLElement, dismiss: () => void): () => void {
  let drag: { from: number; began: number; moved: number; touch: boolean } | null = null;

  const start = (y: number, began: number, touch: boolean) => {
    drag = { from: y, began, moved: 0, touch };
  };
  const move = (y: number) => {
    if (!drag) return;
    drag.moved = Math.max(0, y - drag.from);
    sheet.style.transform = drag.moved ? `translateY(${drag.moved}px)` : '';
  };
  const end = (time: number) => {
    if (!drag) return;
    const { moved, began } = drag;
    drag = null;
    sheet.style.transform = '';
    if (!moved) return;
    const away = moved > FAR || (moved > 24 && moved / Math.max(1, time - began) > FAST);
    // Thrown away, it stays off screen until the panel has closed, which clears this.
    const slide = sheet.animate([{ transform: `translateY(${moved}px)` }, { transform: away ? 'translateY(100%)' : 'none' }], {
      duration: isCalm() ? 0 : away ? 260 : 350,
      easing: GLIDE,
      fill: away ? 'forwards' : 'none',
    });
    if (away) slide.finished.then(dismiss, () => {});
  };

  // The bar and the heading: they don't scroll, so any drag on them is ours.
  const down = (e: PointerEvent) => {
    const on = e.target as Element;
    if (!isPhone() || !on.closest('.grab, .panel-head') || on.closest('button, a')) return;
    sheet.setPointerCapture(e.pointerId);
    start(e.clientY, e.timeStamp, false);
  };
  const pointerMove = (e: PointerEvent) => {
    if (drag && !drag.touch) move(e.clientY);
  };
  const up = (e: PointerEvent) => {
    if (drag && !drag.touch) end(e.timeStamp);
  };

  // The content: only a downward pull that starts at the very top.
  let pull: { x: number; y: number } | null = null;
  const touchStart = (e: TouchEvent) => {
    const on = e.target as Element;
    const body = on.closest('.panel-body');
    const ready = isPhone() && e.touches.length === 1 && body && body.scrollTop <= 0 && !on.closest('.plot-area');
    pull = ready ? { x: e.touches[0].clientX, y: e.touches[0].clientY } : null;
  };
  const touchMove = (e: TouchEvent) => {
    const { clientX, clientY } = e.touches[0];
    if (drag?.touch) {
      e.preventDefault();
      move(clientY);
    } else if (pull) {
      const dy = clientY - pull.y;
      const dx = Math.abs(clientX - pull.x);
      if (dy > 6 && dy > dx) {
        e.preventDefault();
        start(clientY, e.timeStamp, true);
        pull = null;
      } else if (dy < -6 || dx > 6) {
        pull = null;
      }
    }
  };
  const touchEnd = (e: TouchEvent) => {
    pull = null;
    if (drag?.touch) end(e.timeStamp);
  };

  const off = new AbortController();
  const { signal } = off;
  sheet.addEventListener('pointerdown', down, { signal });
  sheet.addEventListener('pointermove', pointerMove, { signal });
  sheet.addEventListener('pointerup', up, { signal });
  sheet.addEventListener('pointercancel', up, { signal });
  sheet.addEventListener('touchstart', touchStart, { signal, passive: true });
  sheet.addEventListener('touchmove', touchMove, { signal, passive: false });
  sheet.addEventListener('touchend', touchEnd, { signal });
  sheet.addEventListener('touchcancel', touchEnd, { signal });
  return () => off.abort();
}
