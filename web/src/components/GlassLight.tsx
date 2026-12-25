'use client';

// Light on the glass that follows the pointer. It tells the card under the
// pointer where the pointer is, and .card::after in glass.css does the rest.
// Nothing runs on a touch screen.

import { useEffect } from 'react';

export function GlassLight() {
  useEffect(() => {
    if (!matchMedia('(hover: hover)').matches) return;
    const move = (e: PointerEvent) => {
      const card = (e.target as Element).closest?.<HTMLElement>('.card');
      if (!card) return;
      const { left, top } = card.getBoundingClientRect();
      card.style.setProperty('--mx', `${e.clientX - left}px`);
      card.style.setProperty('--my', `${e.clientY - top}px`);
    };
    document.addEventListener('pointermove', move, { passive: true });
    return () => document.removeEventListener('pointermove', move);
  }, []);
  return null;
}
