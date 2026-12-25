'use client';

// The four tabs: across the top on a computer, a bar at the thumb on a phone.
// The highlight sits inside the current tab, so it's right before any script
// runs. When the page changes, it slides over from where it was.

import { useLayoutEffect, useRef, type ReactNode } from 'react';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { isCurrentTab } from '@/lib/tabs';
import { BitcoinIcon, HomeIcon, PinIcon, WaveIcon } from './icons';
import { isCalm } from './panel-drag';

const TABS: Array<{ href: string; label: string; icon: ReactNode }> = [
  { href: '/', label: 'Home', icon: <HomeIcon /> },
  { href: '/locations', label: 'Locations', icon: <PinIcon /> },
  { href: '/cycle', label: 'Cycle', icon: <WaveIcon /> },
  { href: '/btc', label: 'Bitcoin', icon: <BitcoinIcon /> },
];

export function TabBar() {
  const pathname = usePathname();
  const pill = useRef<HTMLSpanElement>(null);
  const before = useRef<DOMRect | null>(null);

  useLayoutEffect(() => {
    const was = before.current;
    const is = pill.current?.getBoundingClientRect() ?? null;
    before.current = is;
    if (!pill.current || !was || !is || was.left === is.left || isCalm()) return;
    pill.current.animate([{ left: `${was.left - is.left}px`, right: `${is.right - was.right}px` }, { left: '0px', right: '0px' }], {
      duration: 460,
      easing: 'cubic-bezier(0.22, 0.9, 0.26, 1)',
    });
  }, [pathname]);

  return (
    <nav className="tabs floating" aria-label="Main">
      {TABS.map((tab) => {
        const on = isCurrentTab(tab.href, pathname);
        return (
          <Link key={tab.href} href={tab.href} aria-current={on ? 'page' : undefined}>
            {on && <span ref={pill} className="pill" />}
            {tab.icon}
            {tab.label}
          </Link>
        );
      })}
    </nav>
  );
}
