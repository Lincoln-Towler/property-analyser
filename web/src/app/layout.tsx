import type { Metadata, Viewport } from 'next';
import Link from 'next/link';
import { DataHealth } from '@/components/DataHealth';
import { GlassLight } from '@/components/GlassLight';
import { PanelRoot } from '@/components/Panels';
import { TabBar } from '@/components/TabBar';
import './globals.css';

export const metadata: Metadata = {
  title: { default: 'Property Analyser', template: '%s · Property Analyser' },
  description: 'Australian property market conditions, scored.',
};

export const viewport: Viewport = {
  themeColor: '#2e3239',
  // Lets the page run under the phone's notch and home bar. The styles leave room for both.
  viewportFit: 'cover',
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <div className="sky" aria-hidden />
        <PanelRoot>
          <header className="top">
            <Link href="/" className="brand">
              Property Analyser
            </Link>
            <TabBar />
            <DataHealth />
          </header>
          <main className="wrap">{children}</main>
        </PanelRoot>
        <GlassLight />
      </body>
    </html>
  );
}
