/** Whether a tab is the one for this page. A location's own page is under Locations.
 *
 *  When Vercel rebuilds Home it calls the page "/index", while the browser calls it
 *  "/". Both have to light the Home tab. When only the browser did, React found a
 *  highlight the server hadn't drawn, threw the whole page away and drew it again,
 *  on every visit. */
export function isCurrentTab(href: string, path: string): boolean {
  if (href === '/') return path === '/' || path === '/index';
  return path === href || path.startsWith(`${href}/`);
}
