// Links to outside tools, shown at the bottom of /btc under "Useful links".
//
// To add one, copy an entry and change its name and address. The button shows
// the name and the site's address, and opens it in a new tab. Addresses must
// start with https:// (tests/ui.test.ts checks every one).

export interface UsefulLink {
  /** What the button says. */
  name: string;
  /** Where it goes: a full https:// address. */
  href: string;
}

export const BTC_USEFUL_LINKS: UsefulLink[] = [
  {
    name: 'Bitcoin Rainbow Chart',
    href: 'https://www.blockchaincenter.net/bitcoin-rainbow-chart/',
  },
];

/** The site a link goes to, for the line under its name: 'blockchaincenter.net'. */
export function linkHost(href: string): string {
  return new URL(href).hostname.replace(/^www\./, '');
}
