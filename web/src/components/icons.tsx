// The site's own line icons, all drawn on a 24px grid at one stroke width.

import type { ReactNode } from 'react';

export function Icon({ children, box = 24, className = '' }: { children: ReactNode; box?: number; className?: string }) {
  return (
    <svg className={`icon ${className}`} viewBox={`0 0 ${box} ${box}`} aria-hidden>
      {children}
    </svg>
  );
}

/** Points right: this opens something. */
export function Chevron() {
  return (
    <svg className="icon chev" viewBox="0 0 9 15" aria-hidden>
      <path d="M1.5 1.5l6 6-6 6" />
    </svg>
  );
}

export const CloseIcon = () => (
  <Icon box={20}>
    <path d="M4 4l12 12M16 4L4 16" />
  </Icon>
);

export const BackIcon = () => (
  <Icon box={20}>
    <path d="M12.5 3.5L6 10l6.5 6.5" />
  </Icon>
);

/** Points out: this goes to another site. */
export const OutIcon = () => (
  <Icon box={20} className="out">
    <path d="M5.5 14.5l9-9M7.5 5.5h7v7" />
  </Icon>
);

export const HomeIcon = () => (
  <Icon>
    <path d="M4.2 17.5a8.6 8.6 0 1 1 15.6 0" />
    <path d="M12 14.2l3.8-5.4" />
  </Icon>
);

export const PinIcon = () => (
  <Icon>
    <path d="M12 21s-6.6-5.7-6.6-11.2a6.6 6.6 0 0 1 13.2 0C18.6 15.3 12 21 12 21z" />
    <circle cx="12" cy="9.8" r="2.3" />
  </Icon>
);

export const WaveIcon = () => (
  <Icon>
    <path d="M2.8 17.2c3.4 0 4.2-10.4 8.4-10.4s3.8 10.4 6.6 10.4c1.6 0 2.4-1.8 3.4-4" />
  </Icon>
);

export const BitcoinIcon = () => (
  <Icon>
    <path d="M8.6 5.4v13.2M6.6 5.4h7.2a3.2 3.2 0 0 1 0 6.4H8.6h5.9a3.4 3.4 0 0 1 0 6.8H6.6M11 3v2.4M14 3v2.4M11 18.6V21M14 18.6V21" />
  </Icon>
);

export const DollarIcon = () => (
  <Icon>
    <path d="M12 3.5v17M16.4 7.6c-.9-1.2-2.4-1.8-4.3-1.8-2.5 0-4.2 1.1-4.2 3s1.6 2.6 4.2 3.1 4.4 1.3 4.4 3.3-1.9 3.2-4.4 3.2c-2 0-3.6-.7-4.6-2" />
  </Icon>
);

export const HouseIcon = () => (
  <Icon>
    <path d="M3.8 11.6 12 4.8l8.2 6.8M6.4 10v9.2h11.2V10" />
  </Icon>
);

export const HeartIcon = () => (
  <Icon>
    <path d="M12 19.5S4 15 4 9.6A4.1 4.1 0 0 1 12 8a4.1 4.1 0 0 1 8 1.6c0 5.4-8 9.9-8 9.9z" />
  </Icon>
);

export const TrendIcon = () => (
  <Icon>
    <path d="M4 16.8 9.8 11l3.6 3.6L20 8M15 8h5v5" />
  </Icon>
);
