import type { NextConfig } from 'next';

const nextConfig: NextConfig = {
  // Two pages became part of others in December 2026. The browser carries the part
  // after a # across by itself, so an old /indicators#interest_rate link still
  // opens the cash rate. Not permanent, as browsers never forget one that is.
  async redirects() {
    return [
      { source: '/indicators', destination: '/', permanent: false },
      { source: '/audit', destination: '/#health', permanent: false },
    ];
  },
};

export default nextConfig;
