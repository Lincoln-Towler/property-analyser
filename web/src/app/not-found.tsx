import Link from 'next/link';
import { PageTitle } from '@/components/ui';

export default function NotFound() {
  return (
    <>
      <PageTitle title="Nothing here">That page doesn’t exist, or it has moved.</PageTitle>
      <Link href="/" className="push mx-1">
        Go to Home
      </Link>
    </>
  );
}
