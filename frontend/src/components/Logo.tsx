import Link from "next/link";

/** Relay mark: something handed from one side to the other. */
export default function Logo({ href = "/", text = true }: { href?: string; text?: boolean }) {
  return (
    <Link href={href} className="brand" aria-label="Relay home">
      <svg width="28" height="28" viewBox="0 0 28 28" aria-hidden="true" fill="none" strokeLinecap="round" strokeWidth="3">
        <path d="M5 17C5 8 14 4 20 9" stroke="var(--left)" />
        <path d="M23 11c0 9-9 13-15 8" stroke="var(--right)" />
        <circle cx="14" cy="14" r="3.2" fill="var(--ink)" />
      </svg>
      {text && <span>Relay</span>}
    </Link>
  );
}
