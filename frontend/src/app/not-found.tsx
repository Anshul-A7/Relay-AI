import Link from "next/link";

export default function NotFound() {
  return <div className="empty"><h1>Nothing here.</h1><Link href="/" className="btn">Back to Relay</Link></div>;
}
