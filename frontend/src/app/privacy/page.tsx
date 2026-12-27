import Link from "next/link";

import { PageHead } from "@/components/Shell";

export default function Privacy() {
  return (
    <>
      <PageHead title="Privacy">What leaves your device, and what is kept.</PageHead>
      <div className="panel scroll">
        <table className="table">
          <thead><tr><th>Data</th><th>Where it goes</th><th>Kept</th></tr></thead>
          <tbody>
            <tr><td>Camera frames while interpreting</td><td>To the interpreter server, over HTTPS when deployed</td><td>In memory only, for the current phrase</td></tr>
            <tr><td>Clips on the <Link href="/record/">Record</Link> page</td><td>To the interpreter server, only when you press Save</td><td>Until you delete them</td></tr>
            <tr><td>Speech on the Listen page</td><td>Your browser&apos;s speech service, which may be remote</td><td>Not stored by this website</td></tr>
            <tr><td>Settings, phrases, history, access code</td><td>Stay in this browser</td><td>History only if you turn it on</td></tr>
          </tbody>
        </table>
      </div>
      <p style={{ marginTop: 16 }}>Do not record children. Ask before pointing the camera at another person.</p>
    </>
  );
}
