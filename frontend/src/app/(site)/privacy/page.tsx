import { PageHead } from "@/components/ui";

const ROWS = [
  ["Camera", "Sent to the Relay server while you sign.", "Held in memory for that sentence only."],
  ["Teaching clips", "Sent only when you press Save.", "Kept until you delete them."],
  ["Speech", "Handled by your browser’s speech service.", "Relay doesn’t store audio."],
  ["Settings and history", "Stay in this browser.", "History only if you switch it on."],
];

export default function Privacy() {
  return (
    <div className="narrow">
      <PageHead title="Privacy" note="Where your data goes." />
      {ROWS.map(([name, where, kept]) => (
        <section className="group" key={name}><h2>{name}</h2><div style={{ gap: 4 }}><p>{where}</p><p className="muted">{kept}</p></div></section>
      ))}
    </div>
  );
}
