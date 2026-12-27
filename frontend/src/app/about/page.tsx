import { PageHead } from "@/components/ui";

export default function About() {
  return (
    <div className="prose">
      <PageHead title="About Relay" />
      <p>Relay reads Indian Sign Language from your camera and turns it into English you can read or play aloud.</p>
      <h2>Today</h2>
      <p>It tracks your hands, face and upper body and notices when a sentence ends. Translation starts once a sign model is trained and added.</p>
      <h2>Be careful</h2>
      <p>Results can be wrong, so check them. Deaf signers have not yet reviewed Relay. Signs also differ between regions.</p>
      <h2>Credits</h2>
      <p>Landmarks by Google MediaPipe. Data by INCLUDE (CC BY 4.0) and iSign (CC BY-NC-SA 4.0, research only). Some interface effects from React Bits.</p>
    </div>
  );
}
