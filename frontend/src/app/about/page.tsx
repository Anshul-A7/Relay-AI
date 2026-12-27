import { PageHead } from "@/components/Shell";

export default function About() {
  return (
    <>
      <PageHead title="About and limits">An interpreter for Indian Sign Language to English, built as a research project.</PageHead>
      <div className="two">
        <div className="panel">
          <h2>What it does</h2>
          <p>Tracks both hands, face and upper body from an ordinary camera, finds where a phrase starts and ends, and, once a sign model is trained and installed, writes what it recognised.</p>
          <p>You can always correct the text, type instead, or use saved phrases.</p>
        </div>
        <div className="panel">
          <h2>What it does not promise</h2>
          <p>It has not been validated by Deaf ISL signers. Phrase boundaries come from a motion rule, not a learned model.</p>
          <p>Public ISL data is small for open conversation, so sentence translation may be wrong or fluent nonsense. Check every result.</p>
          <p>Signs differ between regions. The INCLUDE vocabulary was recorded at one school in Chennai.</p>
        </div>
        <div className="panel">
          <h2>Research approach</h2>
          <p>Our own network, trained from random weights: video of each hand, the face and the body plus landmark positions, fused over time, with a sign-sequence head and an English decoder. Google MediaPipe is used only to locate landmarks.</p>
        </div>
        <div className="panel">
          <h2>Data credits</h2>
          <p>INCLUDE by Sridhar et al. (CC BY 4.0). iSign by Exploration Lab (CC BY-NC-SA 4.0, research only). Official INCLUDE split lists by AI4Bharat (MIT).</p>
        </div>
      </div>
    </>
  );
}
