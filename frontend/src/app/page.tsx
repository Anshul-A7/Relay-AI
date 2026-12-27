import { Hand } from "lucide-react";
import Link from "next/link";

export default function Home() {
  return (
    <>
      <div className="hero">
        <div>
          <h1>Sign naturally. Be heard in English.</h1>
          <p className="lead">A camera-based interpreter for Indian Sign Language. Your browser sends frames to the
            interpreter server, which watches your hands, face and upper body and returns text you can read or speak.</p>
          <div className="row">
            <Link href="/interpret/" className="btn primary"><Hand size={18} aria-hidden="true" />Start interpreting</Link>
            <Link href="/about/" className="btn">What it can and cannot do</Link>
          </div>
          <p className="note" style={{ marginTop: 22 }}>Translation needs a trained sign model. Without one, the camera,
            tracking, phrase detection, typing and speech work, and nothing is guessed. <Link href="/model/">Check this server</Link></p>
        </div>
        <div className="hands">
          <svg viewBox="0 0 360 300" role="img" aria-label="Two hands drawn as tracking points: left in indigo, right in marigold">
            {[["#93a0ff", "translate(0 0)"], ["#ffbd45", "translate(360 0) scale(-1 1)"]].map(([c, t]) => (
              <g key={c} transform={t} stroke={c} fill={c} strokeWidth="3" strokeLinecap="round">
                <path d="M96 262 62 214 36 190 22 166 14 142M96 262 66 150 58 108 54 80 52 52M96 262 94 140 94 92 95 60 96 30M96 262 120 146 128 102 133 74 138 48M96 262 142 170 154 138 164 116 172 94M66 150 94 140 120 146 142 170" fill="none" />
                {[[96,262],[62,214],[36,190],[22,166],[14,142],[66,150],[58,108],[54,80],[52,52],[94,140],[94,92],[95,60],[96,30],[120,146],[128,102],[133,74],[138,48],[142,170],[154,138],[164,116],[172,94]].map(([x, y]) => (
                  <circle key={`${x}-${y}`} cx={x} cy={y} r="5.5" stroke="none" />
                ))}
              </g>
            ))}
          </svg>
        </div>
      </div>
      <section aria-labelledby="how">
        <h2 id="how">How a sentence travels</h2>
        <ol className="flow">
          <li><h3>Capture</h3><p>Your camera sends up to 15 small frames a second. Old frames are dropped, never queued.</p></li>
          <li><h3>See</h3><p>The server crops both hands, the face and the body, and tracks their positions.</p></li>
          <li><h3>Interpret</h3><p>When you pause, our sign model reads the whole phrase and writes English.</p></li>
          <li><h3>Speak</h3><p>You check the text. Your device reads it aloud.</p></li>
        </ol>
      </section>
    </>
  );
}
