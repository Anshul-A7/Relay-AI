"use client";
/** Two hands drawn as 21 tracking points each, easing between poses. Decorative: these are not ISL signs. */
import { useGSAP } from "@gsap/react";
import { gsap } from "gsap";
import { useRef } from "react";

gsap.registerPlugin(useGSAP);

type Pose = { t: number; i: number; m: number; r: number; p: number; spread: number; tilt: number; lift: number };
export const POSES: Pose[] = [
  { t: 0, i: 0, m: 0, r: 0, p: 0, spread: 1, tilt: 0, lift: 0 },
  { t: 0.9, i: 0, m: 0, r: 1, p: 1, spread: 1.5, tilt: 12, lift: -14 },
  { t: 0, i: 1, m: 1, r: 1, p: 0, spread: 1.3, tilt: -10, lift: 6 },
  { t: 0.7, i: 0, m: 1, r: 1, p: 1, spread: 0.8, tilt: 18, lift: -22 },
  { t: 0.5, i: 0.55, m: 0.1, r: 0, p: 0, spread: 1.1, tilt: -6, lift: 0 },
];
const FINGERS = [ // base angle, knuckle distance, segment lengths
  { key: "i", angle: -0.27, palm: 88, len: [42, 30, 25] }, { key: "m", angle: -0.04, palm: 90, len: [47, 34, 27] },
  { key: "r", angle: 0.19, palm: 84, len: [43, 31, 26] }, { key: "p", angle: 0.42, palm: 76, len: [33, 25, 22] },
] as const;
export const EDGES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]] as const;

export function points(pose: Pose): [number, number][] {
  const at = (x: number, y: number, a: number, d: number): [number, number] => [x + Math.sin(a) * d, y - Math.cos(a) * d];
  const out: [number, number][] = [[0, 0]];
  let [x, y] = [0, 0];
  [34, 36, 32, 27].forEach((length, k) => {
    [x, y] = at(x, y, -0.95 + pose.t * k * 0.55, length);
    out.push([x, y]);
  });
  for (const f of FINGERS) {
    const angle = f.angle * pose.spread;
    let [fx, fy] = at(0, 0, angle, f.palm);
    out.push([fx, fy]);
    f.len.forEach((length, k) => { // curling foreshortens, then folds back
      [fx, fy] = at(fx, fy, angle, length * Math.cos(pose[f.key] * (0.9 + k * 0.75)));
      out.push([fx, fy]);
    });
  }
  return out;
}

const path = (p: [number, number][]) => EDGES.map(([a, b]) => `M${p[a]![0].toFixed(1)} ${p[a]![1].toFixed(1)}L${p[b]![0].toFixed(1)} ${p[b]![1].toFixed(1)}`).join("");

function Hand({ side, colour }: { side: "left" | "right"; colour: string }) {
  const p = points(POSES[0]!);
  return (
    <g data-hand={side} transform={side === "left" ? "translate(170 340) scale(1.3)" : "translate(470 340) scale(-1.3 1.3)"}>
      <g className="pose">
        <path d={path(p)} fill="none" stroke={colour} strokeWidth="2.5" strokeLinecap="round" opacity="0.55" />
        {p.map(([x, y], i) => <circle key={i} cx={x} cy={y} r={i % 4 === 0 ? 7 : 5} fill={colour} />)}
      </g>
    </g>
  );
}

export default function LivingHands({ onPose }: { onPose?: (index: number) => void }) {
  const root = useRef<SVGSVGElement>(null);
  useGSAP(() => {
    const media = gsap.matchMedia();
    media.add("(prefers-reduced-motion: no-preference)", () => {
      (["left", "right"] as const).forEach((side, n) => {
        const group = root.current!.querySelector(`[data-hand="${side}"] .pose`)!;
        const line = group.querySelector("path")!;
        const dots = group.querySelectorAll("circle");
        const state: Pose = { ...POSES[n]! };
        const render = () => {
          const p = points(state);
          line.setAttribute("d", path(p));
          dots.forEach((dot, i) => { dot.setAttribute("cx", String(p[i]![0])); dot.setAttribute("cy", String(p[i]![1])); });
          group.setAttribute("transform", `translate(0 ${state.lift}) rotate(${state.tilt})`);
        };
        const timeline = gsap.timeline({ repeat: -1, delay: n * 0.18 });
        POSES.forEach((_, i) => {
          const next = (i + 1 + n) % POSES.length;
          timeline.to(state, { ...POSES[next], duration: 1.1, ease: "back.inOut(1.3)", onUpdate: render,
            onStart: () => { if (n === 0) onPose?.((i + 1) % POSES.length); } }, "+=1");
        });
        render();
      });
      gsap.from(root.current!.querySelectorAll("circle"), { scale: 0, transformOrigin: "50% 50%", duration: 0.7, ease: "back.out(3)", stagger: { each: 0.018, from: "random" } });
    });
  }, { scope: root });
  return (
    <svg ref={root} viewBox="0 30 640 330" aria-hidden="true">
      <Hand side="left" colour="var(--left)" />
      <Hand side="right" colour="var(--right)" />
    </svg>
  );
}
