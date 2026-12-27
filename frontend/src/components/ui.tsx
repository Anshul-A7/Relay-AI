"use client";
import { motion } from "motion/react";
import { useId, type ReactNode } from "react";

export function PageHead({ title, note, children }: { title: string; note?: string; children?: ReactNode }) {
  return (
    <div className="head">
      <div><h1>{title}</h1>{note && <p>{note}</p>}</div>
      {children && <div className="row">{children}</div>}
    </div>
  );
}

export function Segmented<T extends string>({ label, options, value, onChange }:
  { label: string; options: readonly T[]; value: T; onChange: (v: T) => void }) {
  const id = useId();
  return (
    <div className="segmented" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={o} type="button" aria-pressed={o === value} onClick={() => onChange(o)}>
          {o === value && <motion.i layoutId={id} transition={{ type: "spring", bounce: 0.2, duration: 0.45 }} />}
          <span>{o}</span>
        </button>
      ))}
    </div>
  );
}

export function Switch({ label, checked, onChange }: { label: ReactNode; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="switch"><span>{label}</span>
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} /></label>
  );
}

export const Wave = () => <span className="wave" aria-hidden="true"><i /><i /><i /><i /></span>;
