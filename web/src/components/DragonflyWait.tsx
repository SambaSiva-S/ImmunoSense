import { useEffect, useState } from "react";
import { Dragonfly } from "./Dragonfly";

// A grey dragonfly turns behind thin colored rings, so its wings seem to change color.
// Same drawing as components/DragonflyWait.tsx in the mobile app.
// [ring color, color behind it]. The first slice has no rings and shows the true grey.
const SLICES: [string | null, string][] = [
  [null, "#f3f1ea"], ["#00b5a5", "#ffc9b8"], ["#f5a300", "#c3cbff"],
  ["#ff5a3c", "#bff0e6"], ["#3f74ff", "#ffeaa6"], ["#e24aa3", "#cdf0bf"],
];
const GAP = 2.3; // from one ring to the next, on a wheel 100 wide

const at = (r: number, deg: number) =>
  `${(r * Math.sin((deg * Math.PI) / 180)).toFixed(2)} ${(-r * Math.cos((deg * Math.PI) / 180)).toFixed(2)}`;
const arc = (r: number, i: number) => `${at(r, i * 60 - 30)}A${r} ${r} 0 0 1 ${at(r, i * 60 + 30)}`;
const slice = (i: number) => `M0 0L${arc(50, i)}Z`;
const rings = (i: number) => {
  let d = "";
  for (let r = GAP; r < 50; r += GAP) d += `M${arc(+r.toFixed(2), i)}`;
  return d;
};

const SLOW = 5000; // the server can take up to a minute to wake after a quiet spell

/** Shown while something loads. Stays hidden for the first half second, so quick loads don't flicker. */
export function DragonflyWait({ text }: { text: string }) {
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    const t = setTimeout(() => setSlow(true), SLOW);
    return () => clearTimeout(t);
  }, []);

  return (
    <div className="wait" role="status">
      <div className="wait-wheel" aria-hidden="true">
        <svg className="wait-trick" viewBox="-50 -50 100 100">
          {SLICES.map(([, back], i) => <path key={i} d={slice(i)} fill={back} />)}
        </svg>
        <svg className="wait-trick wait-turn" viewBox="-50 -50 100 100">
          <g fill="#8c8c8c">
            <path d="M2 -8C15 -32 41 -32 44 -17C45 -6 22 -1 2 -2Z" />
            <path d="M-2 -8C-15 -32 -41 -32 -44 -17C-45 -6 -22 -1 -2 -2Z" />
            <path d="M2 0C19 0 43 4 41 17C38 30 14 20 2 5Z" />
            <path d="M-2 0C-19 0 -43 4 -41 17C-38 30 -14 20 -2 5Z" />
          </g>
          <g fill="#6f6f6f">
            <path d="M-3.6 4L-1.5 41A1.5 1.5 0 0 0 1.5 41L3.6 4Z" />
            <ellipse cy="-2.5" rx="4.8" ry="9.5" />
            <circle cx="-2.4" cy="-15" r="3.8" />
            <circle cx="2.4" cy="-15" r="3.8" />
          </g>
        </svg>
        <svg className="wait-trick" viewBox="-50 -50 100 100">
          {SLICES.map(([ring], i) => ring && (
            <path key={i} d={rings(i)} fill="none" stroke={ring} strokeWidth={GAP / 2} />
          ))}
        </svg>
        <div className="wait-logo"><Dragonfly size={120} /></div>
      </div>
      {text}
      {slow && <p className="wait-slow">The first visit after a quiet spell can take up to a minute.</p>}
    </div>
  );
}
