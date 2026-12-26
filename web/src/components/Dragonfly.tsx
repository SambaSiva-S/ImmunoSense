/** The ImmunoSense logo. Same drawing as components/Dragonfly.tsx in the mobile app. */
export function Dragonfly({ size = 64 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 48 48" aria-hidden="true">
      <defs>
        <linearGradient id="wing" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#14b8a6" />
          <stop offset="0.55" stopColor="#6faa7e" />
          <stop offset="1" stopColor="#e0a83e" />
        </linearGradient>
      </defs>
      <g stroke="#16211f">
        <line x1="24" y1="9" x2="24" y2="39" strokeWidth="1.6" strokeLinecap="round" />
        <line x1="21.5" y1="30" x2="26.5" y2="30" opacity="0.5" />
        <line x1="21.8" y1="34" x2="26.2" y2="34" opacity="0.5" />
      </g>
      <circle cx="24" cy="9.5" r="2.4" fill="#16211f" />
      <g fill="url(#wing)">
        <path d="M24 16 C16 8, 4 8, 3 15 C2.5 20, 14 20, 24 18 Z" opacity="0.85" />
        <path d="M24 16 C32 8, 44 8, 45 15 C45.5 20, 34 20, 24 18 Z" opacity="0.85" />
        <path d="M24 19 C17 15, 8 17, 7 23 C6.5 27, 16 25, 24 21 Z" opacity="0.6" />
        <path d="M24 19 C31 15, 40 17, 41 23 C41.5 27, 32 25, 24 21 Z" opacity="0.6" />
      </g>
    </svg>
  );
}
