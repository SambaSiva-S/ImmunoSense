import { useEffect, useState } from "react";
import { api } from "../lib/api";
import { signOutOthers } from "../lib/signOut";

type Device = { device: string; this_device: boolean; last_seen: string };

const RESULT = {
  now: "Every other device is signed out.",
  soon: "Other devices are being signed out. It can take up to an hour.",
  failed: "That didn't work. Please try again.",
};

/** Where this account is signed in, and a way to sign out everywhere else. */
export function SignedInDevices() {
  const [devices, setDevices] = useState<Device[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState<string | null>(null);
  const load = () => api.sessions().then((r) => setDevices(r.items)).catch(() => setDevices(null));
  useEffect(() => { load(); }, []);

  async function signOutElsewhere() {
    setBusy(true);
    setNote(null);
    setNote(RESULT[await signOutOthers().catch(() => "failed" as const)]);
    await load();
    setBusy(false);
  }

  return (
    <div style={{ marginTop: 22 }}>
      <div className="step-label" style={{ fontSize: 18 }}>Signed-in devices</div>
      {devices?.map((d, i) => (
        <div key={i} style={{ display: "flex", justifyContent: "space-between", gap: 12, padding: "12px 0", borderBottom: "1px solid var(--line)", fontSize: 14.5 }}>
          <span>{d.device}</span>
          <span style={{ color: "var(--ink-soft)", fontSize: 12.5 }}>
            {d.this_device ? "This device" : `Last used ${new Date(d.last_seen).toLocaleDateString(undefined, { month: "short", day: "numeric" })}`}
          </span>
        </div>
      ))}
      <button className="muted-link" style={{ marginTop: 12 }} disabled={busy} onClick={signOutElsewhere}>
        {busy ? "Signing out…" : "Sign out all other devices"}
      </button>
      {note && <div role="status" style={{ fontSize: 12.5, color: "var(--ink-soft)", marginTop: 8 }}>{note}</div>}
    </div>
  );
}
