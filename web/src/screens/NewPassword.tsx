import { useState } from "react";
import { signOut, signOutOthers } from "../lib/signOut";
import { supabase } from "../lib/supabase";
import { Dragonfly } from "../components/Dragonfly";

const MIN_LENGTH = 8;

/** Shown after someone opens the reset link from their email. */
export function NewPassword({ email, onDone }: { email: string; onDone: () => void }) {
  const [password, setPassword] = useState("");
  const [repeat, setRepeat] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function save() {
    if (password.length < MIN_LENGTH) return setError(`Use at least ${MIN_LENGTH} characters.`);
    if (password !== repeat) return setError("The two passwords don't match.");
    setError(null);
    setBusy(true);
    try {
      const { error } = await supabase.auth.updateUser({ password });
      if (error) throw error;
      // Sign out other devices, in case someone else knew the old password.
      await signOutOthers().catch(() => undefined);
      onDone();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Something went wrong. Please try again.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="phone center-card">
      <div className="brand-mark"><Dragonfly /></div>
      <h1>New password</h1>
      <p className="sub" style={{ marginBottom: 24 }}>Choose a new password for {email}.</p>

      {error && <div className="err" role="alert">{error}</div>}

      <form onSubmit={(e) => { e.preventDefault(); save(); }}>
        {/* Lets password managers attach the new password to the right account. */}
        <input type="hidden" name="username" autoComplete="username" value={email} readOnly />
        <input
          className="field" type="password" placeholder="New password" aria-label="New password"
          value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="new-password"
        />
        <input
          className="field" type="password" placeholder="Repeat new password" aria-label="Repeat new password"
          value={repeat} onChange={(e) => setRepeat(e.target.value)} autoComplete="new-password"
        />
        <div className="actions" style={{ marginTop: 4 }}>
          <button className="btn-primary" type="submit" disabled={busy || !password || !repeat}>
            {busy ? "Please wait…" : "Save password"}
          </button>
        </div>
      </form>

      <p style={{ marginTop: 18 }}>
        <button className="muted-link" onClick={signOut}>Cancel</button>
      </p>
    </div>
  );
}
