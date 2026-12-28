import { useState } from "react";
import { emailLinkFailed, returnError, supabase } from "../lib/supabase";
import { Dragonfly } from "../components/Dragonfly";

type Mode = "signin" | "signup" | "forgot";

export function Auth() {
  const [mode, setMode] = useState<Mode>(emailLinkFailed ? "forgot" : "signin");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(returnError);
  const [busy, setBusy] = useState(false);
  const [info, setInfo] = useState<string | null>(null);

  function switchTo(next: Mode) {
    setMode(next);
    setError(null);
    setInfo(null);
  }

  async function google() {
    setError(null);
    setInfo(null);
    setBusy(true);
    // Creates the account on first use. The browser leaves this page and comes back signed in.
    const { error } = await supabase.auth.signInWithOAuth({
      provider: "google",
      options: { redirectTo: window.location.origin, queryParams: { prompt: "select_account" } },
    });
    if (error) {
      setError("Google sign-in didn't start. Please try again.");
      setBusy(false);
    }
  }

  async function submit() {
    setError(null);
    setInfo(null);
    setBusy(true);
    try {
      if (mode === "forgot") {
        const { error } = await supabase.auth.resetPasswordForEmail(email, {
          redirectTo: window.location.origin,
        });
        if (error) {
          throw new Error(error.status === 429
            ? "Too many emails were requested. Please wait a while and try again."
            : "We couldn't send the email right now. Please try again later.");
        }
        // Same words whether or not the account exists, so this can't be used to look people up.
        setInfo("If there's an account for that email, a reset link is on its way. Check your spam folder too.");
      } else if (mode === "signin") {
        const { error } = await supabase.auth.signInWithPassword({ email, password });
        if (error) throw error;
        // onAuthStateChange in App will swap the screen.
      } else {
        const { error } = await supabase.auth.signUp({ email, password });
        if (error) throw error;
        setInfo("Account created. If email confirmation is on, check your inbox — otherwise you can sign in now.");
        setMode("signin");
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Something went wrong.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="phone center-card">
      <div className="brand-mark"><Dragonfly /></div>
      <h1>ImmunoSense</h1>
      <p className="sub" style={{ marginBottom: 24 }}>
        {mode === "forgot"
          ? "Enter your email and we'll send you a link to choose a new password."
          : "Your calm companion for tracking how you feel."}
      </p>

      {error && <div className="err">{error}</div>}
      {info && <div className="err" style={{ background: "var(--sage-wash)", borderColor: "#e2e6da", color: "var(--sage-deep)" }}>{info}</div>}

      {mode !== "forgot" && (
        <>
          <button className="btn-google" onClick={google} disabled={busy}>Continue with Google</button>
          <div className="or">or use email</div>
        </>
      )}

      <input
        className="field"
        type="email"
        placeholder="you@example.com"
        value={email}
        onChange={(e) => setEmail(e.target.value)}
        autoComplete="email"
        onKeyDown={(e) => e.key === "Enter" && mode === "forgot" && email && !busy && submit()}
      />
      {mode !== "forgot" && <input
        className="field"
        type="password"
        placeholder="Password"
        value={password}
        onChange={(e) => setPassword(e.target.value)}
        autoComplete={mode === "signin" ? "current-password" : "new-password"}
        onKeyDown={(e) => e.key === "Enter" && submit()}
      />}

      <div className="actions" style={{ marginTop: 4 }}>
        <button className="btn-primary" onClick={submit} disabled={busy || !email || (mode !== "forgot" && !password)}>
          {busy ? "Please wait…" : mode === "signin" ? "Sign in" : mode === "signup" ? "Create account" : "Send reset link"}
        </button>
      </div>

      {mode === "signin" && (
        <p style={{ marginTop: 16 }}>
          <button className="muted-link" onClick={() => switchTo("forgot")}>Forgot password?</button>
        </p>
      )}

      <p style={{ marginTop: 18, fontSize: 13.5, color: "var(--ink-soft)" }}>
        {mode === "signin" ? "New here? " : mode === "signup" ? "Already have an account? " : "Remembered it? "}
        <button className="muted-link" onClick={() => switchTo(mode === "signin" ? "signup" : "signin")}>
          {mode === "signin" ? "Create an account" : "Sign in"}
        </button>
      </p>
    </div>
  );
}
