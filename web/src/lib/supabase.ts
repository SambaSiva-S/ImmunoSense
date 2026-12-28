import { createClient, type Session } from "@supabase/supabase-js";

const url = import.meta.env.VITE_SUPABASE_URL as string;
const anonKey = import.meta.env.VITE_SUPABASE_ANON_KEY as string;

if (!url || !anonKey) {
  // Surfaced early so a missing .env.local is obvious in the console.
  console.error("Missing VITE_SUPABASE_URL or VITE_SUPABASE_ANON_KEY. Copy .env.example to .env.local.");
}

// A failed email link or Google sign-in comes back with "error" in the address.
// Read it before the client starts, then clean the address bar.
const back = new URLSearchParams(window.location.hash.slice(1) || window.location.search);
export const arrivedByLink = back.has("access_token"); // from an email link or Google
const code = back.get("error_code") ?? "";
export const emailLinkFailed = code === "otp_expired";
export const returnError = !back.has("error") ? null
  : emailLinkFailed ? "That link has expired or was already used. Send yourself a new one."
  : code === "signup_disabled" ? "New accounts are closed right now. Please use an account that already exists."
  : "Google sign-in didn't finish. Please try again.";
if (returnError) window.history.replaceState(null, "", window.location.pathname);

// Supabase's usual name for this, spelled out because it is also read below.
const storageKey = `sb-${new URL(url).hostname.split(".")[0]}-auth-token`;

export const supabase = createClient(url, anonKey, {
  auth: {
    storageKey,
    persistSession: true,
    autoRefreshToken: true,
  },
});

/** The login saved in this browser, even if it can't be renewed right now. */
export function savedSession(): Session | null {
  try {
    const session = JSON.parse(localStorage.getItem(storageKey) ?? "null");
    return session?.user && session?.refresh_token ? session : null;
  } catch {
    return null;
  }
}

/** Forgets the login in this browser. Buttons use signOut() in signOut.ts, which also tells our server. */
export async function forgetLogin() {
  const { error } = await supabase.auth.signOut({ scope: "local" });
  if (!error) return;
  // Supabase couldn't be reached and kept the login. Signing out must still work.
  localStorage.removeItem(storageKey);
  window.location.reload();
}
