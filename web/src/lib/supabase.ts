import { createClient } from "@supabase/supabase-js";

const url = import.meta.env.VITE_SUPABASE_URL as string;
const anonKey = import.meta.env.VITE_SUPABASE_ANON_KEY as string;

if (!url || !anonKey) {
  // Surfaced early so a missing .env.local is obvious in the console.
  console.error("Missing VITE_SUPABASE_URL or VITE_SUPABASE_ANON_KEY. Copy .env.example to .env.local.");
}

// An email link that has expired or was already used comes back with
// "#error=...". Read it before the client starts, then clean the address bar.
const hash = new URLSearchParams(window.location.hash.slice(1));
export const emailLinkFailed = hash.has("error");
if (emailLinkFailed) window.history.replaceState(null, "", window.location.pathname);

export const supabase = createClient(url, anonKey, {
  auth: {
    persistSession: true,
    autoRefreshToken: true,
  },
});
