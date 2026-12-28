import { forgetLogin, supabase } from "./supabase";

/** Tells our server to refuse a session from now on. Without this it could be used for up to an hour. */
async function endOnServer(scope: "this" | "others"): Promise<boolean> {
  const { data } = await supabase.auth.getSession();
  if (!data.session) return false;
  try {
    const res = await fetch(`${import.meta.env.VITE_API_BASE_URL}/v1/me/sessions/end`, {
      method: "POST",
      keepalive: true, // finishes even if the page closes
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${data.session.access_token}` },
      body: JSON.stringify({ scope }),
    });
    return res.ok;
  } catch {
    return false;
  }
}

/** Signs out this browser only. The phone app and other devices stay signed in. */
export async function signOut() {
  // Not waited for: the server can take a minute to wake up, and signing out must feel instant.
  const sent = endOnServer("this");
  await Promise.race([sent, new Promise((done) => setTimeout(done, 300))]);
  await forgetLogin();
}

/** Signs out every other device. "soon" means our server was not reached, so it can take up to an hour. */
export async function signOutOthers(): Promise<"now" | "soon" | "failed"> {
  const [{ error }, onServer] = await Promise.all([supabase.auth.signOut({ scope: "others" }), endOnServer("others")]);
  return onServer ? "now" : error ? "failed" : "soon";
}
