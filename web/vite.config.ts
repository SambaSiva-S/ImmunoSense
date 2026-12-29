import { defineConfig, loadEnv, type Plugin } from "vite";
import react from "@vitejs/plugin-react";

/**
 * Tells the browser which addresses this site may use. If someone ever manages to
 * slip a script into the page, it can't run, or send health data anywhere else.
 * Only in the built site: local development needs its own inline scripts.
 */
function lockDown(api: string, supabase: string): Plugin {
  const policy = [
    "default-src 'none'",
    "script-src 'self'",
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
    "font-src https://fonts.gstatic.com",
    `img-src 'self' blob: data: ${supabase}`,
    `connect-src 'self' ${api} ${supabase} ${supabase.replace(/^http/, "ws")}`,
    "base-uri 'none'",
    "form-action 'none'",
  ].join("; ");
  return {
    name: "lock-down",
    apply: "build",
    transformIndexHtml: () => [
      { tag: "meta", attrs: { "http-equiv": "Content-Security-Policy", content: policy }, injectTo: "head-prepend" },
      { tag: "meta", attrs: { name: "referrer", content: "no-referrer" }, injectTo: "head-prepend" },
    ],
  };
}

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "VITE_");
  const origin = (url?: string) => (url ? new URL(url).origin : "");
  return {
    plugins: [react(), lockDown(origin(env.VITE_API_BASE_URL), origin(env.VITE_SUPABASE_URL))],
    server: { port: 5173 },
  };
});
