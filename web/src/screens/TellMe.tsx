import { useEffect, useRef, useState } from "react";
import { DragonflyWait } from "../components/DragonflyWait";
import { api, ApiError } from "../lib/api";
import { canRecord, LONGEST, record, type Recording } from "../lib/recorder";
import type { ReportOut, SymptomLogIn, Understood } from "../lib/types";

// Say or type how today went. The AI suggests entries, the person checks them, and only
// then are they saved. The words themselves can always be saved, with or without the AI.

const LEVELS = ["None", "Mild", "Medium", "Strong", "Severe"];
const today = () => new Date().toLocaleDateString("en-CA"); // YYYY-MM-DD where the person is
const PROBLEM: Record<string, string> = {
  ai_off: "This isn't switched on yet. You can still type and save your words.",
  not_heard: "I couldn't make out the recording just now. Please try again, or type instead.",
  ai_unavailable: "I couldn't work that out just now. You can try again, or just save your words.",
};

type Step = "write" | "ask" | "hearing" | "thinking" | "check" | "saving" | "kept";

export function TellMe({ onSaved, onBack }: { onSaved: (r: ReportOut | null) => void; onBack: () => void }) {
  const [step, setStep] = useState<Step>("write");
  const [text, setText] = useState("");
  const [agreed, setAgreed] = useState<boolean | null>(null);
  const [found, setFound] = useState<Understood | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [recording, setRecording] = useState<Recording | null>(null);
  const [seconds, setSeconds] = useState(0);
  const mic = useRef<Recording | null>(null);
  const saved = useRef(new Set<string>()); // so trying again never saves the same thing twice

  useEffect(() => {
    api.me().then((m) => setAgreed(!!m.consents.ai_understanding)).catch(() => {});
  }, []);

  // The microphone never stays on after leaving this screen.
  const here = useRef(true);
  useEffect(() => {
    here.current = true;
    return () => { here.current = false; mic.current?.cancel(); };
  }, []);

  useEffect(() => {
    if (!recording) return;
    const started = Date.now();
    setSeconds(0);
    const t = setInterval(() => {
      const s = Math.floor((Date.now() - started) / 1000);
      setSeconds(s);
      if (s >= LONGEST) finishSpeaking();
    }, 250);
    return () => clearInterval(t);
  }, [recording]);

  async function startSpeaking() {
    setProblem(null);
    if (agreed === false) return setStep("ask");
    try {
      const r = await record();
      if (!here.current) return r.cancel(); // left while the browser was asking
      mic.current = r;
      setRecording(r);
    } catch {
      setProblem("I can't use the microphone. You can allow it in your browser's settings, or use the microphone on your keyboard.");
    }
  }

  async function finishSpeaking() {
    const r = mic.current;
    if (!r) return;
    mic.current = null;
    setRecording(null);
    setStep("hearing");
    try {
      const { text: heard } = await api.transcribe(await r.stop());
      if (heard) setText((t) => [t.trim(), heard].filter(Boolean).join(" ").slice(0, 2000));
      else setProblem("I didn't hear any words. Please try again, a little closer to the phone.");
    } catch (e) {
      const why = e instanceof ApiError ? e.message : "";
      if (why === "ai_consent_needed") return setStep("ask");
      setProblem(PROBLEM[why === "ai_unavailable" ? "not_heard" : why] ?? "That didn't reach us. Please try again, or type instead.");
    }
    setStep("write");
  }

  async function understand() {
    setProblem(null);
    setStep("thinking");
    try {
      setFound(await api.understand(text, today()));
      setStep("check");
    } catch (e) {
      const why = e instanceof ApiError ? e.message : "";
      if (why === "ai_consent_needed") return setStep("ask");
      setProblem(PROBLEM[why] ?? "We can't connect right now. Please try again in a moment.");
      setStep("write");
    }
  }

  async function agree() {
    setProblem(null);
    try {
      await api.setConsent("ai_understanding", true);
      setAgreed(true);
      if (text.trim()) await understand();
      else setStep("write"); // they were about to speak
    } catch {
      setProblem("We can't connect right now. Please try again in a moment.");
      setStep("write");
    }
  }

  async function save(entries: Understood | null) {
    setProblem(null);
    setStep("saving");
    const once = async (key: string, send: () => Promise<unknown>) => {
      if (saved.current.has(key)) return;
      await send();
      saved.current.add(key);
    };
    try {
      const symptoms: SymptomLogIn = {};
      for (const s of entries?.symptoms ?? [])
        if (s.day === "today" && s.level) symptoms[s.field] = (s.level - 1) * 2.5; // same scale as the check-in
      await once("words", () => api.logSymptom({ source: "text", free_text: text, ...symptoms }));
      for (const [i, m] of (entries?.meals ?? []).entries())
        if (m.day === "today") await once(`meal${i}`, () => api.logMeal({ source: "text", description: m.description }));
      for (const [i, l] of (entries?.labs ?? []).entries())
        await once(`lab${i}`, () => api.logBiomarker({ [l.test]: l.value, measured_at: l.date }));
    } catch {
      setProblem("Some of that wasn't saved. Nothing is lost, please try again.");
      setStep(entries ? "check" : "write");
      return;
    }
    // After words like these, keep the help in view. A score or "steady" would be hurtful.
    if (entries && entries.help !== "none") return setStep("kept");
    onSaved(await api.evaluate().catch(() => null));
  }

  if (step === "hearing" || step === "thinking" || step === "saving")
    return <div className="phone"><DragonflyWait key={step} text={{ hearing: "Writing down what you said…", thinking: "Working out what you mean…", saving: "Saving…" }[step]} /></div>;

  const locked = saved.current.size > 0; // part of it is saved already, so the words can't change

  return (
    <div className="phone">
      <div className="top">
        <span className="eyebrow">Just tell me</span>
        <button className="muted-link" onClick={onBack}>← back</button>
      </div>
      {problem && <div className="err" role="alert" style={{ marginTop: 16 }}>{problem}</div>}

      {step === "write" && (
        <>
          <h1>How did today go?</h1>
          <p className="sub">Say it your own way, in any language. {canRecord() ? "Speak or type." : "To speak, use the microphone on your keyboard."}</p>
          {canRecord() && !locked && (
            <button className={recording ? "mic on" : "mic"} onClick={recording ? finishSpeaking : startSpeaking}>
              <svg width="26" height="26" viewBox="0 0 24 24" aria-hidden="true">
                {recording ? <rect x="6" y="6" width="12" height="12" rx="2.5" fill="currentColor" /> : (
                  <g fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round">
                    <rect x="9" y="3" width="6" height="11" rx="3" fill="currentColor" /><path d="M5.5 11.5a6.5 6.5 0 0 0 13 0M12 18v3" />
                  </g>
                )}
              </svg>
              {recording ? <span>I'm done · {Math.floor(seconds / 60)}:{String(seconds % 60).padStart(2, "0")}</span> : text.trim() ? "Say more" : "Tap to speak"}
            </button>
          )}
          <textarea className="tell" aria-label="How did today go?" value={text} maxLength={2000} readOnly={locked || !!recording}
            placeholder="My knuckles felt like broken glass this morning, but I still made it to lunch with Ana. Had the shrimp curry…"
            onChange={(e) => setText(e.target.value)} />
          <button className="btn-primary wide" disabled={!text.trim() || locked || !!recording} onClick={() => (agreed === false ? setStep("ask") : understand())}>
            Understand this
          </button>
          <button className="skip-today" disabled={!text.trim() || !!recording} onClick={() => save(null)}>Just save my words</button>
        </>
      )}

      {step === "ask" && (
        <>
          <h1>May an AI help with this?</h1>
          <p className="sub">To hear and understand you, we send your recording and words to AI models run by DeepInfra, a US company, through Hugging Face.</p>
          <ul className="plain">
            <li>We send only what you say or write, and today's date. Not your name, email or history.</li>
            <li>We don't keep the recording. DeepInfra says it doesn't store what we send.</li>
            <li>Leave out names or anything you'd rather not share.</li>
            <li>You check everything before it is saved.</li>
            <li>You can turn this off in Settings.</li>
          </ul>
          <button className="btn-primary wide" onClick={agree}>Yes, use the AI</button>
          {text.trim() ? <button className="skip-today" onClick={() => save(null)}>No, just save my words</button>
            : <button className="skip-today" onClick={() => setStep("write")}>No, I'll type instead</button>}
        </>
      )}

      {step === "kept" && found && found.help !== "none" && (
        <>
          <Help kind={found.help} />
          <p className="sub" style={{ margin: "16px 0" }}>Your words are saved.</p>
          <button className="btn-primary wide" onClick={onBack}>Close</button>
        </>
      )}

      {step === "check" && found && (
        <Check found={found} locked={locked} onChange={setFound} onSave={() => save(found)} onEdit={() => setStep("write")} />
      )}
    </div>
  );
}

function Check({ found, locked, onChange, onSave, onEdit }: {
  found: Understood; locked: boolean; onChange: (f: Understood) => void; onSave: () => void; onEdit: () => void;
}) {
  const symptoms = found.symptoms.filter((s) => s.day === "today");
  const meals = found.meals.filter((m) => m.day === "today");
  const nothing = !symptoms.length && !meals.length && !found.labs.length;
  const otherDay = [...found.symptoms, ...found.meals].some((x) => x.day === "other");
  const noDate = found.labs.some((l) => !l.date);
  const without = <T,>(list: T[], x: T) => list.filter((y) => y !== x);

  return (
    <>
      {found.help !== "none" && <Help kind={found.help} />}
      <h1>{!nothing ? "Did I get this right?" : found.help !== "none" ? "Keep these words?" : "Nothing to track here"}</h1>
      <p className="sub">
        {nothing ? (found.help !== "none" ? "You can save them or leave them. Either is all right." : "That's fine. Your words can be kept just as they are.")
          : "Change or remove anything. Only what you leave here is saved, along with your words."}
      </p>

      <fieldset disabled={locked} className="found">
        {symptoms.map((s) => (
          <Item key={s.field} title={s.label} words={s.words} onRemove={() => onChange({ ...found, symptoms: without(found.symptoms, s) })}>
            <div className="levels" role="group" aria-label={`How strong: ${s.label}`}>
              {LEVELS.map((name, i) => (
                <button key={name} className={s.level === i + 1 ? "sel" : ""} aria-pressed={s.level === i + 1}
                  onClick={() => onChange({ ...found, symptoms: found.symptoms.map((y) => (y === s ? { ...s, level: i + 1 } : y)) })}>
                  {name}
                </button>
              ))}
            </div>
            {!s.level && <p className="need">You didn't say how strong. Tap one, or it stays only in your words.</p>}
          </Item>
        ))}
        {meals.map((m, i) => (
          <Item key={`m${i}`} title="Meal" words={m.words} onRemove={() => onChange({ ...found, meals: without(found.meals, m) })}>
            {m.description.toLowerCase() !== m.words.toLowerCase() && <p>{m.description}</p>}
            {m.blamed && <p className="need">You said this set something off.</p>}
          </Item>
        ))}
        {found.labs.map((l, i) => (
          <Item key={`l${i}`} title={`Lab result: ${l.label} ${l.value}`} words={l.words} onRemove={() => onChange({ ...found, labs: without(found.labs, l) })}>
            <label className="need">When was the test?
              <input className="field" type="date" max={today()} value={l.date ?? ""}
                onChange={(e) => onChange({ ...found, labs: found.labs.map((y) => (y === l ? { ...l, date: e.target.value || null } : y)) })} />
            </label>
          </Item>
        ))}
      </fieldset>
      {otherDay && <p className="need">You also mentioned another day. That stays in your words, and isn't counted for today.</p>}

      <button className="btn-primary wide" disabled={noDate} onClick={onSave}>{nothing ? "Save my words" : "Yes, save this"}</button>
      {!locked && <button className="skip-today" onClick={onEdit}>Change my words</button>}
    </>
  );
}

function Item({ title, words, onRemove, children }: { title: string; words: string; onRemove: () => void; children: React.ReactNode }) {
  return (
    <div className="item">
      <div className="item-top"><b>{title}</b><button className="muted-link" aria-label={`Remove ${title}`} onClick={onRemove}>Remove</button></div>
      <p className="quote">“{words}”</p>
      {children}
    </div>
  );
}

function Help({ kind }: { kind: "urgent" | "self_harm" }) {
  return (
    <div className="help" role="alert">
      {kind === "urgent" ? (
        <><b>This could need care right now</b><p>If it is happening now, call your local emergency number. Please don't wait for this app.</p></>
      ) : (
        <><b>I'm really glad you said this</b><p>You don't have to carry it alone. If you might act on these thoughts, call your local emergency number now. In the US you can call or text 988 at any time. Elsewhere, <a href="https://findahelpline.com" target="_blank" rel="noreferrer">find a helpline near you</a>. Someone you trust can stay with you too.</p></>
      )}
    </div>
  );
}
