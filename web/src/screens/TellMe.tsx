import { useEffect, useRef, useState } from "react";
import { DragonflyWait } from "../components/DragonflyWait";
import { api, ApiError } from "../lib/api";
import type { ReportOut, SymptomLogIn, Understood } from "../lib/types";

// Say or type how today went. The AI suggests entries, the person checks them, and only
// then are they saved. The words themselves can always be saved, with or without the AI.

const LEVELS = ["None", "Mild", "Medium", "Strong", "Severe"];
const today = () => new Date().toLocaleDateString("en-CA"); // YYYY-MM-DD where the person is
const PROBLEM: Record<string, string> = {
  ai_off: "Understanding your words isn't switched on yet. You can still save them.",
  ai_unavailable: "I couldn't work that out just now. You can try again, or just save your words.",
};

type Step = "write" | "ask" | "thinking" | "check" | "saving" | "kept";

export function TellMe({ onSaved, onBack }: { onSaved: (r: ReportOut | null) => void; onBack: () => void }) {
  const [step, setStep] = useState<Step>("write");
  const [text, setText] = useState("");
  const [agreed, setAgreed] = useState<boolean | null>(null);
  const [found, setFound] = useState<Understood | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const saved = useRef(new Set<string>()); // so trying again never saves the same thing twice

  useEffect(() => {
    api.me().then((m) => setAgreed(!!m.consents.ai_understanding)).catch(() => {});
  }, []);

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
      await understand();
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

  if (step === "thinking" || step === "saving")
    return <div className="phone"><DragonflyWait text={step === "thinking" ? "Working out what you mean…" : "Saving…"} /></div>;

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
          <p className="sub">Say it your own way. To speak, tap the microphone on your keyboard.</p>
          <textarea className="tell" aria-label="How did today go?" value={text} maxLength={2000} autoFocus readOnly={locked}
            placeholder="My knuckles felt like broken glass this morning, but I still made it to lunch with Ana. Had the shrimp curry…"
            onChange={(e) => setText(e.target.value)} />
          <button className="btn-primary wide" disabled={!text.trim() || locked} onClick={() => (agreed === false ? setStep("ask") : understand())}>
            Understand this
          </button>
          <button className="skip-today" disabled={!text.trim()} onClick={() => save(null)}>Just save my words</button>
        </>
      )}

      {step === "ask" && (
        <>
          <h1>May an AI read this?</h1>
          <p className="sub">To understand what you mean, we send your words to Claude, an AI service made by Anthropic.</p>
          <ul className="plain">
            <li>We send only what you wrote and today's date. Not your name, email or history.</li>
            <li>Leave out names or anything you'd rather not share.</li>
            <li>You check everything before it is saved.</li>
            <li>You can turn this off in Settings.</li>
          </ul>
          <button className="btn-primary wide" onClick={agree}>Yes, use the AI</button>
          <button className="skip-today" onClick={() => save(null)}>No, just save my words</button>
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
