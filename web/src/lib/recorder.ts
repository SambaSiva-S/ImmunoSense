// Records a short message with the browser's microphone. Nothing is stored on the device.

export const LONGEST = 120; // seconds

const KINDS = ["audio/webm;codecs=opus", "audio/mp4", "audio/ogg;codecs=opus"];

export const canRecord = () => typeof MediaRecorder !== "undefined" && !!navigator.mediaDevices?.getUserMedia;

export interface Recording {
  /** Stops and returns the sound. */
  stop: () => Promise<Blob>;
  /** Stops and throws it away. */
  cancel: () => void;
}

export async function record(): Promise<Recording> {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
  const release = () => stream.getTracks().forEach((t) => t.stop()); // turns the microphone light off
  try {
    const mimeType = KINDS.find((k) => MediaRecorder.isTypeSupported(k));
    const recorder = new MediaRecorder(stream, { mimeType, audioBitsPerSecond: 32_000 });
    const parts: Blob[] = [];
    recorder.ondataavailable = (e) => { if (e.data.size) parts.push(e.data); };
    const done = new Promise<Blob>((resolve) => {
      recorder.onstop = () => { release(); resolve(new Blob(parts, { type: recorder.mimeType || mimeType })); };
    });
    recorder.start();
    const end = () => { if (recorder.state !== "inactive") recorder.stop(); };
    return { stop: () => { end(); return done; }, cancel: end };
  } catch (e) {
    release();
    throw e;
  }
}
