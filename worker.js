// Web Worker: carga Whisper (transformers.js) y transcribe el audio sin congelar la página.
import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.1";

env.allowLocalModels = false;

let transcriber = null;
let loadedKey = null;

async function getTranscriber(model, device) {
  const key = `${model}|${device}`;
  if (transcriber && loadedKey === key) return transcriber;
  if (transcriber) { try { await transcriber.dispose(); } catch {} }

  const dtype = device === "webgpu"
    ? { encoder_model: "fp32", decoder_model_merged: "q4" }
    : "q8";

  transcriber = await pipeline("automatic-speech-recognition", model, {
    device,
    dtype,
    progress_callback: (p) => {
      if (p.status === "progress") {
        self.postMessage({ type: "download", file: p.file, progress: p.progress, loaded: p.loaded, total: p.total });
      }
    },
  });
  loadedKey = key;
  return transcriber;
}

const SR = 16000;
const BLOCK_SECONDS = 120; // se procesa por bloques para mostrar progreso y texto parcial

self.onmessage = async (e) => {
  const { audio, model, language, task } = e.data;
  let device = e.data.device;

  try {
    self.postMessage({ type: "status", text: "Cargando modelo (la primera vez se descarga y queda en caché)…" });
    let t;
    try {
      t = await getTranscriber(model, device);
    } catch (err) {
      if (device === "webgpu") {
        self.postMessage({ type: "status", text: "WebGPU no disponible, usando CPU (WASM)…" });
        device = "wasm";
        t = await getTranscriber(model, device);
      } else throw err;
    }
    self.postMessage({ type: "device", device });

    const total = audio.length;
    const blockSize = BLOCK_SECONDS * SR;
    const blocks = Math.max(1, Math.ceil(total / blockSize));
    const segments = [];

    for (let i = 0; i < blocks; i++) {
      const start = i * blockSize;
      const slice = audio.subarray(start, Math.min(total, start + blockSize));
      if (slice.length < SR * 0.3) break; // ignora restos de menos de 0.3 s
      self.postMessage({ type: "status", text: `Transcribiendo bloque ${i + 1} de ${blocks}…` });

      const out = await t(slice, {
        language: language || null,
        task: task || "transcribe",
        chunk_length_s: 30,
        stride_length_s: 5,
        return_timestamps: true,
      });

      const offset = start / SR;
      const chunks = out.chunks?.length ? out.chunks : [{ text: out.text, timestamp: [0, slice.length / SR] }];
      const blockEnd = slice.length / SR;
      const newSegs = chunks
        .filter((c) => c.text && c.text.trim())
        .map((c) => ({
          start: offset + (c.timestamp?.[0] ?? 0),
          end: offset + (c.timestamp?.[1] ?? blockEnd),
          text: c.text.trim(),
        }));
      segments.push(...newSegs);
      self.postMessage({ type: "partial", segments: newSegs, progress: (i + 1) / blocks });
    }

    self.postMessage({ type: "done", segments });
  } catch (err) {
    self.postMessage({ type: "error", message: err?.message || String(err) });
  }
};
