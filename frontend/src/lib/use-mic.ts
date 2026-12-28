"use client";
/** Live microphone level and waveform. Audio is analysed in the page and never recorded or sent. */
import { useCallback, useEffect, useRef, useState } from "react";

export type MicState = "off" | "asking" | "on" | "blocked" | "missing";

export function useMic() {
  const [status, setStatus] = useState<MicState>("off");
  const [level, setLevel] = useState(0);
  const [label, setLabel] = useState("");
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const run = useRef({ id: 0, stream: null as MediaStream | null, context: null as AudioContext | null, raf: 0 });

  const stop = useCallback(() => {
    const r = run.current;
    r.id++;
    cancelAnimationFrame(r.raf);
    r.stream?.getTracks().forEach((t) => t.stop());
    void r.context?.close();
    r.stream = null;
    r.context = null;
    setStatus("off");
    setLevel(0);
    const canvas = canvasRef.current;
    canvas?.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
  }, []);

  const start = useCallback(async (deviceId = "") => {
    stop();
    const id = run.current.id;
    setStatus("asking");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: deviceId ? { deviceId: { exact: deviceId } } : true });
      if (run.current.id !== id) return stream.getTracks().forEach((t) => t.stop());
      const context = new AudioContext();
      const analyser = context.createAnalyser();
      analyser.fftSize = 1024;
      context.createMediaStreamSource(stream).connect(analyser);
      void context.resume();
      Object.assign(run.current, { stream, context });
      setLabel(stream.getAudioTracks()[0]?.label || "Microphone");
      setStatus("on");
      void navigator.mediaDevices.enumerateDevices().then((d) => setDevices(d.filter((x) => x.kind === "audioinput" && x.deviceId)));
      const samples = new Uint8Array(analyser.fftSize);
      const history: number[] = new Array(72).fill(0);
      let tick = 0;
      const draw = () => {
        analyser.getByteTimeDomainData(samples);
        let sum = 0;
        for (const v of samples) sum += ((v - 128) / 128) ** 2;
        const now = Math.min(1, Math.sqrt(sum / samples.length) * 5);
        if (++tick % 3 === 0) { history.push(now); history.shift(); setLevel(now); }
        const canvas = canvasRef.current;
        const g = canvas?.getContext("2d");
        if (canvas && g) {
          g.clearRect(0, 0, canvas.width, canvas.height);
          g.fillStyle = getComputedStyle(canvas).color;
          const step = canvas.width / history.length;
          history.forEach((h, i) => {
            const height = Math.max(4, h * canvas.height);
            g.beginPath();
            g.roundRect(i * step, (canvas.height - height) / 2, step * 0.55, height, 4);
            g.fill();
          });
        }
        run.current.raf = requestAnimationFrame(draw);
      };
      draw();
    } catch (error) {
      if (run.current.id !== id) return;
      setStatus(error instanceof DOMException && error.name === "NotAllowedError" ? "blocked" : "missing");
    }
  }, [stop]);

  useEffect(() => () => stop(), [stop]);
  return { status, level, label, devices, canvasRef, start, stop };
}
