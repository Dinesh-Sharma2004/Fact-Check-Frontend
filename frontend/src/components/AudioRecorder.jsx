import { useEffect, useRef, useState } from "react";

export default function AudioRecorder({ onAudioReady }) {
  const [isRecording, setIsRecording] = useState(false);
  const audioContextRef = useRef(null);
  const chunksRef = useRef([]);
  const processorRef = useRef(null);
  const sampleRateRef = useRef(16000);
  const sourceRef = useRef(null);
  const streamRef = useRef(null);

  const stopRecorderTracks = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
  };

  const cleanupAudioGraph = async () => {
    processorRef.current?.disconnect();
    sourceRef.current?.disconnect();
    processorRef.current = null;
    sourceRef.current = null;

    if (audioContextRef.current?.state !== "closed") {
      await audioContextRef.current?.close();
    }
    audioContextRef.current = null;
    stopRecorderTracks();
  };

  useEffect(() => {
    return () => {
      cleanupAudioGraph();
    };
  }, []);

  const finishRecording = async () => {
    setIsRecording(false);
    await cleanupAudioGraph();

    if (!chunksRef.current.length) return;

    const blob = encodeWav(chunksRef.current, sampleRateRef.current);
    chunksRef.current = [];
    if (onAudioReady) {
      await onAudioReady(blob);
    }
  };

  const toggleRecording = async () => {
    if (isRecording) {
      await finishRecording();
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;

      const AudioContext = window.AudioContext || window.webkitAudioContext;
      const audioContext = new AudioContext();
      audioContextRef.current = audioContext;
      sampleRateRef.current = audioContext.sampleRate;
      chunksRef.current = [];

      const source = audioContext.createMediaStreamSource(stream);
      const processor = audioContext.createScriptProcessor(4096, 1, 1);
      sourceRef.current = source;
      processorRef.current = processor;

      processor.onaudioprocess = (event) => {
        const input = event.inputBuffer.getChannelData(0);
        chunksRef.current.push(new Float32Array(input));
      };

      source.connect(processor);
      processor.connect(audioContext.destination);

      setIsRecording(true);
    } catch (error) {
      await cleanupAudioGraph();
      setIsRecording(false);
      console.error("Microphone access failed:", error);
    }
  };

  return (
    <button
      onClick={toggleRecording}
      className={`
        group relative flex items-center justify-center w-10 h-10 rounded-xl transition-all
        ${isRecording ? "bg-brand text-white animate-pulse" : "bg-slate-100 dark:bg-slate-800 text-slate-500 hover:bg-brand/10 hover:text-brand"}
      `}
      title={isRecording ? "Stop Recording" : "Record Voice"}
    >
      <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M19 11a7 7 0 01-7 7m0 0a7 7 0 01-7-7m7 7v4m0 0H8m4 0h4m-4-8a3 3 0 01-3-3V5a3 3 0 013-3h0a3 3 0 013 3v8a3 3 0 01-3 3z" />
      </svg>
    </button>
  );
}

function encodeWav(chunks, sampleRate) {
  const totalLength = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
  const samples = new Float32Array(totalLength);
  let offset = 0;

  chunks.forEach((chunk) => {
    samples.set(chunk, offset);
    offset += chunk.length;
  });

  const bytesPerSample = 2;
  const blockAlign = bytesPerSample;
  const dataSize = samples.length * bytesPerSample;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + dataSize, true);
  writeAscii(view, 8, "WAVE");
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * blockAlign, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bytesPerSample * 8, true);
  writeAscii(view, 36, "data");
  view.setUint32(40, dataSize, true);

  let pointer = 44;
  samples.forEach((sample) => {
    const clamped = Math.max(-1, Math.min(1, sample));
    const value = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
    view.setInt16(pointer, value, true);
    pointer += bytesPerSample;
  });

  return new Blob([view], { type: "audio/wav" });
}

function writeAscii(view, offset, value) {
  for (let i = 0; i < value.length; i += 1) {
    view.setUint8(offset + i, value.charCodeAt(i));
  }
}
