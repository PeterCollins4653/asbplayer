import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import {
    alignSubtitlesToSpeechProbabilities,
    alignSubtitlesToVadEnvelope,
    isAudioAlignmentStable,
} from '@project/common/subtitle-sync/audio-vad';
import type { SpeechProbabilityFrame } from '@project/common/subtitle-sync/audio-vad';
import {
    SILERO_VAD_CHUNK_SAMPLES,
    SILERO_VAD_FRAME_MS,
    SILERO_VAD_SAMPLE_RATE,
    SileroVad,
} from '@project/common/subtitle-sync/silero-vad';
import type { TimingCue } from '@project/common/subtitle-sync/align';

function mulberry32(seed: number): () => number {
    let a = seed >>> 0;
    return () => {
        a |= 0;
        a = (a + 0x6d2b79f5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

function dialogue(seed: number, count = 220): TimingCue[] {
    const rand = mulberry32(seed);
    let time = 8_000;
    const cues: TimingCue[] = [];
    for (let i = 0; i < count; i++) {
        time += Math.floor(1_500 + rand() * 5_000);
        cues.push({ start: time, end: time + Math.floor(800 + rand() * 2_000) });
    }
    return cues;
}

function vadFromCues(
    cues: readonly TimingCue[],
    windowStartMs: number,
    durationSec = 90,
    offsetMs = 0,
    seed = 11
): Float32Array {
    const rand = mulberry32(seed);
    const frames = Math.floor((durationSec * 1000) / SILERO_VAD_FRAME_MS);
    const probs = new Float32Array(frames);
    for (let i = 0; i < frames; i++) {
        probs[i] = rand() * 0.12;
    }
    for (const cue of cues) {
        const start = cue.start + offsetMs - windowStartMs;
        const end = cue.end + offsetMs - windowStartMs;
        const from = Math.max(0, Math.floor(start / SILERO_VAD_FRAME_MS));
        const to = Math.min(frames, Math.floor(end / SILERO_VAD_FRAME_MS));
        for (let i = from; i < to; i++) {
            probs[i] = Math.min(0.99, 0.72 + rand() * 0.25);
        }
    }
    return probs;
}

function loadBundledSileroVad(): SileroVad {
    const assetPath = path.resolve(__dirname, '../../extension/public/vad/silero_vad_16k.bin');
    const buf = fs.readFileSync(assetPath);
    return SileroVad.fromBuffer(new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength));
}

describe('Pure-TS Silero VAD v6.3 & Chimahon PR #288 AudioSubtitleAligner', () => {
    it('aligns positive and negative offsets up to ±2.5 min within ±64 ms', () => {
        const cues = dialogue(42);
        const windowStart = 300_000;
        for (const offset of [-124_000, -18_500, 0, 12_300, 142_000]) {
            const vad = vadFromCues(cues, windowStart, 90, offset);
            const evaluation = alignSubtitlesToVadEnvelope(cues, vad, windowStart);
            expect(evaluation.metrics.isConfidentMatch).toBe(true);
            expect(Math.abs(evaluation.result.offsetMs - offset)).toBeLessThanOrEqual(64);
        }
    });

    it('handles partial overlap edges, duplicate ASS cues, and corrupt 999-hour timestamps safely', () => {
        const base = dialogue(55);
        const messy: TimingCue[] = [...base, ...base, { start: 3_596_400_000, end: 3_596_402_000 }];

        const startVad = vadFromCues(base, 0, 90, 25_000);
        const startEval = alignSubtitlesToVadEnvelope(messy, startVad, 0);
        expect(startEval.metrics.isConfidentMatch).toBe(true);
        expect(Math.abs(startEval.result.offsetMs - 25_000)).toBeLessThanOrEqual(64);

        const endWindow = base[base.length - 1].end - 75_000;
        const endVad = vadFromCues(base, endWindow, 90, -10_000);
        const endEval = alignSubtitlesToVadEnvelope(messy, endVad, endWindow);
        expect(endEval.metrics.isConfidentMatch).toBe(true);
        expect(Math.abs(endEval.result.offsetMs - -10_000)).toBeLessThanOrEqual(64);
    });

    it('rejects silence, constant music, sparse cues, and unrelated episodes', () => {
        const cues = dialogue(7);
        const windowStart = 120_000;
        const frames = Math.floor((90 * 1000) / SILERO_VAD_FRAME_MS);

        const silent = new Float32Array(frames).fill(0.02);
        expect(alignSubtitlesToVadEnvelope(cues, silent, windowStart).metrics.isConfidentMatch).toBe(false);

        const constantMusic = new Float32Array(frames).fill(0.95);
        expect(alignSubtitlesToVadEnvelope(cues, constantMusic, windowStart).metrics.isConfidentMatch).toBe(false);

        expect(
            alignSubtitlesToVadEnvelope(cues.slice(0, 4), vadFromCues(cues, windowStart), windowStart).metrics
                .isConfidentMatch
        ).toBe(false);

        const unrelated = vadFromCues(dialogue(999), windowStart);
        expect(alignSubtitlesToVadEnvelope(cues, unrelated, windowStart).metrics.isConfidentMatch).toBe(false);
    });

    it('aligns streaming SpeechProbabilityFrame windows and checks stability', () => {
        const cues = dialogue(88);
        const windowStart = 240_000;
        const offset = 14_720;
        const vad = vadFromCues(cues, windowStart, 45, offset, 21);

        const frames: SpeechProbabilityFrame[] = [];
        for (let i = 0; i < vad.length; i++) {
            frames.push({ timeMs: windowStart + i * SILERO_VAD_FRAME_MS, probability: vad[i] });
        }

        const eval1 = alignSubtitlesToSpeechProbabilities(cues, frames.slice(0, Math.floor(frames.length * 0.85)));
        const eval2 = alignSubtitlesToSpeechProbabilities(cues, frames);
        expect(eval1.metrics.isConfidentMatch).toBe(true);
        expect(eval2.metrics.isConfidentMatch).toBe(true);
        expect(isAudioAlignmentStable(eval1, eval2)).toBe(true);
        expect(Math.abs(eval2.result.offsetMs - offset)).toBeLessThanOrEqual(64);
    });

    it('matches official snakers4/silero-vad v6.3 silero_vad.onnx on formant speech and matches streaming sessions', () => {
        const vad = loadBundledSileroVad();

        const pcm = new Int16Array(32 * SILERO_VAD_CHUNK_SAMPLES);
        for (let f = 8; f < 24; f++) {
            for (let i = 0; i < SILERO_VAD_CHUNK_SAMPLES; i++) {
                const t = (f * SILERO_VAD_CHUNK_SAMPLES + i) / SILERO_VAD_SAMPLE_RATE;
                const env = Math.sin((Math.PI * (f - 8 + i / SILERO_VAD_CHUNK_SAMPLES)) / 16.0);
                const sig =
                    0.25 * Math.sin(2 * Math.PI * 180 * t) +
                    0.18 * Math.sin(2 * Math.PI * 520 * t) +
                    0.12 * Math.sin(2 * Math.PI * 1240 * t) +
                    0.06 * Math.sin(2 * Math.PI * 2400 * t);
                pcm[f * SILERO_VAD_CHUNK_SAMPLES + i] = Math.round(sig * env * 32767.0);
            }
        }

        const probs = vad.score(pcm);
        expect(probs.length).toBe(32);
        // Verified against official snakers4/silero-vad v6.3 silero_vad.onnx (Chimahon PR #288 golden values)
        expect(probs[0]).toBeLessThan(0.05);
        expect(probs[7]).toBeLessThan(0.05);
        expect(probs[8]).toBeCloseTo(0.71152, 3);
        expect(probs[9]).toBeCloseTo(0.8897, 3);
        expect(probs[30]).toBeLessThan(0.05);

        // Verify streaming 16-frame batches produce identical output to full-clip batch scoring
        const session = vad.createSession();
        const batch1 = session.scoreInt16(pcm.subarray(0, 16 * SILERO_VAD_CHUNK_SAMPLES));
        const batch2 = session.scoreInt16(pcm.subarray(16 * SILERO_VAD_CHUNK_SAMPLES));
        for (let i = 0; i < 16; i++) {
            expect(batch1[i]).toBeCloseTo(probs[i], 5);
            expect(batch2[i]).toBeCloseTo(probs[16 + i], 5);
        }

        // Rejects corrupt weight streams
        expect(() => SileroVad.fromBuffer(new Uint8Array([1, 2, 3]))).toThrow();
    });
});
