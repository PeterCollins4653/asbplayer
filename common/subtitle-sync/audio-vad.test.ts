import { describe, expect, it } from 'vitest';
import {
    alignSubtitlesToAudioFrames,
    detectSpeechSegments,
    extractAudioFeatures,
    isAudioAlignmentStable,
} from '@project/common/subtitle-sync/audio-vad';
import type { AudioFeatureFrame } from '@project/common/subtitle-sync/audio-vad';
import type { TimingCue } from '@project/common/subtitle-sync/align';

function makeEpisodeCues(count: number, offsetMs = 0, seed = 101): TimingCue[] {
    let state = seed >>> 0;
    const nextRand = () => {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        return state / 0xffffffff;
    };

    const cues: TimingCue[] = [];
    let t = 5_000;
    for (let i = 0; i < count; i++) {
        const gap = 800 + Math.floor(nextRand() * 3_200);
        const duration = 1_400 + Math.floor(nextRand() * 2_200);
        t += gap;
        cues.push({ start: t + offsetMs, end: t + duration + offsetMs });
        t += duration;
    }
    return cues;
}

/** Synthesizes 50 ms AudioFeatureFrames from true speech intervals + optional steady BGM / intro silence. */
function synthesizeAudioFrames(
    speechCues: readonly TimingCue[],
    startMs: number,
    endMs: number,
    options: { bgmLevel?: number; silent?: boolean } = {}
): AudioFeatureFrame[] {
    const { bgmLevel = 1e-4, silent = false } = options;
    const frames: AudioFeatureFrame[] = [];

    for (let t = startMs; t < endMs; t += 50) {
        if (silent) {
            frames.push({
                timeMs: t,
                voiceBandEnergy: 0,
                voiceBandRatio: 0,
                voiceFlux: 0,
                flatness: 1,
            });
            continue;
        }

        const inSpeech = speechCues.some((c) => t >= c.start && t < c.end);
        // Simulate 4 Hz syllabic modulation during speech
        const syllableWave = 0.55 + 0.45 * Math.sin((t / 1000) * Math.PI * 2 * 4);
        const voiceBandEnergy = inSpeech ? bgmLevel + 0.05 * syllableWave : bgmLevel;
        frames.push({
            timeMs: t,
            voiceBandEnergy,
            voiceBandRatio: inSpeech ? 0.82 : 0.25,
            voiceFlux: inSpeech ? 0.35 : 0.03,
            flatness: inSpeech ? 0.25 : 0.65,
        });
    }

    return frames;
}

describe('audio-vad', () => {
    it('discriminates voice-band spectrum from sub-bass rumble and white noise', () => {
        const fftSize = 1024;
        const sampleRate = 48_000;
        const bins = fftSize / 2;
        const binHz = sampleRate / fftSize;

        // Voice-band peak around 500-2000 Hz
        const voiceDb = new Float32Array(bins).fill(-90);
        for (let k = Math.floor(500 / binHz); k <= Math.ceil(2000 / binHz); k++) {
            voiceDb[k] = k % 3 === 0 ? -20 : -45; // harmonic formant peaks
        }
        const voiceRes = extractAudioFeatures(voiceDb, null, sampleRate, fftSize, 1000);

        // Sub-bass rumble (< 200 Hz)
        const bassDb = new Float32Array(bins).fill(-90);
        for (let k = 2; k <= Math.ceil(200 / binHz); k++) {
            bassDb[k] = -15;
        }
        const bassRes = extractAudioFeatures(bassDb, null, sampleRate, fftSize, 1000);

        // Broadband white noise
        const noiseDb = new Float32Array(bins).fill(-30);
        const noiseRes = extractAudioFeatures(noiseDb, null, sampleRate, fftSize, 1000);

        expect(voiceRes.frame.voiceBandRatio).toBeGreaterThan(0.8);
        expect(bassRes.frame.voiceBandRatio).toBeLessThan(0.1);
        expect(noiseRes.frame.flatness).toBeGreaterThan(0.95);
        expect(voiceRes.frame.flatness).toBeLessThan(0.5);
    });

    it('detects DRM-silenced audio cleanly without emitting false segments', () => {
        const silentFrames = synthesizeAudioFrames([], 0, 10_000, { silent: true });
        const result = detectSpeechSegments(silentFrames);

        expect(result.isSilent).toBe(true);
        expect(result.segments).toHaveLength(0);
    });

    it('automatically ignores leading silence/intro BGM and recovers a positive offset from dialogue', () => {
        const primary = makeEpisodeCues(120, 0);
        // True dialogue in the video occurs +5,200 ms later than the subtitle file
        const trueVideoDialogue = makeEpisodeCues(120, 5_200);

        // Simulate watching from 00:00 through a quiet intro + first ~65s of episode
        const frames = synthesizeAudioFrames(trueVideoDialogue, 0, 65_000, { bgmLevel: 2e-4 });

        const evalResult = alignSubtitlesToAudioFrames(primary, frames);

        expect(evalResult.isSilent).toBe(false);
        expect(evalResult.ready).toBe(true);
        expect(evalResult.speechDurationMs).toBeGreaterThan(12_000);
        expect(Math.abs(evalResult.result.offsetMs - 5_200)).toBeLessThanOrEqual(100);
        expect(evalResult.result.confidence).toBeGreaterThan(0.6);
    });

    it('recovers a negative offset from a mid-episode dialogue window', () => {
        const primary = makeEpisodeCues(120, 7_400);
        const trueVideoDialogue = makeEpisodeCues(120, 0);

        // Listen during 120s..180s of playback
        const frames = synthesizeAudioFrames(trueVideoDialogue, 120_000, 180_000, { bgmLevel: 2e-4 });

        const evalResult = alignSubtitlesToAudioFrames(primary, frames);

        expect(evalResult.ready).toBe(true);
        expect(Math.abs(evalResult.result.offsetMs - -7_400)).toBeLessThanOrEqual(100);
        expect(evalResult.result.confidence).toBeGreaterThan(0.6);
    });

    it('stays not-ready while only silence/intro music has played', () => {
        const primary = makeEpisodeCues(100, 0);
        // Only quiet BGM with 1 tiny speech line (far below 12s speech threshold)
        const frames = synthesizeAudioFrames([{ start: 10_000, end: 11_500 }], 0, 40_000, { bgmLevel: 2e-4 });

        const evalResult = alignSubtitlesToAudioFrames(primary, frames);

        expect(evalResult.isSilent).toBe(false);
        expect(evalResult.ready).toBe(false);
    });

    it('checks audio alignment stability across consecutive evaluations', () => {
        const a = { offsetMs: 4200, confidence: 0.65, segments: [], usedSplits: false };
        const b = { offsetMs: 4280, confidence: 0.72, segments: [], usedSplits: false };
        const c = { offsetMs: 5500, confidence: 0.72, segments: [], usedSplits: false };

        expect(isAudioAlignmentStable(a, b)).toBe(true);
        expect(isAudioAlignmentStable(a, c)).toBe(false);
        expect(isAudioAlignmentStable(undefined, b)).toBe(false);
    });
});
