import { describe, expect, it } from 'vitest';
import {
    alignSubtitlesToSpeechProbabilities,
    isAudioAlignmentStable,
    speechProbabilitiesToCues,
} from '@project/common/subtitle-sync/audio-vad';
import type { SpeechProbabilityFrame } from '@project/common/subtitle-sync/audio-vad';
import type { TimingCue } from '@project/common/subtitle-sync/align';

function makeDenseDramaCues(count: number, offsetMs = 0, seed = 2026): TimingCue[] {
    let state = seed >>> 0;
    const nextRand = () => {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        return state / 0xffffffff;
    };

    const cues: TimingCue[] = [];
    let t = 5_000;
    for (let i = 0; i < count; i++) {
        // Realistic K-drama dialogue: tight gaps (0.3s - 2.6s) and varied line durations (1.0s - 3.2s)
        const gap = 300 + Math.floor(nextRand() * 2_300);
        const duration = 1_000 + Math.floor(nextRand() * 2_200);
        t += gap;
        cues.push({ start: t + offsetMs, end: t + duration + offsetMs });
        t += duration;
    }
    return cues;
}

/** Synthesizes noisy Silero-like 32 ms speech probabilities from ground-truth dialogue intervals. */
function makeSileroProbs(
    trueDialogue: readonly TimingCue[],
    startMs: number,
    endMs: number,
    options: { noiseSeed?: number; bgmNoise?: number } = {}
): SpeechProbabilityFrame[] {
    let state = (options.noiseSeed ?? 77) >>> 0;
    const nextRand = () => {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        return state / 0xffffffff;
    };
    const bgmNoise = options.bgmNoise ?? 0.08;
    const frames: SpeechProbabilityFrame[] = [];

    for (let t = startMs; t < endMs; t += 32) {
        const inSpeech = trueDialogue.some((c) => t >= c.start && t < c.end);
        const prob = inSpeech
            ? Math.max(0.55, Math.min(0.99, 0.88 + (nextRand() - 0.5) * 0.25))
            : Math.max(0.01, Math.min(0.3, bgmNoise * nextRand()));
        frames.push({ timeMs: t, probability: prob });
    }
    return frames;
}

describe('Silero VAD continuous Pearson correlator', () => {
    it('recovers exact offset in the middle of a dense 400-cue drama episode without false locks', () => {
        const primary = makeDenseDramaCues(400, 0);
        // True dialogue is +8,420 ms ahead of the subtitle file
        const trueDialogue = makeDenseDramaCues(400, 8_420);

        // Jump right into the middle of the episode (~10 min in) and listen for 30s
        const midStart = 600_000;
        const probs = makeSileroProbs(trueDialogue, midStart, midStart + 30_000);

        const evalResult = alignSubtitlesToSpeechProbabilities(primary, probs);

        expect(evalResult.ready).toBe(true);
        expect(evalResult.metrics.isUniqueMatch).toBe(true);
        expect(evalResult.metrics.zScore).toBeGreaterThan(4.0);
        expect(evalResult.metrics.margin).toBeGreaterThan(0.15);
        expect(Math.abs(evalResult.result.offsetMs - 8_420)).toBeLessThanOrEqual(40);
    });

    it('recovers negative offsets in a different mid-episode dialogue scene', () => {
        const primary = makeDenseDramaCues(400, 14_360);
        const trueDialogue = makeDenseDramaCues(400, 0);

        const midStart = 850_000;
        const probs = makeSileroProbs(trueDialogue, midStart, midStart + 32_000);

        const evalResult = alignSubtitlesToSpeechProbabilities(primary, probs);

        expect(evalResult.ready).toBe(true);
        expect(evalResult.metrics.isUniqueMatch).toBe(true);
        expect(Math.abs(evalResult.result.offsetMs - -14_360)).toBeLessThanOrEqual(40);
    });

    it('recovers large +135s recap offsets via Tier 2 wide fallback', () => {
        const primary = makeDenseDramaCues(400, 0);
        const trueDialogue = makeDenseDramaCues(400, 135_000);

        const midStart = 500_000;
        const probs = makeSileroProbs(trueDialogue, midStart, midStart + 35_000);

        const evalResult = alignSubtitlesToSpeechProbabilities(primary, probs);

        expect(evalResult.ready).toBe(true);
        expect(evalResult.metrics.isUniqueMatch).toBe(true);
        expect(Math.abs(evalResult.result.offsetMs - 135_000)).toBeLessThanOrEqual(40);
    });

    it('refuses to lock onto unrelated audio (prevents mid-episode false matches)', () => {
        const primary = makeDenseDramaCues(400, 0, 100);
        // Completely different episode's dialogue timeline
        const unrelatedDialogue = makeDenseDramaCues(400, 0, 9999);

        const probs = makeSileroProbs(unrelatedDialogue, 400_000, 435_000);
        const evalResult = alignSubtitlesToSpeechProbabilities(primary, probs);

        expect(evalResult.ready).toBe(true);
        expect(evalResult.metrics.isUniqueMatch).toBe(false);
        expect(evalResult.result.confidence).toBe(0);
    });

    it('waits until both speech and non-speech pauses are observed before correlating', () => {
        const primary = makeDenseDramaCues(200, 0);
        // Pure wall of continuous speech with zero pauses
        const wallFrames: SpeechProbabilityFrame[] = [];
        for (let t = 0; t < 20_000; t += 32) {
            wallFrames.push({ timeMs: t, probability: 0.95 });
        }

        const evalResult = alignSubtitlesToSpeechProbabilities(primary, wallFrames);
        expect(evalResult.ready).toBe(false);
    });

    it('converts probability frames to cues and validates stability across consecutive checks', () => {
        const primary = makeDenseDramaCues(300, 0);
        const trueDialogue = makeDenseDramaCues(300, 4_200);
        const probs1 = makeSileroProbs(trueDialogue, 300_000, 325_000);
        const probs2 = makeSileroProbs(trueDialogue, 300_000, 330_000);

        const cues = speechProbabilitiesToCues(probs1);
        expect(cues.length).toBeGreaterThanOrEqual(5);

        const e1 = alignSubtitlesToSpeechProbabilities(primary, probs1);
        const e2 = alignSubtitlesToSpeechProbabilities(primary, probs2);
        expect(isAudioAlignmentStable(e1, e2)).toBe(true);
    });
});
