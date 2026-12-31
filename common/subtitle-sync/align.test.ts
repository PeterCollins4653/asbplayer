import { describe, expect, it } from 'vitest';
import { alignSubtitles, offsetForOriginalTime, shiftCueTiming } from '@project/common/subtitle-sync/align';
import type { TimingCue } from '@project/common/subtitle-sync/align';

/** Deterministic pseudo-random generator for reproducible irregular dialogue timelines. */
function makeEpisodeCues(
    count: number,
    options: {
        startOffsetMs?: number;
        seed?: number;
        jitterMs?: number;
        splitAt?: { index: number; extraOffsetMs: number }[];
    } = {}
): TimingCue[] {
    const { startOffsetMs = 0, seed = 42, jitterMs = 0, splitAt = [] } = options;
    let state = seed >>> 0;
    const nextRand = () => {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        return state / 0xffffffff;
    };

    const cues: TimingCue[] = [];
    let t = 5_000;
    for (let i = 0; i < count; i++) {
        const gap = 800 + Math.floor(nextRand() * 4_500);
        const duration = 1_200 + Math.floor(nextRand() * 2_400);
        t += gap;

        let shift = startOffsetMs;
        for (const split of splitAt) {
            if (i >= split.index) shift += split.extraOffsetMs;
        }
        const jitter = jitterMs > 0 ? Math.round((nextRand() * 2 - 1) * jitterMs) : 0;

        cues.push({
            start: t + shift + jitter,
            end: t + duration + shift + jitter,
        });
        t += duration;
    }

    return cues;
}

describe('alignSubtitles', () => {
    it('recovers a positive constant offset with 20ms precision', () => {
        const primary = makeEpisodeCues(80, { startOffsetMs: 0 });
        const reference = makeEpisodeCues(80, { startOffsetMs: 6_440 });

        const result = alignSubtitles(primary, reference);

        expect(result.usedSplits).toBe(false);
        expect(result.segments).toHaveLength(1);
        expect(Math.abs(result.offsetMs - 6_440)).toBeLessThanOrEqual(20);
        expect(result.confidence).toBeGreaterThan(0.95);
    });

    it('recovers a negative constant offset', () => {
        const primary = makeEpisodeCues(80, { startOffsetMs: 12_360 });
        const reference = makeEpisodeCues(80, { startOffsetMs: 0 });

        const result = alignSubtitles(primary, reference);

        expect(result.usedSplits).toBe(false);
        expect(result.segments).toHaveLength(1);
        expect(Math.abs(result.offsetMs - -12_360)).toBeLessThanOrEqual(20);
        expect(result.confidence).toBeGreaterThan(0.95);
    });

    it('recovers large ±3.5 minute recap offsets', () => {
        const primary = makeEpisodeCues(120, { startOffsetMs: 0 });
        const reference = makeEpisodeCues(120, { startOffsetMs: 215_000 });

        const result = alignSubtitles(primary, reference);

        expect(result.usedSplits).toBe(false);
        expect(Math.abs(result.offsetMs - 215_000)).toBeLessThanOrEqual(40);
        expect(result.confidence).toBeGreaterThan(0.9);
    });

    it('returns zero offset and single segment for already-aligned noisy cross-language tracks', () => {
        const primary = makeEpisodeCues(100, { startOffsetMs: 0, jitterMs: 80 });
        const reference = makeEpisodeCues(100, { startOffsetMs: 0, jitterMs: 80 });

        const result = alignSubtitles(primary, reference);

        expect(result.usedSplits).toBe(false);
        expect(result.segments).toHaveLength(1);
        expect(Math.abs(result.offsetMs)).toBeLessThanOrEqual(60);
        expect(result.confidence).toBeGreaterThan(0.8);
    });

    it('detects a mid-episode ad-break/Part-2 split and aligns both halves accurately', () => {
        const primary = makeEpisodeCues(160, { startOffsetMs: 0 });
        // Reference starts +3,200 ms ahead, then jumps another +5,540 ms (+8,740 ms total) at cue 80
        const reference = makeEpisodeCues(160, {
            startOffsetMs: 3_200,
            splitAt: [{ index: 80, extraOffsetMs: 5_540 }],
        });

        const result = alignSubtitles(primary, reference);

        expect(result.usedSplits).toBe(true);
        expect(result.segments).toHaveLength(2);
        expect(Math.abs(result.segments[0].offsetMs - 3_200)).toBeLessThanOrEqual(40);
        expect(Math.abs(result.segments[1].offsetMs - 8_740)).toBeLessThanOrEqual(40);
        expect(result.confidence).toBeGreaterThan(0.9);

        // Verify cue mapping before and after split
        expect(Math.abs(offsetForOriginalTime(result.segments, primary[10].start) - 3_200)).toBeLessThanOrEqual(40);
        expect(Math.abs(offsetForOriginalTime(result.segments, primary[140].start) - 8_740)).toBeLessThanOrEqual(40);
    });

    it('respects constant mode even when a mid-episode split exists', () => {
        const primary = makeEpisodeCues(160, { startOffsetMs: 0 });
        const reference = makeEpisodeCues(160, {
            startOffsetMs: 3_200,
            splitAt: [{ index: 80, extraOffsetMs: 5_540 }],
        });

        const result = alignSubtitles(primary, reference, { mode: 'constant' });

        expect(result.usedSplits).toBe(false);
        expect(result.segments).toHaveLength(1);
    });

    it('handles partial reference tracks captured during playback', () => {
        const primary = makeEpisodeCues(150, { startOffsetMs: 0 });
        // Only cues 40..65 were captured in the reference track, shifted by +4,500 ms
        const fullRef = makeEpisodeCues(150, { startOffsetMs: 4_500 });
        const partialRef = fullRef.slice(40, 65);

        const result = alignSubtitles(primary, partialRef);

        expect(Math.abs(result.offsetMs - 4_500)).toBeLessThanOrEqual(40);
        expect(result.confidence).toBeGreaterThan(0.5);
    });

    it('returns zero confidence for empty or too-sparse tracks', () => {
        const valid = makeEpisodeCues(30);
        expect(alignSubtitles([], valid).confidence).toBe(0);
        expect(alignSubtitles(valid, []).confidence).toBe(0);
        expect(alignSubtitles(valid.slice(0, 2), valid).confidence).toBe(0);
    });

    it('clamps shifted cues to non-negative timestamps', () => {
        const segments = [
            {
                fromOriginalMs: null,
                toOriginalMs: null,
                cueCount: 1,
                offsetMs: -5_000,
                confidence: 0.9,
            },
        ];
        const shifted = shiftCueTiming(1_000, 2_500, segments);
        expect(shifted.start).toBe(0);
        expect(shifted.end).toBe(1_500);
    });
});
