import type { SubtitleAlignmentResult, TimingCue } from '@project/common/subtitle-sync/align';
import { SILERO_VAD_FRAME_MS } from '@project/common/subtitle-sync/silero-vad';

export interface SpeechProbabilityFrame {
    /** Video media timestamp (ms) at frame start. */
    readonly timeMs: number;
    /** Silero VAD v6.3 speech probability in [0, 1]. */
    readonly probability: number;
}

export interface AudioCorrelationMetrics {
    /** Best zero-mean Pearson correlation r* in [-1, 1]. */
    readonly pearsonR: number;
    /** Z-score of r* relative to the coarse background lag distribution: (r* - mean) / std. */
    readonly zScore: number;
    /** Relative peak margin over strongest competing peak (>= 2.0 s away): (r* - mean) / (runnerUp - mean). */
    readonly peakMargin: number;
    /** True when r*, zScore, and peakMargin all pass Chimahon PR #288's gating thresholds. */
    readonly isConfidentMatch: boolean;
    /** True when the peak is strong enough to lock immediately even on a shorter live window (< 35 s). */
    readonly isImmediateLock: boolean;
}

export interface AudioAlignmentEvaluation {
    readonly ready: boolean;
    readonly windowDurationMs: number;
    readonly speechDurationMs: number;
    readonly speechCues: readonly TimingCue[];
    readonly metrics: AudioCorrelationMetrics;
    readonly result: SubtitleAlignmentResult;
}

export interface AlignSileroVadOptions {
    /** Maximum offset search range in either direction (ms). Default: 180_000 (±3 min). */
    readonly maxOffsetMs?: number;
    /** Minimum correlation r*. Default: 0.14 (Chimahon PR #288). */
    readonly minCorrelation?: number;
    /** Minimum Z-score above background distribution. Default: 4.5 (Chimahon PR #288). */
    readonly minZScore?: number;
    /** Minimum relative peak margin (best - mean) / (runnerUp - mean). Default: 1.25 (Chimahon PR #288). */
    readonly minPeakMargin?: number;
}

// Faithful constants from Chimahon PR #288's AudioSubtitleAligner.kt
const STEP_MS = SILERO_VAD_FRAME_MS; // 32 ms
const DEFAULT_MAX_OFFSET_MS = 180_000;
const COARSE_STRIDE = 3; // 96 ms coarse scan, refined to 32 ms
const FINE_RADIUS = 6;
const TOP_PEAKS = 5;
const PEAK_EXCLUSION_STEPS = 62; // ~2.0 s
const MIN_CUES = 10;
const MIN_FRAMES = 300; // ~9.6 s
const MIN_CUE_DURATION_MS = 200;
const MAX_CUE_DURATION_MS = 20_000;
const MIN_ACTIVE_FRACTION = 0.06;
const MAX_ACTIVE_FRACTION = 0.92;
const DEFAULT_MIN_CORRELATION = 0.14;
const DEFAULT_MIN_Z_SCORE = 4.5;
const DEFAULT_MIN_PEAK_MARGIN = 1.25;
// Extra-strict immediate lock threshold for shorter live windows (< 35 s)
const SHORT_WINDOW_IMMEDIATE_Z = 5.5;
const SHORT_WINDOW_IMMEDIATE_MARGIN = 1.45;
const FULL_CONFIDENCE_WINDOW_MS = 35_000;
const STABLE_OFFSET_TOLERANCE_MS = 160;

const EMPTY_METRICS: AudioCorrelationMetrics = {
    pearsonR: 0,
    zScore: 0,
    peakMargin: 0,
    isConfidentMatch: false,
    isImmediateLock: false,
};

const EMPTY_ALIGNMENT: SubtitleAlignmentResult = {
    offsetMs: 0,
    confidence: 0,
    segments: [],
    usedSplits: false,
};

/** Extracts speech TimingCues (p >= 0.5) from probability frames for session storage. */
export function speechProbabilitiesToCues(frames: readonly SpeechProbabilityFrame[]): TimingCue[] {
    if (frames.length === 0) return [];
    const sorted = [...frames].sort((a, b) => a.timeMs - b.timeMs);
    const cues: TimingCue[] = [];
    let runStart = -1;
    let lastTime = -1;

    for (const frame of sorted) {
        const isSpeech = frame.probability >= 0.5;
        const gap = lastTime >= 0 ? frame.timeMs - lastTime : 0;

        if (isSpeech) {
            if (runStart < 0) {
                runStart = frame.timeMs;
            } else if (gap > 250) {
                cues.push({ start: runStart, end: lastTime + STEP_MS });
                runStart = frame.timeMs;
            }
        } else if (runStart >= 0) {
            cues.push({ start: runStart, end: frame.timeMs });
            runStart = -1;
        }
        lastTime = frame.timeMs;
    }

    if (runStart >= 0 && lastTime >= runStart) {
        cues.push({ start: runStart, end: lastTime + STEP_MS });
    }

    const cleaned: TimingCue[] = [];
    for (const cue of cues) {
        const prev = cleaned[cleaned.length - 1];
        if (prev && cue.start - prev.end <= 120) {
            cleaned[cleaned.length - 1] = { start: prev.start, end: cue.end };
        } else {
            cleaned.push(cue);
        }
    }
    return cleaned.filter((c) => c.end - c.start >= 120);
}

/**
 * Direct TypeScript port of Chimahon PR #288's `AudioSubtitleAligner.align`:
 * aligns subtitle cues against a contiguous 32 ms Silero VAD v6.3 probability envelope
 * starting at `windowStartMs`, using O(1) prefix-sum zero-mean Pearson correlation with
 * coarse-to-fine top-5 peak refinement and Z-score + relative peak-margin gating.
 */
export function alignSubtitlesToVadEnvelope(
    cues: readonly TimingCue[],
    vadProbs: ArrayLike<number>,
    windowStartMs: number,
    options: AlignSileroVadOptions = {}
): AudioAlignmentEvaluation {
    const maxOffsetMs = options.maxOffsetMs ?? DEFAULT_MAX_OFFSET_MS;
    const minCorrelation = options.minCorrelation ?? DEFAULT_MIN_CORRELATION;
    const minZScore = options.minZScore ?? DEFAULT_MIN_Z_SCORE;
    const minPeakMargin = options.minPeakMargin ?? DEFAULT_MIN_PEAK_MARGIN;

    const n = vadProbs.length;
    const windowDurationMs = n * STEP_MS;

    let activeFrames = 0;
    let vSum = 0;
    for (let i = 0; i < n; i++) {
        const p = vadProbs[i];
        if (p >= 0.5) activeFrames++;
        vSum += p;
    }
    const speechDurationMs = activeFrames * STEP_MS;

    const dialogue: TimingCue[] = [];
    for (const cue of cues) {
        const dur = cue.end - cue.start;
        if (
            Number.isFinite(cue.start) &&
            Number.isFinite(cue.end) &&
            dur >= MIN_CUE_DURATION_MS &&
            dur <= MAX_CUE_DURATION_MS
        ) {
            dialogue.push(cue);
        }
    }

    if (dialogue.length < MIN_CUES || n < MIN_FRAMES) {
        return {
            ready: false,
            windowDurationMs,
            speechDurationMs,
            speechCues: [],
            metrics: EMPTY_METRICS,
            result: EMPTY_ALIGNMENT,
        };
    }

    const activeFraction = activeFrames / n;
    if (activeFraction < MIN_ACTIVE_FRACTION || activeFraction > MAX_ACTIVE_FRACTION) {
        return {
            ready: false,
            windowDurationMs,
            speechDurationMs,
            speechCues: [],
            metrics: EMPTY_METRICS,
            result: EMPTY_ALIGNMENT,
        };
    }

    const vMean = vSum / n;
    const vCentered = new Float32Array(n);
    let vEnergy = 0;
    for (let i = 0; i < n; i++) {
        const d = vadProbs[i] - vMean;
        vCentered[i] = d;
        vEnergy += d * d;
    }
    const vNorm = Math.sqrt(vEnergy);
    if (vNorm < 1e-6) {
        return {
            ready: false,
            windowDurationMs,
            speechDurationMs,
            speechCues: [],
            metrics: EMPTY_METRICS,
            result: EMPTY_ALIGNMENT,
        };
    }

    const centerStart = Math.max(0, Math.min(Math.floor(0x7fffffff / 2), Math.floor(windowStartMs / STEP_MS)));
    const maxLagSteps = Math.floor(maxOffsetMs / STEP_MS);
    const halfN = Math.floor(n / 2);
    const minSubStart = Math.max(-halfN, centerStart - maxLagSteps);

    let maxCueEndStep = 0;
    for (const cue of dialogue) {
        const endStep = Math.floor((cue.end + STEP_MS - 1) / STEP_MS);
        if (endStep > maxCueEndStep) maxCueEndStep = endStep;
    }

    const maxSubStart = Math.min(maxCueEndStep - halfN, centerStart + maxLagSteps);
    if (minSubStart > maxSubStart) {
        return {
            ready: true,
            windowDurationMs,
            speechDurationMs,
            speechCues: [],
            metrics: EMPTY_METRICS,
            result: EMPTY_ALIGNMENT,
        };
    }

    // Bound rasterization strictly to the searched subtitle range so a corrupt 999h cue cannot OOM.
    const gridOrigin = Math.max(0, minSubStart);
    const gridEnd = Math.max(gridOrigin + 1, Math.min(maxCueEndStep + 1, maxSubStart + n));
    const gridLen = gridEnd - gridOrigin;
    const subGrid = new Uint8Array(gridLen);

    for (const cue of dialogue) {
        const fromL = Math.floor(cue.start / STEP_MS);
        const toL = Math.floor((cue.end + STEP_MS - 1) / STEP_MS);
        if (toL <= gridOrigin || fromL >= gridEnd) continue;
        const from = Math.max(0, Math.min(gridLen - 1, fromL - gridOrigin));
        const to = Math.max(from + 1, Math.min(gridLen, toL - gridOrigin));
        for (let i = from; i < to; i++) {
            subGrid[i] = 1;
        }
    }

    const prefix = new Int32Array(gridLen + 1);
    for (let i = 0; i < gridLen; i++) {
        prefix[i + 1] = prefix[i] + subGrid[i];
    }

    const correlate = (subStart: number): number => {
        const overlapFrom = Math.max(gridOrigin, subStart);
        const overlapTo = Math.min(gridEnd, subStart + n);
        if (overlapTo - overlapFrom < halfN) return Number.NaN;
        const localFrom = overlapFrom - gridOrigin;
        const localTo = overlapTo - gridOrigin;
        const ones = prefix[localTo] - prefix[localFrom];
        const subActive = ones / n;
        if (subActive < 0.02 || subActive > 0.98) return Number.NaN;
        const sVar = ones * (1.0 - subActive);
        if (sVar < 1e-6) return Number.NaN;
        let dot = 0;
        const vBase = overlapFrom - subStart;
        const span = localTo - localFrom;
        for (let i = 0; i < span; i++) {
            if (subGrid[localFrom + i] !== 0) {
                dot += vCentered[vBase + i];
            }
        }
        // Because vCentered has mean 0 over [0, n), dot(vCentered, sub - sMean) == dot(vCentered, sub).
        return dot / (vNorm * Math.sqrt(sVar));
    };

    const coarseCount = Math.floor((maxSubStart - minSubStart) / COARSE_STRIDE) + 1;
    const coarseStarts = new Int32Array(coarseCount);
    const coarseScores = new Float64Array(coarseCount);
    let validCount = 0;
    let scoreSum = 0;
    let scoreSqSum = 0;

    let idx = 0;
    for (let s = minSubStart; s <= maxSubStart; s += COARSE_STRIDE) {
        const c = correlate(s);
        coarseStarts[idx] = s;
        coarseScores[idx] = c;
        if (!Number.isNaN(c)) {
            validCount++;
            scoreSum += c;
            scoreSqSum += c * c;
        }
        idx++;
    }

    if (validCount < 20) {
        return {
            ready: true,
            windowDurationMs,
            speechDurationMs,
            speechCues: [],
            metrics: EMPTY_METRICS,
            result: EMPTY_ALIGNMENT,
        };
    }

    const mean = scoreSum / validCount;
    const std = Math.sqrt(Math.max(0, scoreSqSum / validCount - mean * mean));
    if (std < 1e-6) {
        return {
            ready: true,
            windowDurationMs,
            speechDurationMs,
            speechCues: [],
            metrics: EMPTY_METRICS,
            result: EMPTY_ALIGNMENT,
        };
    }

    // Refine around the strongest non-overlapping coarse peaks to 32 ms precision.
    const validIndices: number[] = [];
    for (let i = 0; i < idx; i++) {
        if (!Number.isNaN(coarseScores[i])) {
            validIndices.push(i);
        }
    }
    validIndices.sort((a, b) => coarseScores[b] - coarseScores[a]);

    const chosenPeaks: number[] = [];
    for (const i of validIndices) {
        const startStep = coarseStarts[i];
        if (chosenPeaks.every((p) => Math.abs(p - startStep) >= PEAK_EXCLUSION_STEPS)) {
            chosenPeaks.push(startStep);
            if (chosenPeaks.length === TOP_PEAKS) break;
        }
    }

    if (chosenPeaks.length === 0) {
        return {
            ready: true,
            windowDurationMs,
            speechDurationMs,
            speechCues: [],
            metrics: EMPTY_METRICS,
            result: EMPTY_ALIGNMENT,
        };
    }

    const refinedPeaks: Array<{ start: number; score: number }> = [];
    for (const peak of chosenPeaks) {
        const from = Math.max(minSubStart, peak - FINE_RADIUS);
        const to = Math.min(maxSubStart, peak + FINE_RADIUS);
        let peakBestStart = peak;
        let peakBestScore = Number.NEGATIVE_INFINITY;
        for (let cand = from; cand <= to; cand++) {
            const c = correlate(cand);
            if (!Number.isNaN(c) && c > peakBestScore) {
                peakBestScore = c;
                peakBestStart = cand;
            }
        }
        if (Number.isFinite(peakBestScore)) {
            refinedPeaks.push({ start: peakBestStart, score: peakBestScore });
        }
    }

    if (refinedPeaks.length === 0) {
        return {
            ready: true,
            windowDurationMs,
            speechDurationMs,
            speechCues: [],
            metrics: EMPTY_METRICS,
            result: EMPTY_ALIGNMENT,
        };
    }

    let bestPeak = refinedPeaks[0];
    for (let i = 1; i < refinedPeaks.length; i++) {
        if (refinedPeaks[i].score > bestPeak.score) {
            bestPeak = refinedPeaks[i];
        }
    }
    const bestStart = bestPeak.start;
    const bestScore = bestPeak.score;

    // Compare winning peak against both refined runner-up peaks and coarse background outside ±2 s.
    let runnerUp = mean;
    for (const peak of refinedPeaks) {
        if (Math.abs(peak.start - bestStart) >= PEAK_EXCLUSION_STEPS && peak.score > runnerUp) {
            runnerUp = peak.score;
        }
    }
    for (let i = 0; i < idx; i++) {
        const c = coarseScores[i];
        if (!Number.isNaN(c) && Math.abs(coarseStarts[i] - bestStart) >= PEAK_EXCLUSION_STEPS && c > runnerUp) {
            runnerUp = c;
        }
    }

    const zScore = (bestScore - mean) / std;
    const peakMargin = runnerUp > mean ? (bestScore - mean) / (runnerUp - mean) : Number.POSITIVE_INFINITY;
    const isConfidentMatch = bestScore >= minCorrelation && zScore >= minZScore && peakMargin >= minPeakMargin;
    const isImmediateLock =
        isConfidentMatch &&
        (windowDurationMs >= FULL_CONFIDENCE_WINDOW_MS ||
            (zScore >= SHORT_WINDOW_IMMEDIATE_Z && peakMargin >= SHORT_WINDOW_IMMEDIATE_MARGIN));

    const metrics: AudioCorrelationMetrics = {
        pearsonR: bestScore,
        zScore,
        peakMargin,
        isConfidentMatch,
        isImmediateLock,
    };

    if (!isConfidentMatch) {
        return {
            ready: true,
            windowDurationMs,
            speechDurationMs,
            speechCues: [],
            metrics,
            result: EMPTY_ALIGNMENT,
        };
    }

    const offsetMs = Math.round(windowStartMs - bestStart * STEP_MS);
    // Display-friendly confidence score derived from Z-score and Pearson correlation
    const confidence = Math.max(0.5, Math.min(0.99, Math.max(bestScore, (zScore - 3.0) / 7.0)));

    const result: SubtitleAlignmentResult = {
        offsetMs,
        confidence,
        segments: [
            {
                fromOriginalMs: null,
                toOriginalMs: null,
                cueCount: cues.length,
                offsetMs,
                confidence,
            },
        ],
        usedSplits: false,
    };

    return {
        ready: true,
        windowDurationMs,
        speechDurationMs,
        speechCues: [],
        metrics,
        result,
    };
}

/**
 * Convenience wrapper for streaming timestamped `SpeechProbabilityFrame` arrays:
 * rasterizes observed frames onto a contiguous 32 ms envelope starting at the earliest frame
 * and runs `alignSubtitlesToVadEnvelope`.
 */
export function alignSubtitlesToSpeechProbabilities(
    primaryCues: readonly TimingCue[],
    frames: readonly SpeechProbabilityFrame[],
    options: AlignSileroVadOptions = {}
): AudioAlignmentEvaluation {
    if (frames.length < MIN_FRAMES) {
        return {
            ready: false,
            windowDurationMs: frames.length * STEP_MS,
            speechDurationMs: 0,
            speechCues: [],
            metrics: EMPTY_METRICS,
            result: EMPTY_ALIGNMENT,
        };
    }

    let minT = Number.POSITIVE_INFINITY;
    let maxT = Number.NEGATIVE_INFINITY;
    for (const f of frames) {
        if (!Number.isFinite(f.timeMs) || !Number.isFinite(f.probability)) continue;
        if (f.timeMs < minT) minT = f.timeMs;
        if (f.timeMs > maxT) maxT = f.timeMs;
    }

    if (!Number.isFinite(minT) || maxT <= minT) {
        return {
            ready: false,
            windowDurationMs: 0,
            speechDurationMs: 0,
            speechCues: [],
            metrics: EMPTY_METRICS,
            result: EMPTY_ALIGNMENT,
        };
    }

    const windowStartMs = Math.floor(minT / STEP_MS) * STEP_MS;
    const totalSteps = Math.floor((maxT - windowStartMs) / STEP_MS) + 1;
    // Cap at 120 s contiguous envelope so an unexpected seek gap cannot allocate huge arrays
    if (totalSteps > 3_750 || totalSteps < MIN_FRAMES) {
        return {
            ready: false,
            windowDurationMs: frames.length * STEP_MS,
            speechDurationMs: 0,
            speechCues: [],
            metrics: EMPTY_METRICS,
            result: EMPTY_ALIGNMENT,
        };
    }

    const sums = new Float32Array(totalSteps);
    const counts = new Uint16Array(totalSteps);
    for (const f of frames) {
        if (!Number.isFinite(f.timeMs) || !Number.isFinite(f.probability)) continue;
        const bin = Math.floor((f.timeMs - windowStartMs) / STEP_MS);
        if (bin >= 0 && bin < totalSteps) {
            sums[bin] += f.probability < 0 ? 0 : f.probability > 1 ? 1 : f.probability;
            counts[bin]++;
        }
    }

    const probs = new Float32Array(totalSteps);
    let lastVal = 0;
    for (let i = 0; i < totalSteps; i++) {
        if (counts[i] > 0) {
            lastVal = sums[i] / counts[i];
            probs[i] = lastVal;
        } else {
            probs[i] = lastVal;
        }
    }

    const evaluation = alignSubtitlesToVadEnvelope(primaryCues, probs, windowStartMs, options);
    return {
        ...evaluation,
        speechCues: speechProbabilitiesToCues(frames),
    };
}

/** Returns true when two consecutive evaluations agree on a confident offset within ±160 ms. */
export function isAudioAlignmentStable(
    previous: AudioAlignmentEvaluation | undefined,
    current: AudioAlignmentEvaluation
): boolean {
    if (!previous || !previous.metrics.isConfidentMatch || !current.metrics.isConfidentMatch) {
        return false;
    }
    return Math.abs(previous.result.offsetMs - current.result.offsetMs) <= STABLE_OFFSET_TOLERANCE_MS;
}
