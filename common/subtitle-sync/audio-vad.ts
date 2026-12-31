import type { SubtitleAlignmentResult, TimingCue } from '@project/common/subtitle-sync/align';

export interface SpeechProbabilityFrame {
    /** Video media timestamp (ms) at frame start. */
    readonly timeMs: number;
    /** Neural VAD speech probability in [0, 1]. */
    readonly probability: number;
}

export interface AudioCorrelationMetrics {
    /** Best zero-mean Pearson correlation r* in [-1, 1]. */
    readonly pearsonR: number;
    /** Z-score of r* relative to the background lag distribution: (r* - mean) / std. */
    readonly zScore: number;
    /** Margin over the strongest distinct competing peak (>= 1.5 s away): r* - r2. */
    readonly margin: number;
    /** True only when r*, zScore, and margin all pass anti-false-lock thresholds. */
    readonly isUniqueMatch: boolean;
    /** True when the peak is unmistakable enough to lock immediately without waiting for a second check. */
    readonly isImmediateLock: boolean;
}

export interface AudioAlignmentEvaluation {
    readonly ready: boolean;
    readonly speechDurationMs: number;
    readonly nonSpeechDurationMs: number;
    readonly speechSegmentCount: number;
    readonly speechCues: readonly TimingCue[];
    readonly metrics: AudioCorrelationMetrics;
    readonly result: SubtitleAlignmentResult;
}

export interface AlignSpeechProbabilitiesOptions {
    /** Minimum accumulated detected speech duration (ms) before correlating. Default: 10_000 (10s). */
    readonly minSpeechMs?: number;
    /** Minimum non-speech pause duration (ms) required for rhythm contrast. Default: 3_000 (3s). */
    readonly minNonSpeechMs?: number;
    /** Minimum number of distinct speech bursts before correlating. Default: 5. */
    readonly minSpeechSegments?: number;
    /** Tier 1 (primary) search range in either direction (ms). Default: 60_000 (±1 min). */
    readonly primaryMaxOffsetMs?: number;
    /** Tier 2 (wide fallback) search range in either direction (ms). Default: 180_000 (±3 min). */
    readonly wideMaxOffsetMs?: number;
}

const FRAME_MS = 50;
const FINE_STEP_MS = 20;
const FINE_RADIUS_MS = 140;
const DEFAULT_MIN_SPEECH_MS = 10_000;
const DEFAULT_MIN_NON_SPEECH_MS = 3_000;
const DEFAULT_MIN_SPEECH_SEGMENTS = 5;
const DEFAULT_PRIMARY_MAX_OFFSET_MS = 60_000;
const DEFAULT_WIDE_MAX_OFFSET_MS = 180_000;
const SPEECH_PROB_THRESHOLD = 0.5;
const NON_SPEECH_PROB_THRESHOLD = 0.35;
const DISTINCT_PEAK_SEPARATION_MS = 1_500;
const BACKGROUND_EXCLUSION_MS = 1_000;
const STABLE_OFFSET_TOLERANCE_MS = 160;

// Tier 1 (±60 s) anti-false-lock thresholds
const TIER1_MIN_R = 0.35;
const TIER1_MIN_Z = 3.5;
const TIER1_MIN_MARGIN = 0.08;
const TIER1_IMMEDIATE_R = 0.42;
const TIER1_IMMEDIATE_Z = 4.2;
const TIER1_IMMEDIATE_MARGIN = 0.1;

// Tier 2 (±180 s) stricter thresholds so wide search never causes random mid-episode jumps
const TIER2_MIN_R = 0.4;
const TIER2_MIN_Z = 4.5;
const TIER2_MIN_MARGIN = 0.12;
const TIER2_IMMEDIATE_R = 0.46;
const TIER2_IMMEDIATE_Z = 5.0;
const TIER2_IMMEDIATE_MARGIN = 0.14;

const EMPTY_METRICS: AudioCorrelationMetrics = {
    pearsonR: 0,
    zScore: 0,
    margin: 0,
    isUniqueMatch: false,
    isImmediateLock: false,
};

const EMPTY_ALIGNMENT: SubtitleAlignmentResult = {
    offsetMs: 0,
    confidence: 0,
    segments: [],
    usedSplits: false,
};

interface Interval {
    readonly start: number;
    readonly end: number;
}

function sanitizeAndMergeIntervals(cues: readonly TimingCue[]): Interval[] {
    const valid: Interval[] = [];
    for (const cue of cues) {
        if (Number.isFinite(cue.start) && Number.isFinite(cue.end) && cue.end > cue.start) {
            valid.push({ start: cue.start, end: cue.end });
        }
    }
    if (valid.length === 0) return [];
    valid.sort((a, b) => a.start - b.start || a.end - b.end);

    const merged: Interval[] = [];
    let curStart = valid[0].start;
    let curEnd = valid[0].end;
    for (let i = 1; i < valid.length; i++) {
        if (valid[i].start <= curEnd) {
            if (valid[i].end > curEnd) curEnd = valid[i].end;
        } else {
            merged.push({ start: curStart, end: curEnd });
            curStart = valid[i].start;
            curEnd = valid[i].end;
        }
    }
    merged.push({ start: curStart, end: curEnd });
    return merged;
}

/** Extracts speech TimingCues (p >= 0.5) from continuous probability frames for session storage. */
export function speechProbabilitiesToCues(frames: readonly SpeechProbabilityFrame[]): TimingCue[] {
    if (frames.length === 0) return [];
    const sorted = [...frames].sort((a, b) => a.timeMs - b.timeMs);
    const cues: TimingCue[] = [];
    let runStart = -1;
    let lastTime = -1;

    for (const frame of sorted) {
        const isSpeech = frame.probability >= SPEECH_PROB_THRESHOLD;
        const gap = lastTime >= 0 ? frame.timeMs - lastTime : 0;

        if (isSpeech) {
            if (runStart < 0) {
                runStart = frame.timeMs;
            } else if (gap > 250) {
                cues.push({ start: runStart, end: lastTime + 32 });
                runStart = frame.timeMs;
            }
        } else if (runStart >= 0) {
            cues.push({ start: runStart, end: frame.timeMs });
            runStart = -1;
        }
        lastTime = frame.timeMs;
    }

    if (runStart >= 0 && lastTime >= runStart) {
        cues.push({ start: runStart, end: lastTime + 32 });
    }

    // Bridge tiny <120ms single-frame dips and drop <120ms blips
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

interface AudioGrid {
    readonly originMs: number;
    readonly binOffsets: Int32Array;
    readonly centered: Float64Array;
    readonly normA: number;
    readonly speechDurationMs: number;
    readonly nonSpeechDurationMs: number;
    readonly speechSegmentCount: number;
}

function buildAudioGrid(frames: readonly SpeechProbabilityFrame[]): AudioGrid | null {
    if (frames.length === 0) return null;

    let minTime = Number.POSITIVE_INFINITY;
    let maxTime = Number.NEGATIVE_INFINITY;
    for (const frame of frames) {
        if (!Number.isFinite(frame.timeMs) || !Number.isFinite(frame.probability)) continue;
        if (frame.timeMs < minTime) minTime = frame.timeMs;
        if (frame.timeMs > maxTime) maxTime = frame.timeMs;
    }
    if (!Number.isFinite(minTime) || maxTime <= minTime) return null;

    const originMs = Math.floor(minTime / FRAME_MS) * FRAME_MS;
    const totalBins = Math.ceil((maxTime - originMs) / FRAME_MS) + 1;
    const sums = new Float64Array(totalBins);
    const counts = new Uint16Array(totalBins);

    for (const frame of frames) {
        if (!Number.isFinite(frame.timeMs) || !Number.isFinite(frame.probability)) continue;
        const bin = Math.floor((frame.timeMs - originMs) / FRAME_MS);
        if (bin < 0 || bin >= totalBins) continue;
        const clamped = frame.probability < 0 ? 0 : frame.probability > 1 ? 1 : frame.probability;
        sums[bin] += clamped;
        counts[bin]++;
    }

    let validCount = 0;
    for (let i = 0; i < totalBins; i++) {
        if (counts[i] > 0) validCount++;
    }
    if (validCount < 40) return null;

    const binOffsets = new Int32Array(validCount);
    const values = new Float64Array(validCount);
    let cursor = 0;
    let mean = 0;
    let speechBins = 0;
    let nonSpeechBins = 0;
    let speechSegments = 0;
    let inSpeech = false;
    let quietGapBins = 0;

    for (let i = 0; i < totalBins; i++) {
        if (counts[i] === 0) {
            inSpeech = false;
            quietGapBins = 0;
            continue;
        }
        const p = sums[i] / counts[i];
        binOffsets[cursor] = i;
        values[cursor] = p;
        mean += p;
        cursor++;

        if (p >= SPEECH_PROB_THRESHOLD) {
            speechBins++;
            if (!inSpeech) {
                speechSegments++;
                inSpeech = true;
            }
            quietGapBins = 0;
        } else {
            if (p < NON_SPEECH_PROB_THRESHOLD) nonSpeechBins++;
            if (inSpeech) {
                quietGapBins++;
                if (quietGapBins >= 3) {
                    inSpeech = false;
                }
            }
        }
    }

    mean /= validCount;
    const centered = new Float64Array(validCount);
    let sumSq = 0;
    for (let i = 0; i < validCount; i++) {
        const d = values[i] - mean;
        centered[i] = d;
        sumSq += d * d;
    }

    const normA = Math.sqrt(sumSq);
    if (normA < 1e-6) return null;

    return {
        originMs,
        binOffsets,
        centered,
        normA,
        speechDurationMs: speechBins * FRAME_MS,
        nonSpeechDurationMs: nonSpeechBins * FRAME_MS,
        speechSegmentCount: speechSegments,
    };
}

interface SubTimeline {
    readonly originMs: number;
    readonly bins: Uint8Array;
}

function buildSubtitleTimeline(merged: readonly Interval[]): SubTimeline | null {
    if (merged.length === 0) return null;
    const originMs = Math.floor(merged[0].start / FRAME_MS) * FRAME_MS;
    const maxEndMs = merged[merged.length - 1].end;
    const len = Math.ceil((maxEndMs - originMs) / FRAME_MS) + 2;
    const bins = new Uint8Array(len);

    for (const interval of merged) {
        const s = Math.max(0, Math.floor((interval.start - originMs) / FRAME_MS));
        const e = Math.min(len, Math.ceil((interval.end - originMs) / FRAME_MS));
        for (let i = s; i < e; i++) {
            bins[i] = 1;
        }
    }

    return { originMs, bins };
}

interface PearsonSearchResult {
    readonly bestLag: number;
    readonly bestOffsetMs: number;
    readonly pearsonR: number;
    readonly zScore: number;
    readonly margin: number;
}

function searchZeroMeanPearson(grid: AudioGrid, subTimeline: SubTimeline, maxOffsetMs: number): PearsonSearchResult {
    const maxLag = Math.ceil(maxOffsetMs / FRAME_MS);
    const n = grid.binOffsets.length;
    const subBins = subTimeline.bins;
    const subLen = subBins.length;
    const originDiffBins = Math.round((grid.originMs - subTimeline.originMs) / FRAME_MS);
    const minActive = Math.max(3, Math.floor(n * 0.04));
    const maxActive = Math.floor(n * 0.96);

    const lagCount = maxLag * 2 + 1;
    const scores = new Float64Array(lagCount);
    const evaluated = new Uint8Array(lagCount);

    let bestLag = 0;
    let bestR = Number.NEGATIVE_INFINITY;
    let evaluatedCount = 0;

    // Positive lag => subtitle shifts forward by (+lag * FRAME_MS),
    // so video time `t` matches subtitle original time `t - lag * FRAME_MS`.
    for (let lag = -maxLag; lag <= maxLag; lag++) {
        let dot = 0;
        let activeCount = 0;
        const baseShift = originDiffBins - lag;

        for (let i = 0; i < n; i++) {
            const subIdx = grid.binOffsets[i] + baseShift;
            if (subIdx >= 0 && subIdx < subLen && subBins[subIdx] === 1) {
                dot += grid.centered[i];
                activeCount++;
            }
        }

        const idx = lag + maxLag;
        if (activeCount < minActive || activeCount > maxActive) {
            scores[idx] = 0;
            continue;
        }

        const normS = Math.sqrt((activeCount * (n - activeCount)) / n);
        const r = normS > 1e-9 ? dot / (grid.normA * normS) : 0;
        scores[idx] = r;
        evaluated[idx] = 1;
        evaluatedCount++;

        if (r > bestR || (r === bestR && Math.abs(lag) < Math.abs(bestLag))) {
            bestR = r;
            bestLag = lag;
        }
    }

    if (evaluatedCount === 0 || !Number.isFinite(bestR)) {
        return { bestLag: 0, bestOffsetMs: 0, pearsonR: 0, zScore: 0, margin: 0 };
    }

    const exclLag = Math.ceil(BACKGROUND_EXCLUSION_MS / FRAME_MS);
    const sepLag = Math.ceil(DISTINCT_PEAK_SEPARATION_MS / FRAME_MS);

    let bgSum = 0;
    let bgCount = 0;
    let secondBestR = Number.NEGATIVE_INFINITY;

    for (let lag = -maxLag; lag <= maxLag; lag++) {
        const idx = lag + maxLag;
        if (evaluated[idx] === 0) continue;
        const dist = Math.abs(lag - bestLag);
        const r = scores[idx];
        if (dist >= exclLag) {
            bgSum += r;
            bgCount++;
        }
        if (dist >= sepLag && r > secondBestR) {
            secondBestR = r;
        }
    }

    let zScore = 0;
    if (bgCount > 5) {
        const bgMean = bgSum / bgCount;
        let bgVarSum = 0;
        for (let lag = -maxLag; lag <= maxLag; lag++) {
            const idx = lag + maxLag;
            if (evaluated[idx] === 0 || Math.abs(lag - bestLag) < exclLag) continue;
            const d = scores[idx] - bgMean;
            bgVarSum += d * d;
        }
        const bgStd = Math.sqrt(bgVarSum / bgCount);
        zScore = bgStd > 1e-6 ? (bestR - bgMean) / bgStd : 0;
    }

    const margin = Number.isFinite(secondBestR) ? bestR - secondBestR : bestR;
    return {
        bestLag,
        bestOffsetMs: bestLag * FRAME_MS,
        pearsonR: bestR,
        zScore,
        margin,
    };
}

function isTimeInIntervals(merged: readonly Interval[], t: number): boolean {
    let lo = 0;
    let hi = merged.length - 1;
    while (lo <= hi) {
        const mid = (lo + hi) >>> 1;
        const interval = merged[mid];
        if (t < interval.start) {
            hi = mid - 1;
        } else if (t >= interval.end) {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    return false;
}

function refinePearsonOffset(
    frames: readonly SpeechProbabilityFrame[],
    mergedSubtitles: readonly Interval[],
    coarseOffsetMs: number
): { offsetMs: number; pearsonR: number } {
    const validFrames = frames.filter((f) => Number.isFinite(f.timeMs) && Number.isFinite(f.probability));
    const n = validFrames.length;
    if (n === 0 || mergedSubtitles.length === 0) {
        return { offsetMs: coarseOffsetMs, pearsonR: 0 };
    }

    let meanA = 0;
    for (let i = 0; i < n; i++) meanA += validFrames[i].probability;
    meanA /= n;

    const centered = new Float64Array(n);
    let sumSq = 0;
    for (let i = 0; i < n; i++) {
        const d = validFrames[i].probability - meanA;
        centered[i] = d;
        sumSq += d * d;
    }
    const normA = Math.sqrt(sumSq);
    if (normA < 1e-6) return { offsetMs: coarseOffsetMs, pearsonR: 0 };

    let bestOffset = coarseOffsetMs;
    let bestR = Number.NEGATIVE_INFINITY;

    for (let delta = -FINE_RADIUS_MS; delta <= FINE_RADIUS_MS; delta += FINE_STEP_MS) {
        const candidateOffset = coarseOffsetMs + delta;
        let dot = 0;
        let activeCount = 0;

        for (let i = 0; i < n; i++) {
            // Check midpoint of the 32ms frame shifted back into original subtitle time
            const subTime = validFrames[i].timeMs + 16 - candidateOffset;
            if (isTimeInIntervals(mergedSubtitles, subTime)) {
                dot += centered[i];
                activeCount++;
            }
        }

        if (activeCount === 0 || activeCount === n) continue;
        const normS = Math.sqrt((activeCount * (n - activeCount)) / n);
        const r = normS > 1e-9 ? dot / (normA * normS) : 0;

        if (r > bestR || (r === bestR && Math.abs(candidateOffset) < Math.abs(bestOffset))) {
            bestR = r;
            bestOffset = candidateOffset;
        }
    }

    return {
        offsetMs: bestOffset,
        pearsonR: Number.isFinite(bestR) ? bestR : 0,
    };
}

/**
 * Aligns a primary subtitle track against continuous neural VAD speech probabilities
 * using zero-mean Pearson cross-correlation, peak-uniqueness Z-score verification,
 * and a two-tier (±60 s primary, ±180 s strict fallback) search window.
 */
export function alignSubtitlesToSpeechProbabilities(
    primaryCues: readonly TimingCue[],
    frames: readonly SpeechProbabilityFrame[],
    options: AlignSpeechProbabilitiesOptions = {}
): AudioAlignmentEvaluation {
    const minSpeechMs = options.minSpeechMs ?? DEFAULT_MIN_SPEECH_MS;
    const minNonSpeechMs = options.minNonSpeechMs ?? DEFAULT_MIN_NON_SPEECH_MS;
    const minSpeechSegments = options.minSpeechSegments ?? DEFAULT_MIN_SPEECH_SEGMENTS;
    const primaryMaxOffsetMs = options.primaryMaxOffsetMs ?? DEFAULT_PRIMARY_MAX_OFFSET_MS;
    const wideMaxOffsetMs = options.wideMaxOffsetMs ?? DEFAULT_WIDE_MAX_OFFSET_MS;

    const grid = buildAudioGrid(frames);
    const mergedSubtitles = sanitizeAndMergeIntervals(primaryCues);
    const subTimeline = buildSubtitleTimeline(mergedSubtitles);

    if (!grid || !subTimeline) {
        return {
            ready: false,
            speechDurationMs: grid?.speechDurationMs ?? 0,
            nonSpeechDurationMs: grid?.nonSpeechDurationMs ?? 0,
            speechSegmentCount: grid?.speechSegmentCount ?? 0,
            speechCues: [],
            metrics: EMPTY_METRICS,
            result: EMPTY_ALIGNMENT,
        };
    }

    const speechCues = speechProbabilitiesToCues(frames);
    if (
        grid.speechDurationMs < minSpeechMs ||
        grid.nonSpeechDurationMs < minNonSpeechMs ||
        grid.speechSegmentCount < minSpeechSegments
    ) {
        return {
            ready: false,
            speechDurationMs: grid.speechDurationMs,
            nonSpeechDurationMs: grid.nonSpeechDurationMs,
            speechSegmentCount: grid.speechSegmentCount,
            speechCues,
            metrics: EMPTY_METRICS,
            result: EMPTY_ALIGNMENT,
        };
    }

    // Tier 1: ±60 s search
    const tier1 = searchZeroMeanPearson(grid, subTimeline, primaryMaxOffsetMs);
    const tier1Unique =
        tier1.pearsonR >= TIER1_MIN_R && tier1.zScore >= TIER1_MIN_Z && tier1.margin >= TIER1_MIN_MARGIN;
    const tier1Immediate =
        tier1.pearsonR >= TIER1_IMMEDIATE_R &&
        tier1.zScore >= TIER1_IMMEDIATE_Z &&
        tier1.margin >= TIER1_IMMEDIATE_MARGIN;

    let chosen = tier1;
    let isUniqueMatch = tier1Unique;
    let isImmediateLock = tier1Immediate;

    // Tier 2: ±180 s fallback ONLY if Tier 1 did not find a unique peak
    if (!tier1Unique && wideMaxOffsetMs > primaryMaxOffsetMs) {
        const tier2 = searchZeroMeanPearson(grid, subTimeline, wideMaxOffsetMs);
        const tier2Unique =
            tier2.pearsonR >= TIER2_MIN_R && tier2.zScore >= TIER2_MIN_Z && tier2.margin >= TIER2_MIN_MARGIN;
        const tier2Immediate =
            tier2.pearsonR >= TIER2_IMMEDIATE_R &&
            tier2.zScore >= TIER2_IMMEDIATE_Z &&
            tier2.margin >= TIER2_IMMEDIATE_MARGIN;

        if (tier2Unique) {
            chosen = tier2;
            isUniqueMatch = true;
            isImmediateLock = tier2Immediate;
        }
    }

    const refined = refinePearsonOffset(frames, mergedSubtitles, chosen.bestOffsetMs);
    const finalR = Math.max(chosen.pearsonR, refined.pearsonR);
    const confidence = isUniqueMatch ? Math.max(0, Math.min(1, finalR)) : 0;

    const metrics: AudioCorrelationMetrics = {
        pearsonR: finalR,
        zScore: chosen.zScore,
        margin: chosen.margin,
        isUniqueMatch,
        isImmediateLock,
    };

    const result: SubtitleAlignmentResult = isUniqueMatch
        ? {
              offsetMs: refined.offsetMs,
              confidence,
              segments: [
                  {
                      fromOriginalMs: null,
                      toOriginalMs: null,
                      cueCount: primaryCues.length,
                      offsetMs: refined.offsetMs,
                      confidence,
                  },
              ],
              usedSplits: false,
          }
        : EMPTY_ALIGNMENT;

    return {
        ready: true,
        speechDurationMs: grid.speechDurationMs,
        nonSpeechDurationMs: grid.nonSpeechDurationMs,
        speechSegmentCount: grid.speechSegmentCount,
        speechCues,
        metrics,
        result,
    };
}

/** Returns true when two consecutive evaluations agree on a unique offset within ±160 ms. */
export function isAudioAlignmentStable(
    previous: AudioAlignmentEvaluation | undefined,
    current: AudioAlignmentEvaluation
): boolean {
    if (!previous || !previous.metrics.isUniqueMatch || !current.metrics.isUniqueMatch) {
        return false;
    }
    return Math.abs(previous.result.offsetMs - current.result.offsetMs) <= STABLE_OFFSET_TOLERANCE_MS;
}
