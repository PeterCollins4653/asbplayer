export type AlignmentMode = 'auto' | 'constant';
export type SubtitleSyncOverlayMode = AlignmentMode | 'none';
export type SubtitleSyncSource = 'subtitle' | 'audio';

export interface TimingCue {
    readonly start: number;
    readonly end: number;
}

export interface AlignmentSegment {
    /** Inclusive original-time start (ms) for cues assigned to this segment (null for the first segment). */
    readonly fromOriginalMs: number | null;
    /** Exclusive original-time end (ms) for cues assigned to this segment (null for the last segment). */
    readonly toOriginalMs: number | null;
    /** Number of primary cues covered by this segment. */
    readonly cueCount: number;
    /** Milliseconds to add to cue timings in this segment. */
    readonly offsetMs: number;
    /** Overlap confidence for this segment in [0, 1]. */
    readonly confidence: number;
}

export interface SubtitleAlignmentResult {
    /** Dominant offset (ms) to add to the primary track. Matches segments[0].offsetMs for constant offsets. */
    readonly offsetMs: number;
    /** Overall alignment confidence (Jaccard overlap) in [0, 1]. */
    readonly confidence: number;
    /** Piecewise alignment segments (length 1 for constant offset, >1 when mid-episode splits are detected). */
    readonly segments: readonly AlignmentSegment[];
    /** True when piecewise split alignment was selected over a single constant offset. */
    readonly usedSplits: boolean;
}

export interface AlignSubtitlesOptions {
    /** 'auto' detects mid-episode cuts/shifts if present; 'constant' enforces a single global offset. */
    readonly mode?: AlignmentMode;
    /** Maximum search offset in either direction (ms). Defaults to ±5 minutes. */
    readonly maxOffsetMs?: number;
}

/** Coarse timeline frame width in ms for bit-packed cross-correlation. */
const COARSE_FRAME_MS = 100;
/** Fine refinement step in ms around coarse peaks. */
const FINE_STEP_MS = 20;
/** Fine refinement search radius in ms around the coarse peak. */
const FINE_RADIUS_MS = 160;
/** Default maximum offset search window (±5 minutes). */
const DEFAULT_MAX_OFFSET_MS = 300_000;
/** Local window search radius around global offset when searching for splits (±2 minutes). */
const LOCAL_SPLIT_SEARCH_RADIUS_MS = 120_000;
/** Minimum valid cues required in each track to attempt alignment. */
const MIN_CUES = 3;
/** Minimum primary cues required before attempting piecewise split detection. */
const MIN_CUES_FOR_SPLITS = 16;
/** Target number of primary cues per window during candidate split discovery. */
const WINDOW_TARGET_CUES = 40;
/** Minimum cues in a discovery window. */
const WINDOW_MIN_CUES = 15;
/** Maximum number of distinct candidate offsets evaluated by split DP. */
const MAX_CANDIDATE_OFFSETS = 16;
/** Candidate offsets within this threshold (ms) are clustered together. */
const CANDIDATE_CLUSTER_MS = 250;
/** Split penalty in cue-overlap units (~8 full matched cues needed to justify a cut). */
const SPLIT_PENALTY = 8.0;
/** Minimum cues required in a non-merged segment. */
const MIN_SEGMENT_CUES = 5;
/** Minimum confidence gain over constant offset required to accept piecewise splits. */
const MIN_SPLIT_CONFIDENCE_GAIN = 0.03;
/** Onset proximity tolerance (ms) used as a light tie-breaker during fine refinement. */
const ONSET_TOLERANCE_MS = 120;
/** Weight of onset alignment during fine refinement (keeps Jaccard dominant). */
const ONSET_TIEBREAKER_WEIGHT = 0.05;

interface Interval {
    readonly start: number;
    readonly end: number;
}

interface BitTimeline {
    readonly bits: Uint32Array;
    readonly prefixSum: Int32Array;
    readonly frameCount: number;
    readonly totalActive: number;
}

function popcount32(x: number): number {
    x = x - ((x >>> 1) & 0x55555555);
    x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
    return (((x + (x >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

function sanitizeAndSortCues(cues: readonly TimingCue[]): Interval[] {
    const valid: Interval[] = [];
    for (const cue of cues) {
        if (Number.isFinite(cue.start) && Number.isFinite(cue.end) && cue.end > cue.start) {
            valid.push({ start: cue.start, end: cue.end });
        }
    }
    valid.sort((a, b) => a.start - b.start || a.end - b.end);
    return valid;
}

function mergeIntervals(sorted: readonly Interval[]): Interval[] {
    if (sorted.length === 0) return [];
    const merged: Interval[] = [];
    let currentStart = sorted[0].start;
    let currentEnd = sorted[0].end;

    for (let i = 1; i < sorted.length; i++) {
        const next = sorted[i];
        if (next.start <= currentEnd) {
            if (next.end > currentEnd) currentEnd = next.end;
        } else {
            merged.push({ start: currentStart, end: currentEnd });
            currentStart = next.start;
            currentEnd = next.end;
        }
    }
    merged.push({ start: currentStart, end: currentEnd });
    return merged;
}

function totalDuration(intervals: readonly Interval[]): number {
    let total = 0;
    for (const interval of intervals) {
        total += interval.end - interval.start;
    }
    return total;
}

function buildBitTimeline(intervals: readonly Interval[], originMs: number, frameCount: number): BitTimeline {
    const wordCount = Math.ceil(frameCount / 32);
    const bits = new Uint32Array(wordCount);

    for (const { start, end } of intervals) {
        const startFrame = Math.max(0, Math.floor((start - originMs) / COARSE_FRAME_MS));
        const endFrame = Math.min(frameCount, Math.ceil((end - originMs) / COARSE_FRAME_MS));

        for (let f = startFrame; f < endFrame; f++) {
            bits[f >>> 5] |= 1 << (f & 31);
        }
    }

    const prefixSum = new Int32Array(frameCount + 1);
    let running = 0;
    for (let f = 0; f < frameCount; f++) {
        if ((bits[f >>> 5] & (1 << (f & 31))) !== 0) {
            running++;
        }
        prefixSum[f + 1] = running;
    }

    return { bits, prefixSum, frameCount, totalActive: running };
}

function activeInFrameRange(timeline: BitTimeline, startFrame: number, endFrame: number): number {
    const clampedStart = Math.max(0, Math.min(timeline.frameCount, startFrame));
    const clampedEnd = Math.max(clampedStart, Math.min(timeline.frameCount, endFrame));
    return timeline.prefixSum[clampedEnd] - timeline.prefixSum[clampedStart];
}

function countOverlapAtLag(
    primaryBits: Uint32Array,
    refBits: Uint32Array,
    wordCount: number,
    lag: number,
    startWord: number,
    endWord: number
): number {
    const wordShift = Math.floor(lag / 32);
    const bitShift = lag - wordShift * 32; // always in [0, 31]
    let both = 0;

    if (bitShift === 0) {
        const wStart = Math.max(startWord, -wordShift);
        const wEnd = Math.min(endWord, wordCount - wordShift);
        for (let w = wStart; w < wEnd; w++) {
            const overlap = primaryBits[w] & refBits[w + wordShift];
            if (overlap !== 0) both += popcount32(overlap);
        }
    } else {
        const invShift = 32 - bitShift;
        const wStart = Math.max(startWord, -wordShift - 1);
        const wEnd = Math.min(endWord, wordCount - wordShift);
        for (let w = wStart; w < wEnd; w++) {
            const pWord = primaryBits[w];
            if (pWord === 0) continue;
            const rw = w + wordShift;
            const low = rw >= 0 && rw < wordCount ? refBits[rw] >>> bitShift : 0;
            const high = rw + 1 >= 0 && rw + 1 < wordCount ? refBits[rw + 1] << invShift : 0;
            const overlap = pWord & ((low | high) >>> 0);
            if (overlap !== 0) both += popcount32(overlap);
        }
    }

    return both;
}

interface CoarseSearchResult {
    readonly lag: number;
    readonly offsetMs: number;
    readonly score: number;
}

function searchCoarseOffset(
    primaryTimeline: BitTimeline,
    refTimeline: BitTimeline,
    minLag: number,
    maxLag: number,
    windowStartFrame: number,
    windowEndFrame: number,
    denominatorMode: 'full' | 'primaryWindow' | 'refWindow',
    refWindowStartFrame = 0,
    refWindowEndFrame = refTimeline.frameCount
): CoarseSearchResult {
    const wordCount = primaryTimeline.bits.length;
    const startWord = Math.max(0, windowStartFrame >>> 5);
    const endWord = Math.min(wordCount, Math.ceil(windowEndFrame / 32));
    const primaryWindowActive = activeInFrameRange(primaryTimeline, windowStartFrame, windowEndFrame);

    if (primaryWindowActive === 0 || refTimeline.totalActive === 0) {
        return { lag: 0, offsetMs: 0, score: 0 };
    }

    const minOverlap = Math.max(3, Math.floor(0.15 * Math.min(primaryWindowActive, refTimeline.totalActive)));
    let bestLag = 0;
    let bestScore = 0;

    for (let lag = minLag; lag <= maxLag; lag++) {
        const both = countOverlapAtLag(primaryTimeline.bits, refTimeline.bits, wordCount, lag, startWord, endWord);
        if (both < minOverlap) continue;

        const pActive =
            denominatorMode === 'refWindow'
                ? activeInFrameRange(primaryTimeline, refWindowStartFrame - lag, refWindowEndFrame - lag)
                : primaryWindowActive;
        const rActive =
            denominatorMode === 'primaryWindow'
                ? activeInFrameRange(refTimeline, windowStartFrame + lag, windowEndFrame + lag)
                : refTimeline.totalActive;
        const denom = pActive + rActive - both;
        if (denom <= 0) continue;

        const score = both / denom;
        if (score > bestScore || (score === bestScore && Math.abs(lag) < Math.abs(bestLag))) {
            bestScore = score;
            bestLag = lag;
        }
    }

    return {
        lag: bestLag,
        offsetMs: bestLag * COARSE_FRAME_MS,
        score: bestScore,
    };
}

/** Exact overlap duration (ms) between two sorted disjoint interval arrays, with `offsetMs` added to `primary`. */
function exactOverlapDuration(
    primaryMerged: readonly Interval[],
    refMerged: readonly Interval[],
    offsetMs: number
): number {
    let i = 0;
    let j = 0;
    let overlap = 0;

    while (i < primaryMerged.length && j < refMerged.length) {
        const pStart = primaryMerged[i].start + offsetMs;
        const pEnd = primaryMerged[i].end + offsetMs;
        const rStart = refMerged[j].start;
        const rEnd = refMerged[j].end;

        const lo = pStart > rStart ? pStart : rStart;
        const hi = pEnd < rEnd ? pEnd : rEnd;
        if (hi > lo) {
            overlap += hi - lo;
        }

        if (pEnd <= rEnd) {
            i++;
        } else {
            j++;
        }
    }

    return overlap;
}

/** Exact duration of `refMerged` falling inside `[rangeStart, rangeEnd]`. */
function durationInRange(refMerged: readonly Interval[], rangeStart: number, rangeEnd: number): number {
    let lo = 0;
    let hi = refMerged.length;
    while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (refMerged[mid].end <= rangeStart) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    let total = 0;
    for (let idx = lo; idx < refMerged.length; idx++) {
        const interval = refMerged[idx];
        if (interval.start >= rangeEnd) break;
        const s = interval.start > rangeStart ? interval.start : rangeStart;
        const e = interval.end < rangeEnd ? interval.end : rangeEnd;
        if (e > s) total += e - s;
    }
    return total;
}

/** Fraction of primary cue starts that land within ONSET_TOLERANCE_MS of any reference cue start. */
function onsetMatchRate(primaryStarts: readonly number[], refStarts: readonly number[], offsetMs: number): number {
    if (primaryStarts.length === 0 || refStarts.length === 0) return 0;

    let j = 0;
    let matches = 0;

    for (let i = 0; i < primaryStarts.length; i++) {
        const target = primaryStarts[i] + offsetMs;
        while (j < refStarts.length && refStarts[j] < target - ONSET_TOLERANCE_MS) {
            j++;
        }
        if (j < refStarts.length && Math.abs(refStarts[j] - target) <= ONSET_TOLERANCE_MS) {
            matches++;
        }
    }

    return matches / primaryStarts.length;
}

function refineOffset(
    primaryCues: readonly Interval[],
    refMerged: readonly Interval[],
    refStarts: readonly number[],
    coarseOffsetMs: number,
    denominatorMode: 'full' | 'primaryWindow' | 'refWindow'
): { offsetMs: number; confidence: number } {
    const primaryMerged = mergeIntervals(primaryCues);
    const fullPrimaryDuration = totalDuration(primaryMerged);
    if (fullPrimaryDuration <= 0 || refMerged.length === 0) {
        return { offsetMs: coarseOffsetMs, confidence: 0 };
    }

    const primaryStarts = primaryCues.map((c) => c.start);
    const fullRefDuration = totalDuration(refMerged);
    const primaryWindowStart = primaryMerged[0].start;
    const primaryWindowEnd = primaryMerged[primaryMerged.length - 1].end;
    const refWindowStart = refMerged[0].start;
    const refWindowEnd = refMerged[refMerged.length - 1].end;

    let bestOffset = coarseOffsetMs;
    let bestObjective = -1;
    let bestJaccard = 0;

    for (let delta = -FINE_RADIUS_MS; delta <= FINE_RADIUS_MS; delta += FINE_STEP_MS) {
        const candidateOffset = coarseOffsetMs + delta;
        const overlap = exactOverlapDuration(primaryMerged, refMerged, candidateOffset);
        if (overlap <= 0) continue;

        const pDuration =
            denominatorMode === 'refWindow'
                ? durationInRange(primaryMerged, refWindowStart - candidateOffset, refWindowEnd - candidateOffset)
                : fullPrimaryDuration;
        const rDuration =
            denominatorMode === 'primaryWindow'
                ? durationInRange(refMerged, primaryWindowStart + candidateOffset, primaryWindowEnd + candidateOffset)
                : fullRefDuration;
        const denom = pDuration + rDuration - overlap;
        if (denom <= 0) continue;

        const jaccard = overlap / denom;
        const onset = onsetMatchRate(primaryStarts, refStarts, candidateOffset);
        const objective = jaccard + ONSET_TIEBREAKER_WEIGHT * onset;

        if (
            objective > bestObjective ||
            (objective === bestObjective && Math.abs(candidateOffset) < Math.abs(bestOffset))
        ) {
            bestObjective = objective;
            bestOffset = candidateOffset;
            bestJaccard = jaccard;
        }
    }

    return { offsetMs: bestOffset, confidence: bestJaccard };
}

/** Overlap fraction in [0, 1] of a single cue shifted by `offsetMs` against sorted disjoint `refMerged`. */
function singleCueOverlapFraction(cue: Interval, offsetMs: number, refMerged: readonly Interval[]): number {
    const start = cue.start + offsetMs;
    const end = cue.end + offsetMs;
    const duration = end - start;
    if (duration <= 0 || refMerged.length === 0) return 0;

    let lo = 0;
    let hi = refMerged.length;
    while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (refMerged[mid].end <= start) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    let overlap = 0;
    for (let idx = lo; idx < refMerged.length; idx++) {
        const ref = refMerged[idx];
        if (ref.start >= end) break;
        const s = ref.start > start ? ref.start : start;
        const e = ref.end < end ? ref.end : end;
        if (e > s) overlap += e - s;
    }

    return overlap / duration;
}

function clusterCandidateOffsets(candidates: readonly { offsetMs: number; weight: number }[]): number[] {
    const sorted = [...candidates].sort((a, b) => b.weight - a.weight);
    const clusters: { offsetMs: number; weight: number }[] = [];

    for (const candidate of sorted) {
        const existing = clusters.find((c) => Math.abs(c.offsetMs - candidate.offsetMs) <= CANDIDATE_CLUSTER_MS);
        if (existing) {
            existing.weight += candidate.weight;
        } else {
            clusters.push({ offsetMs: candidate.offsetMs, weight: candidate.weight });
        }
    }

    clusters.sort((a, b) => b.weight - a.weight);
    return clusters.slice(0, MAX_CANDIDATE_OFFSETS).map((c) => c.offsetMs);
}

interface CueRun {
    startIdx: number;
    endIdx: number; // exclusive
    offsetMs: number;
}

function runSplitDynamicProgramming(
    primaryCues: readonly Interval[],
    refMerged: readonly Interval[],
    candidateOffsets: readonly number[]
): CueRun[] {
    const n = primaryCues.length;
    const k = candidateOffsets.length;
    if (n === 0 || k === 0) return [];

    // DP tables: prevScore[c], backpointers[i * k + c]
    let prevScore = new Float64Array(k);
    let currScore = new Float64Array(k);
    const backptr = new Int16Array(n * k);

    for (let c = 0; c < k; c++) {
        prevScore[c] = singleCueOverlapFraction(primaryCues[0], candidateOffsets[c], refMerged);
        backptr[c] = c;
    }

    for (let i = 1; i < n; i++) {
        // Find global best previous state in O(K) so inner transition is O(1)
        let bestPrevIdx = 0;
        let bestPrevVal = prevScore[0];
        for (let c = 1; c < k; c++) {
            if (prevScore[c] > bestPrevVal) {
                bestPrevVal = prevScore[c];
                bestPrevIdx = c;
            }
        }

        const cue = primaryCues[i];
        const rowOffset = i * k;
        for (let c = 0; c < k; c++) {
            const stayScore = prevScore[c];
            const switchScore = bestPrevVal - SPLIT_PENALTY;
            const emit = singleCueOverlapFraction(cue, candidateOffsets[c], refMerged);

            if (switchScore > stayScore) {
                currScore[c] = switchScore + emit;
                backptr[rowOffset + c] = bestPrevIdx;
            } else {
                currScore[c] = stayScore + emit;
                backptr[rowOffset + c] = c;
            }
        }

        const tmp = prevScore;
        prevScore = currScore;
        currScore = tmp;
    }

    // Backtrack
    let bestFinal = 0;
    for (let c = 1; c < k; c++) {
        if (prevScore[c] > prevScore[bestFinal]) {
            bestFinal = c;
        }
    }

    const chosen = new Int16Array(n);
    chosen[n - 1] = bestFinal;
    for (let i = n - 1; i > 0; i--) {
        chosen[i - 1] = backptr[i * k + chosen[i]];
    }

    const runs: CueRun[] = [];
    let runStart = 0;
    for (let i = 1; i <= n; i++) {
        if (i === n || chosen[i] !== chosen[runStart]) {
            runs.push({
                startIdx: runStart,
                endIdx: i,
                offsetMs: candidateOffsets[chosen[runStart]],
            });
            runStart = i;
        }
    }

    return runs;
}

function evaluatePiecewiseConfidence(
    primaryCues: readonly Interval[],
    refMerged: readonly Interval[],
    runs: readonly CueRun[]
): number {
    const shifted: Interval[] = [];
    for (const run of runs) {
        for (let i = run.startIdx; i < run.endIdx; i++) {
            shifted.push({
                start: primaryCues[i].start + run.offsetMs,
                end: primaryCues[i].end + run.offsetMs,
            });
        }
    }
    shifted.sort((a, b) => a.start - b.start || a.end - b.end);
    const shiftedMerged = mergeIntervals(shifted);
    const overlap = exactOverlapDuration(shiftedMerged, refMerged, 0);
    const denom = totalDuration(shiftedMerged) + totalDuration(refMerged) - overlap;
    return denom > 0 ? overlap / denom : 0;
}

/**
 * Aligns a primary subtitle track to a reference subtitle track using cue timings only
 * (language-agnostic). Supports both constant-offset alignment and automatic piecewise
 * split-point alignment for mid-episode cuts, ad-breaks, or drift.
 */
export function alignSubtitles(
    primary: readonly TimingCue[],
    reference: readonly TimingCue[],
    options: AlignSubtitlesOptions = {}
): SubtitleAlignmentResult {
    const mode: AlignmentMode = options.mode ?? 'auto';
    const maxOffsetMs = options.maxOffsetMs ?? DEFAULT_MAX_OFFSET_MS;

    const primaryCues = sanitizeAndSortCues(primary);
    const refCues = sanitizeAndSortCues(reference);

    if (primaryCues.length < MIN_CUES || refCues.length < MIN_CUES) {
        return { offsetMs: 0, confidence: 0, segments: [], usedSplits: false };
    }

    const primaryMerged = mergeIntervals(primaryCues);
    const refMerged = mergeIntervals(refCues);
    const refStarts = refCues.map((c) => c.start);

    const originMs = Math.min(primaryMerged[0].start, refMerged[0].start);
    const maxEndMs = Math.max(primaryMerged[primaryMerged.length - 1].end, refMerged[refMerged.length - 1].end);
    const spanMs = maxEndMs - originMs;

    if (!Number.isFinite(spanMs) || spanMs <= 0) {
        return { offsetMs: 0, confidence: 0, segments: [], usedSplits: false };
    }

    const frameCount = Math.ceil(spanMs / COARSE_FRAME_MS) + 1;
    const primaryTimeline = buildBitTimeline(primaryMerged, originMs, frameCount);
    const refTimeline = buildBitTimeline(refMerged, originMs, frameCount);

    const maxLag = Math.min(Math.ceil(maxOffsetMs / COARSE_FRAME_MS), frameCount - 1);
    const isReferencePartial =
        refTimeline.totalActive > 0 && primaryTimeline.totalActive > refTimeline.totalActive * 2.5;
    const refStartFrame = Math.max(0, Math.floor((refMerged[0].start - originMs) / COARSE_FRAME_MS));
    const refEndFrame = Math.min(
        frameCount,
        Math.ceil((refMerged[refMerged.length - 1].end - originMs) / COARSE_FRAME_MS)
    );
    const globalDenominatorMode = isReferencePartial ? 'refWindow' : 'full';
    const globalCoarse = searchCoarseOffset(
        primaryTimeline,
        refTimeline,
        -maxLag,
        maxLag,
        0,
        frameCount,
        globalDenominatorMode,
        refStartFrame,
        refEndFrame
    );

    if (globalCoarse.score <= 0) {
        return { offsetMs: 0, confidence: 0, segments: [], usedSplits: false };
    }

    const globalRefined = refineOffset(primaryCues, refMerged, refStarts, globalCoarse.offsetMs, globalDenominatorMode);
    const constantSegment: AlignmentSegment = {
        fromOriginalMs: null,
        toOriginalMs: null,
        cueCount: primaryCues.length,
        offsetMs: globalRefined.offsetMs,
        confidence: globalRefined.confidence,
    };

    if (mode === 'constant' || primaryCues.length < MIN_CUES_FOR_SPLITS || isReferencePartial) {
        return {
            offsetMs: globalRefined.offsetMs,
            confidence: globalRefined.confidence,
            segments: [constantSegment],
            usedSplits: false,
        };
    }

    // Stage 2: Windowed candidate offset discovery + split-penalty DP
    const windowCount = Math.max(2, Math.round(primaryCues.length / WINDOW_TARGET_CUES));
    const cuesPerWindow = Math.max(WINDOW_MIN_CUES, Math.ceil(primaryCues.length / windowCount));
    const rawCandidates: { offsetMs: number; weight: number }[] = [
        { offsetMs: globalRefined.offsetMs, weight: globalRefined.confidence * 2 + 1 },
    ];

    const localRadiusLag = Math.ceil(LOCAL_SPLIT_SEARCH_RADIUS_MS / COARSE_FRAME_MS);
    const searchFullRange = globalRefined.confidence < 0.55;

    for (let startIdx = 0; startIdx < primaryCues.length; startIdx += cuesPerWindow) {
        const endIdx = Math.min(primaryCues.length, startIdx + cuesPerWindow);
        if (endIdx - startIdx < WINDOW_MIN_CUES && startIdx > 0) break;

        const wStartFrame = Math.max(0, Math.floor((primaryCues[startIdx].start - originMs) / COARSE_FRAME_MS));
        const wEndFrame = Math.min(frameCount, Math.ceil((primaryCues[endIdx - 1].end - originMs) / COARSE_FRAME_MS));

        const minLocalLag = searchFullRange ? -maxLag : Math.max(-maxLag, globalCoarse.lag - localRadiusLag);
        const maxLocalLag = searchFullRange ? maxLag : Math.min(maxLag, globalCoarse.lag + localRadiusLag);

        const localBest = searchCoarseOffset(
            primaryTimeline,
            refTimeline,
            minLocalLag,
            maxLocalLag,
            wStartFrame,
            wEndFrame,
            'primaryWindow'
        );

        if (localBest.score > 0.2) {
            rawCandidates.push({ offsetMs: localBest.offsetMs, weight: localBest.score });
        }
    }

    const candidateOffsets = clusterCandidateOffsets(rawCandidates);
    if (candidateOffsets.length <= 1) {
        return {
            offsetMs: globalRefined.offsetMs,
            confidence: globalRefined.confidence,
            segments: [constantSegment],
            usedSplits: false,
        };
    }

    let runs = runSplitDynamicProgramming(primaryCues, refMerged, candidateOffsets);

    // Absorb tiny runs into an adjacent run to prevent noisy micro-splits
    if (runs.length > 1) {
        const filtered: CueRun[] = [];
        for (let i = 0; i < runs.length; i++) {
            const run = runs[i];
            if (run.endIdx - run.startIdx < MIN_SEGMENT_CUES) {
                if (filtered.length > 0) {
                    filtered[filtered.length - 1].endIdx = run.endIdx;
                } else if (i + 1 < runs.length) {
                    runs[i + 1].startIdx = run.startIdx;
                } else {
                    filtered.push({ ...run });
                }
            } else {
                filtered.push({ ...run });
            }
        }
        runs = filtered;
    }

    // Refine each run at 20 ms precision and merge adjacent runs with nearly identical offsets
    const refinedRuns: { startIdx: number; endIdx: number; offsetMs: number; confidence: number }[] = [];
    for (const run of runs) {
        const slice = primaryCues.slice(run.startIdx, run.endIdx);
        const refined = refineOffset(slice, refMerged, refStarts, run.offsetMs, 'primaryWindow');
        const prev = refinedRuns[refinedRuns.length - 1];
        if (prev && Math.abs(prev.offsetMs - refined.offsetMs) <= CANDIDATE_CLUSTER_MS) {
            prev.endIdx = run.endIdx;
            const mergedSlice = primaryCues.slice(prev.startIdx, prev.endIdx);
            const reRefined = refineOffset(mergedSlice, refMerged, refStarts, prev.offsetMs, 'primaryWindow');
            prev.offsetMs = reRefined.offsetMs;
            prev.confidence = reRefined.confidence;
        } else {
            refinedRuns.push({
                startIdx: run.startIdx,
                endIdx: run.endIdx,
                offsetMs: refined.offsetMs,
                confidence: refined.confidence,
            });
        }
    }

    if (refinedRuns.length <= 1) {
        return {
            offsetMs: globalRefined.offsetMs,
            confidence: globalRefined.confidence,
            segments: [constantSegment],
            usedSplits: false,
        };
    }

    const piecewiseConfidence = evaluatePiecewiseConfidence(primaryCues, refMerged, refinedRuns);
    if (piecewiseConfidence < globalRefined.confidence + MIN_SPLIT_CONFIDENCE_GAIN) {
        return {
            offsetMs: globalRefined.offsetMs,
            confidence: globalRefined.confidence,
            segments: [constantSegment],
            usedSplits: false,
        };
    }

    const segments: AlignmentSegment[] = refinedRuns.map((run, idx) => {
        const fromOriginalMs =
            idx === 0 ? null : Math.round((primaryCues[run.startIdx - 1].start + primaryCues[run.startIdx].start) / 2);
        const toOriginalMs =
            idx === refinedRuns.length - 1
                ? null
                : Math.round((primaryCues[run.endIdx - 1].start + primaryCues[run.endIdx].start) / 2);
        return {
            fromOriginalMs,
            toOriginalMs,
            cueCount: run.endIdx - run.startIdx,
            offsetMs: run.offsetMs,
            confidence: run.confidence,
        };
    });

    // Report the largest segment's offset as the primary summary offset
    const dominantSegment = segments.reduce((best, seg) => (seg.cueCount > best.cueCount ? seg : best), segments[0]);

    return {
        offsetMs: dominantSegment.offsetMs,
        confidence: piecewiseConfidence,
        segments,
        usedSplits: true,
    };
}

/** Finds the offset (ms) to apply to a cue with the given original start time. */
export function offsetForOriginalTime(segments: readonly AlignmentSegment[], originalStartMs: number): number {
    if (segments.length === 0) return 0;
    if (segments.length === 1) return segments[0].offsetMs;

    for (let i = 0; i < segments.length; i++) {
        const seg = segments[i];
        const lowerBound = seg.fromOriginalMs ?? Number.NEGATIVE_INFINITY;
        const upperBound = seg.toOriginalMs ?? Number.POSITIVE_INFINITY;
        if (originalStartMs >= lowerBound && originalStartMs < upperBound) {
            return seg.offsetMs;
        }
    }

    const firstStart = segments[0].fromOriginalMs ?? Number.NEGATIVE_INFINITY;
    return originalStartMs < firstStart ? segments[0].offsetMs : segments[segments.length - 1].offsetMs;
}

/** Applies alignment segments to a single cue, clamping start >= 0 and preserving duration. */
export function shiftCueTiming(
    originalStart: number,
    originalEnd: number,
    segments: readonly AlignmentSegment[]
): { start: number; end: number } {
    const offset = offsetForOriginalTime(segments, originalStart);
    const duration = Math.max(0, originalEnd - originalStart);
    const shiftedStart = Math.max(0, originalStart + offset);
    const shiftedEnd = Math.max(shiftedStart, originalEnd + offset);
    return {
        start: shiftedStart,
        end: shiftedStart === 0 && originalStart + offset < 0 ? Math.max(shiftedStart, duration) : shiftedEnd,
    };
}
