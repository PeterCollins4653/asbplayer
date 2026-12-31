import { alignSubtitles } from '@project/common/subtitle-sync/align';
import type { SubtitleAlignmentResult, TimingCue } from '@project/common/subtitle-sync/align';

export interface AudioFeatureFrame {
    /** Video media timestamp (ms) when this frame was sampled. */
    readonly timeMs: number;
    /** Mean linear power inside the 300–3400 Hz speech band. */
    readonly voiceBandEnergy: number;
    /** Ratio of 300–3400 Hz power to total audible band (60–8000 Hz) power, in [0, 1]. */
    readonly voiceBandRatio: number;
    /** Normalized positive spectral flux inside 300–3400 Hz relative to the previous frame. */
    readonly voiceFlux: number;
    /** Wiener spectral flatness inside 300–3400 Hz, in [0, 1] (near 1 = broadband noise). */
    readonly flatness: number;
}

export interface SpeechDetectionResult {
    readonly segments: TimingCue[];
    readonly speechDurationMs: number;
    /** True when the captured audio appears completely silent (e.g., DRM-zeroed or muted capture). */
    readonly isSilent: boolean;
}

export interface AudioAlignmentEvaluation {
    readonly ready: boolean;
    readonly isSilent: boolean;
    readonly speechDurationMs: number;
    readonly speechCues: readonly TimingCue[];
    readonly result: SubtitleAlignmentResult;
}

export interface AlignAudioOptions {
    /** Minimum accumulated detected speech duration (ms) before correlating. Default: 12_000 (12s). */
    readonly minSpeechMs?: number;
    /** Minimum number of distinct speech segments before correlating. Default: 5. */
    readonly minSpeechSegments?: number;
    /** Maximum constant offset search range (ms). Default: 300_000 (±5 min). */
    readonly maxOffsetMs?: number;
}

const VOICE_MIN_HZ = 300;
const VOICE_MAX_HZ = 3400;
const AUDIBLE_MIN_HZ = 60;
const AUDIBLE_MAX_HZ = 8000;
const SILENCE_ENERGY_EPSILON = 1e-7;
const DEFAULT_FRAME_MS = 50;
const MAX_CONTIGUOUS_GAP_MS = 1000;
const MIN_CHUNK_FRAMES = 8;
const MODULATION_HALF_WINDOW = 4; // ±200ms around each 50ms frame (400ms syllabic window)
const ENTER_THRESHOLD = 0.42;
const STAY_THRESHOLD = 0.28;
const HANGOVER_FRAMES = 3;
const MAX_BRIDGE_GAP_MS = 250;
const MIN_SPEECH_BURST_MS = 160;
const DEFAULT_MIN_SPEECH_MS = 12_000;
const DEFAULT_MIN_SPEECH_SEGMENTS = 5;
const STABLE_CONFIDENCE_THRESHOLD = 0.5;
const STABLE_OFFSET_TOLERANCE_MS = 160;

const EMPTY_ALIGNMENT: SubtitleAlignmentResult = {
    offsetMs: 0,
    confidence: 0,
    segments: [],
    usedSplits: false,
};

function clamp01(value: number): number {
    return value < 0 ? 0 : value > 1 ? 1 : value;
}

function percentile(sorted: readonly number[], p: number): number {
    if (sorted.length === 0) return 0;
    const idx = Math.max(0, Math.min(sorted.length - 1, Math.floor(sorted.length * p)));
    return sorted[idx];
}

/**
 * Extracts compact speech-band acoustic features from an AnalyserNode FFT frequency frame (dB).
 * Returns the feature frame alongside linear voice-band magnitudes to pass into the next call.
 */
export function extractAudioFeatures(
    magnitudesDb: Float32Array,
    prevVoiceLinear: Float32Array | null,
    sampleRate: number,
    fftSize: number,
    timeMs: number
): { frame: AudioFeatureFrame; voiceLinear: Float32Array } {
    const binHz = sampleRate / fftSize;
    const binCount = magnitudesDb.length;

    const totalStart = Math.max(1, Math.floor(AUDIBLE_MIN_HZ / binHz));
    const totalEnd = Math.min(binCount - 1, Math.ceil(AUDIBLE_MAX_HZ / binHz));
    const voiceStart = Math.max(totalStart, Math.floor(VOICE_MIN_HZ / binHz));
    const voiceEnd = Math.min(totalEnd, Math.ceil(VOICE_MAX_HZ / binHz));

    const voiceBinCount = Math.max(1, voiceEnd - voiceStart + 1);
    const voiceLinear = new Float32Array(voiceBinCount);

    let totalPowerSum = 0;
    let voicePowerSum = 0;
    let voiceLogPowerSum = 0;
    let voiceMagSum = 0;
    let fluxSum = 0;

    for (let k = totalStart; k <= totalEnd; k++) {
        const db = magnitudesDb[k];
        const power = Number.isFinite(db) && db > -140 ? Math.pow(10, db / 10) : 0;
        totalPowerSum += power;

        if (k >= voiceStart && k <= voiceEnd) {
            const vIdx = k - voiceStart;
            const mag = Math.sqrt(power);
            voiceLinear[vIdx] = mag;
            voicePowerSum += power;
            voiceMagSum += mag;
            voiceLogPowerSum += Math.log(power + 1e-12);

            if (prevVoiceLinear && prevVoiceLinear.length === voiceBinCount) {
                const diff = mag - prevVoiceLinear[vIdx];
                if (diff > 0) fluxSum += diff;
            }
        }
    }

    const voiceBandEnergy = voicePowerSum / voiceBinCount;
    const voiceBandRatio = totalPowerSum > 1e-12 ? clamp01(voicePowerSum / totalPowerSum) : 0;
    const voiceFlux = voiceMagSum > 1e-9 ? clamp01(fluxSum / voiceMagSum) : 0;

    const geoMean = Math.exp(voiceLogPowerSum / voiceBinCount);
    const flatness = voiceBandEnergy > 1e-12 ? clamp01(geoMean / (voiceBandEnergy + 1e-12)) : 1;

    return {
        frame: {
            timeMs,
            voiceBandEnergy,
            voiceBandRatio,
            voiceFlux,
            flatness,
        },
        voiceLinear,
    };
}

/**
 * Converts a chronological sequence of 50 ms AudioFeatureFrames into speech-activity TimingCues.
 * Automatically ignores silence, pauses, sub-bass rumble, broadband noise, and steady drones.
 */
export function detectSpeechSegments(frames: readonly AudioFeatureFrame[]): SpeechDetectionResult {
    if (frames.length === 0) {
        return { segments: [], speechDurationMs: 0, isSilent: true };
    }

    let peakVoiceEnergy = 0;
    for (const frame of frames) {
        if (frame.voiceBandEnergy > peakVoiceEnergy) peakVoiceEnergy = frame.voiceBandEnergy;
    }

    if (peakVoiceEnergy < SILENCE_ENERGY_EPSILON) {
        return { segments: [], speechDurationMs: 0, isSilent: true };
    }

    // Split into contiguous playback chunks across pauses / seek jumps.
    const chunks: AudioFeatureFrame[][] = [];
    let currentChunk: AudioFeatureFrame[] = [frames[0]];
    for (let i = 1; i < frames.length; i++) {
        const dt = frames[i].timeMs - frames[i - 1].timeMs;
        if (dt < 0 || dt > MAX_CONTIGUOUS_GAP_MS) {
            if (currentChunk.length >= MIN_CHUNK_FRAMES) chunks.push(currentChunk);
            currentChunk = [frames[i]];
        } else {
            currentChunk.push(frames[i]);
        }
    }
    if (currentChunk.length >= MIN_CHUNK_FRAMES) chunks.push(currentChunk);

    if (chunks.length === 0) {
        return { segments: [], speechDurationMs: 0, isSilent: false };
    }

    // Compute adaptive noise floor and speech peak across all valid frames.
    const allLogEnergies: number[] = [];
    for (const chunk of chunks) {
        for (const frame of chunk) {
            allLogEnergies.push(Math.log10(Math.max(frame.voiceBandEnergy, 1e-12)));
        }
    }
    const sortedLogE = [...allLogEnergies].sort((a, b) => a - b);
    const noiseFloor = percentile(sortedLogE, 0.15);
    const speechPeak = percentile(sortedLogE, 0.9);
    const dynamicRange = speechPeak - noiseFloor;

    // A nearly flat signal (e.g., constant drone or pure continuous loud music with no pauses) has tiny dynamic range.
    const dynamicRangeScale = clamp01((dynamicRange - 0.15) / 0.5);
    if (dynamicRangeScale <= 0.05) {
        return { segments: [], speechDurationMs: 0, isSilent: false };
    }

    const segments: TimingCue[] = [];

    for (const chunk of chunks) {
        const n = chunk.length;
        const logE = new Float64Array(n);
        for (let i = 0; i < n; i++) {
            logE[i] = Math.log10(Math.max(chunk[i].voiceBandEnergy, 1e-12));
        }

        const scores = new Float64Array(n);
        for (let i = 0; i < n; i++) {
            const frame = chunk[i];
            const normEnergy = clamp01((logE[i] - noiseFloor) / Math.max(0.6, dynamicRange));

            // 400 ms local syllabic modulation (std dev of log voice-band energy)
            const wStart = Math.max(0, i - MODULATION_HALF_WINDOW);
            const wEnd = Math.min(n - 1, i + MODULATION_HALF_WINDOW);
            let mean = 0;
            const wLen = wEnd - wStart + 1;
            for (let j = wStart; j <= wEnd; j++) mean += logE[j];
            mean /= wLen;
            let variance = 0;
            for (let j = wStart; j <= wEnd; j++) {
                const d = logE[j] - mean;
                variance += d * d;
            }
            const energyMod = clamp01(Math.sqrt(variance / wLen) / 0.55);
            const fluxMod = clamp01(frame.voiceFlux * 3.0);
            const syllabicMod = 0.6 * energyMod + 0.4 * fluxMod;

            const voiceRatioFactor = clamp01((frame.voiceBandRatio - 0.15) / 0.45);
            const flatnessPenalty = frame.flatness > 0.72 ? clamp01(1 - (frame.flatness - 0.72) / 0.25) : 1;

            scores[i] =
                normEnergy * (0.45 + 0.35 * voiceRatioFactor + 0.2 * syllabicMod) * flatnessPenalty * dynamicRangeScale;
        }

        // Hysteresis thresholding with brief hangover
        const active = new Uint8Array(n);
        let inSpeech = false;
        let hangover = 0;
        for (let i = 0; i < n; i++) {
            if (!inSpeech) {
                if (scores[i] >= ENTER_THRESHOLD) {
                    inSpeech = true;
                    hangover = HANGOVER_FRAMES;
                    active[i] = 1;
                }
            } else {
                if (scores[i] >= STAY_THRESHOLD) {
                    hangover = HANGOVER_FRAMES;
                    active[i] = 1;
                } else if (hangover > 0) {
                    hangover--;
                    active[i] = 1;
                } else {
                    inSpeech = false;
                }
            }
        }

        // Extract runs, bridging short intra-word pauses and dropping tiny transient clicks.
        const rawSegments: TimingCue[] = [];
        let runStart = -1;
        for (let i = 0; i <= n; i++) {
            if (i < n && active[i] === 1) {
                if (runStart < 0) runStart = i;
            } else if (runStart >= 0) {
                const startMs = chunk[runStart].timeMs;
                const endMs = chunk[i - 1].timeMs + DEFAULT_FRAME_MS;
                rawSegments.push({ start: startMs, end: endMs });
                runStart = -1;
            }
        }

        const bridged: TimingCue[] = [];
        for (const seg of rawSegments) {
            const prev = bridged[bridged.length - 1];
            if (prev && seg.start - prev.end <= MAX_BRIDGE_GAP_MS) {
                bridged[bridged.length - 1] = { start: prev.start, end: seg.end };
            } else {
                bridged.push(seg);
            }
        }

        for (const seg of bridged) {
            if (seg.end - seg.start >= MIN_SPEECH_BURST_MS) {
                segments.push(seg);
            }
        }
    }

    let speechDurationMs = 0;
    for (const seg of segments) {
        speechDurationMs += seg.end - seg.start;
    }

    return { segments, speechDurationMs, isSilent: false };
}

/**
 * Evaluates accumulated audio feature frames against a primary subtitle track.
 * Waits until enough actual speech has been heard (skipping silent intros/music),
 * then runs constant-offset alignment via `alignSubtitles`.
 */
export function alignSubtitlesToAudioFrames(
    primaryCues: readonly TimingCue[],
    frames: readonly AudioFeatureFrame[],
    options: AlignAudioOptions = {}
): AudioAlignmentEvaluation {
    const minSpeechMs = options.minSpeechMs ?? DEFAULT_MIN_SPEECH_MS;
    const minSpeechSegments = options.minSpeechSegments ?? DEFAULT_MIN_SPEECH_SEGMENTS;

    const detection = detectSpeechSegments(frames);
    if (detection.isSilent) {
        return {
            ready: false,
            isSilent: true,
            speechDurationMs: 0,
            speechCues: [],
            result: EMPTY_ALIGNMENT,
        };
    }

    if (detection.speechDurationMs < minSpeechMs || detection.segments.length < minSpeechSegments) {
        return {
            ready: false,
            isSilent: false,
            speechDurationMs: detection.speechDurationMs,
            speechCues: detection.segments,
            result: EMPTY_ALIGNMENT,
        };
    }

    const result = alignSubtitles(primaryCues, detection.segments, {
        mode: 'constant',
        maxOffsetMs: options.maxOffsetMs,
    });

    return {
        ready: true,
        isSilent: false,
        speechDurationMs: detection.speechDurationMs,
        speechCues: detection.segments,
        result,
    };
}

/** Returns true when two consecutive progressive audio-sync checks agree with solid confidence. */
export function isAudioAlignmentStable(
    previous: SubtitleAlignmentResult | undefined,
    current: SubtitleAlignmentResult
): boolean {
    if (!previous) return false;
    return (
        previous.confidence >= STABLE_CONFIDENCE_THRESHOLD &&
        current.confidence >= STABLE_CONFIDENCE_THRESHOLD &&
        Math.abs(previous.offsetMs - current.offsetMs) <= STABLE_OFFSET_TOLERANCE_MS
    );
}
