import {
    alignSubtitlesToSpeechProbabilities,
    buildAsrAlignmentResult,
    detectSubtitleLanguage,
    isAudioAlignmentStable,
    refineOffsetWithSpeechOnsets,
    speechProbabilitiesToCues,
    SubtitlePhoneticIndex,
    UtteranceConsensusTracker,
} from '@project/common/subtitle-sync';
import type {
    AudioAlignmentEvaluation,
    SpeechProbabilityFrame,
    SubtitleAlignmentResult,
    SubtitleAsrLanguage,
    TextTimingCue,
    TimingCue,
} from '@project/common/subtitle-sync';
import type { AsrModelStatusResponse } from '@project/common';
import { asbError } from '@project/common/log';
import { v4 as uuidv4 } from 'uuid';

export type AudioSyncErrorReason = 'capture_blocked' | 'silent_stream' | 'no_match' | 'timeout';

export type AudioSyncProgress =
    | { readonly kind: 'downloading'; readonly progressPct: number }
    | { readonly kind: 'listening' }
    | { readonly kind: 'confirming'; readonly snippet?: string };

export interface AudioSyncCallbacks {
    readonly captureStream: () => Promise<MediaStream>;
    readonly getPrimaryCues: (track: number) => TextTimingCue[];
    readonly inferPcm: (sessionId: string, pcmInt16Base64: string, reset?: boolean) => Promise<number[]>;
    readonly disposeVadSession: (sessionId: string) => void;
    readonly prepareAsrModel: (language: string) => Promise<AsrModelStatusResponse>;
    readonly transcribeUtterance: (language: string, pcmInt16Base64: string) => Promise<string>;
    readonly onComplete: (track: number, result: SubtitleAlignmentResult, speechCues: readonly TimingCue[]) => void;
    readonly onError: (reason: AudioSyncErrorReason) => void;
    readonly onStateChange: (listening: boolean) => void;
    readonly onProgress?: (progress: AudioSyncProgress) => void;
}

const TARGET_SAMPLE_RATE = 16000;
const FRAME_SAMPLES = 512; // 32 ms at 16 kHz
const FRAME_MS = (FRAME_SAMPLES / TARGET_SAMPLE_RATE) * 1000; // 32 ms
const PROCESSOR_BUFFER_SIZE = 4096;
/** Batch 16 × 512-sample frames (~512 ms) per Silero VAD IPC round-trip. */
const BATCH_FRAMES = 16;
const EVAL_INTERVAL_MS = 5_000;
/** Rolling 90-second window of 32 ms probability frames (~2812 frames). */
const MAX_ROLLING_FRAMES = 2812;
/** Rolling 16-second PCM frame ring for Silero utterance slicing (~500 frames). */
const MAX_AUDIO_RING_FRAMES = 500;
/** 5 seconds of consecutive digital-zero PCM indicates DRM-silenced or muted capture. */
const SILENT_CHECK_MS = 5_000;
const DIGITAL_SILENCE_PEAK = 1e-5;
const MAX_PENDING_VAD_BATCHES = 6;
const MAX_PENDING_ASR_CLIPS = 2;

// Utterance slicer parameters
const UTTERANCE_PRE_ROLL_FRAMES = 5; // 160 ms pre-roll
const UTTERANCE_START_PROB = 0.42;
const UTTERANCE_END_PROB = 0.28;
const UTTERANCE_END_SILENCE_FRAMES = 11; // ~352 ms pause ends an utterance cleanly
const UTTERANCE_MIN_FRAMES = 56; // ~1.8 s
const UTTERANCE_MAX_FRAMES = 172; // ~5.5 s
const UTTERANCE_DIP_SEARCH_START = 118; // ~3.8 s
/** Failsafe: if Silero doesn't emit a clip for 7.5 s of audible audio, probe the last 4.5 s anyway. */
const FORCED_PROBE_INTERVAL_MS = 7_500;
const FORCED_PROBE_FRAMES = 140; // ~4.5 s

// Fallback & timeout caps
const NO_MATCH_DIALOGUE_MS = 75_000;
const NO_MATCH_MIN_SPEECH_MS = 25_000;
const MAX_ASR_ACTIVE_MS = 120_000;
const MAX_VAD_ACTIVE_MS = 180_000;
const SEEK_RESET_THRESHOLD_MS = 20_000;
const MODEL_POLL_INTERVAL_MS = 900;

interface RingAudioFrame {
    readonly timeMs: number;
    readonly samples: Float32Array;
    readonly prob: number;
}

function encodeFloat32ToInt16Base64(samples: Float32Array): string {
    const byteLength = samples.length * 2;
    const bytes = new Uint8Array(byteLength);
    const view = new DataView(bytes.buffer);
    for (let i = 0; i < samples.length; i++) {
        const clamped = samples[i] < -1 ? -1 : samples[i] > 1 ? 1 : samples[i];
        const int16 = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
        view.setInt16(i * 2, int16, true);
    }
    let binary = '';
    const chunkSize = 0x8000;
    for (let i = 0; i < bytes.length; i += chunkSize) {
        binary += String.fromCharCode(...bytes.subarray(i, Math.min(i + chunkSize, bytes.length)));
    }
    return btoa(binary);
}

/**
 * Anti-aliased area-averaging decimator from native browser hardware rate (e.g. 48 kHz / 44.1 kHz)
 * down to 16 kHz. Prevents high-frequency music/cymbals from aliasing into the speech band.
 */
function downsampleAntiAliased(input: Float32Array, fromRate: number, toRate: number): Float32Array {
    if (fromRate === toRate || input.length === 0) {
        return input;
    }
    const ratio = fromRate / toRate;
    if (ratio < 1) {
        // Rare upsampling case: simple linear interpolation
        const outLen = Math.max(1, Math.floor(input.length / ratio));
        const out = new Float32Array(outLen);
        for (let i = 0; i < outLen; i++) {
            const pos = i * ratio;
            const idx = Math.floor(pos);
            const frac = pos - idx;
            const s0 = input[idx] ?? 0;
            const s1 = input[Math.min(idx + 1, input.length - 1)] ?? s0;
            out[i] = s0 + (s1 - s0) * frac;
        }
        return out;
    }

    const outLength = Math.max(1, Math.floor(input.length / ratio));
    const output = new Float32Array(outLength);
    for (let i = 0; i < outLength; i++) {
        const start = i * ratio;
        const end = Math.min(input.length, (i + 1) * ratio);
        const startIdx = Math.floor(start);
        const endIdx = Math.min(input.length - 1, Math.floor(end));

        let sum = 0;
        let weight = 0;
        for (let j = startIdx; j <= endIdx; j++) {
            const lo = Math.max(start, j);
            const hi = Math.min(end, j + 1);
            const w = hi - lo;
            if (w > 0) {
                sum += input[j] * w;
                weight += w;
            }
        }
        output[i] = weight > 0 ? sum / weight : 0;
    }
    return output;
}

/** Normalizes an utterance PCM clip to target -18 dBFS RMS (capped at 12x gain) for quiet player volumes. */
function normalizeUtterancePcm(samples: Float32Array): Float32Array {
    let sumSq = 0;
    let peak = 0;
    for (let i = 0; i < samples.length; i++) {
        const v = samples[i];
        sumSq += v * v;
        const a = Math.abs(v);
        if (a > peak) peak = a;
    }
    if (peak < DIGITAL_SILENCE_PEAK || samples.length === 0) {
        return samples;
    }
    const rms = Math.sqrt(sumSq / samples.length);
    const targetRms = 0.12;
    const rawGain = rms > 1e-4 ? targetRms / rms : 1;
    const peakLimitGain = peak > 0 ? 0.94 / peak : 1;
    const gain = Math.max(0.5, Math.min(12.0, rawGain, peakLimitGain));
    if (Math.abs(gain - 1) < 0.08) {
        return samples;
    }
    const out = new Float32Array(samples.length);
    for (let i = 0; i < samples.length; i++) {
        const v = samples[i] * gain;
        out[i] = v < -1 ? -1 : v > 1 ? 1 : v;
    }
    return out;
}

export default class AudioSyncController {
    private readonly _video: HTMLMediaElement;
    private readonly _callbacks: AudioSyncCallbacks;

    private _listening = false;
    private _targetTrack = 0;
    private _sessionId?: string;
    private _generation = 0;
    private _audioContext?: AudioContext;
    private _sourceNode?: MediaStreamAudioSourceNode;
    private _processorNode?: ScriptProcessorNode;
    private _muteGain?: GainNode;
    private _seekListener?: () => void;
    private _modelPollTimer?: ReturnType<typeof setTimeout>;

    private _language: SubtitleAsrLanguage = 'other';
    private _phoneticIndex?: SubtitlePhoneticIndex;
    private _consensus?: UtteranceConsensusTracker;
    private _asrState: 'checking' | 'downloading' | 'ready' | 'fallback' = 'checking';

    private _pcmTail: number[] = [];
    private _batchSamples = new Float32Array(BATCH_FRAMES * FRAME_SAMPLES);
    private _batchRawSamples = new Float32Array(BATCH_FRAMES * FRAME_SAMPLES);
    private _batchTimesMs: number[] = [];
    private _batchFrameCount = 0;
    private _needsVadReset = true;
    private _pendingVadBatches = 0;
    private _vadQueue: Promise<void> = Promise.resolve();

    private _pendingAsrClips = 0;
    private _asrQueue: Promise<void> = Promise.resolve();
    private _asrUtterancesTried = 0;

    // Utterance slicer state
    private _audioRing: RingAudioFrame[] = [];
    private _inUtterance = false;
    private _utteranceFrames: RingAudioFrame[] = [];
    private _trailingSilenceFrames = 0;
    private _msSinceLastUtterance = 0;

    // Smooth AGC tracker for Silero VAD on low-volume Firefox streams
    private _agcRms = 0.08;

    private _frames: SpeechProbabilityFrame[] = [];
    private _activePlaybackMs = 0;
    private _dialogueReadySinceMs?: number;
    private _lastEvalAtMs = 0;
    private _lastVideoMs?: number;
    private _silentDurationMs = 0;
    private _sawNonSilentAudio = false;
    private _previousEvaluation?: AudioAlignmentEvaluation;
    private _bestEvaluation?: AudioAlignmentEvaluation;

    constructor(video: HTMLMediaElement, callbacks: AudioSyncCallbacks) {
        this._video = video;
        this._callbacks = callbacks;
    }

    get listening(): boolean {
        return this._listening;
    }

    get targetTrack(): number {
        return this._targetTrack;
    }

    async start(track: number): Promise<boolean> {
        this.stop({ notify: false });
        this._targetTrack = track;

        const primaryCues = this._callbacks.getPrimaryCues(track);
        if (primaryCues.length === 0) {
            this._callbacks.onError('no_match');
            return false;
        }

        let stream: MediaStream;
        try {
            stream = await this._callbacks.captureStream();
        } catch (error) {
            asbError('subtitle/audio-sync', 'Failed to capture video audio stream:', error);
            this._callbacks.onError('capture_blocked');
            return false;
        }

        if (stream.getAudioTracks().length === 0) {
            this._callbacks.onError('capture_blocked');
            return false;
        }

        try {
            // IMPORTANT: Use native hardware sampleRate (do NOT pass { sampleRate: 16000 })
            // to avoid Firefox Bug #1725336 (NotSupportedError / sample-rate mismatch with MediaStream).
            const audioContext = new AudioContext();
            if (audioContext.state === 'suspended') {
                await audioContext.resume().catch(() => undefined);
            }

            const sourceNode = audioContext.createMediaStreamSource(stream);
            const processorNode = audioContext.createScriptProcessor(PROCESSOR_BUFFER_SIZE, 1, 1);
            const muteGain = audioContext.createGain();
            muteGain.gain.value = 0;

            sourceNode.connect(processorNode);
            processorNode.connect(muteGain);
            muteGain.connect(audioContext.destination);

            this._audioContext = audioContext;
            this._sourceNode = sourceNode;
            this._processorNode = processorNode;
            this._muteGain = muteGain;
            this._sessionId = uuidv4();
            this._generation++;

            this._language = detectSubtitleLanguage(primaryCues);
            this._phoneticIndex = new SubtitlePhoneticIndex(primaryCues, this._language);
            this._consensus = new UtteranceConsensusTracker(this._language);
            this._asrState = this._language === 'ko' || this._language === 'en' ? 'checking' : 'fallback';
            this._resetWindowState();
            this._listening = true;

            processorNode.onaudioprocess = (event: AudioProcessingEvent) => {
                this._handleAudioProcess(event);
            };
            this._seekListener = () => this._handleSeek();
            this._video.addEventListener('seeked', this._seekListener);
            this._callbacks.onStateChange(true);

            if (this._asrState === 'checking') {
                void this._pollAsrModel(this._generation);
            } else {
                this._callbacks.onProgress?.({ kind: 'listening' });
            }

            return true;
        } catch (error) {
            asbError('subtitle/audio-sync', 'Failed to initialize Web Audio PCM capture:', error);
            this.stop({ notify: false });
            this._callbacks.onError('capture_blocked');
            return false;
        }
    }

    stop({ notify = true }: { notify?: boolean } = {}): void {
        const wasListening = this._listening;
        this._listening = false;
        this._generation++;

        if (this._modelPollTimer !== undefined) {
            clearTimeout(this._modelPollTimer);
            this._modelPollTimer = undefined;
        }

        const sessionId = this._sessionId;
        this._sessionId = undefined;
        if (sessionId !== undefined) {
            try {
                this._callbacks.disposeVadSession(sessionId);
            } catch {
                // ignore dispose errors during teardown
            }
        }

        if (this._seekListener) {
            this._video.removeEventListener('seeked', this._seekListener);
            this._seekListener = undefined;
        }
        if (this._processorNode) {
            this._processorNode.onaudioprocess = null;
            try {
                this._processorNode.disconnect();
            } catch {
                // ignore disconnect errors
            }
            this._processorNode = undefined;
        }
        try {
            this._sourceNode?.disconnect();
        } catch {
            // ignore disconnect errors
        }
        this._sourceNode = undefined;

        try {
            this._muteGain?.disconnect();
        } catch {
            // ignore disconnect errors
        }
        this._muteGain = undefined;

        if (this._audioContext) {
            void this._audioContext.close().catch(() => undefined);
            this._audioContext = undefined;
        }

        this._phoneticIndex = undefined;
        this._consensus = undefined;
        this._resetWindowState();

        if (notify && wasListening) {
            this._callbacks.onStateChange(false);
        }
    }

    private _resetWindowState(): void {
        this._pcmTail = [];
        this._batchTimesMs = [];
        this._batchFrameCount = 0;
        this._needsVadReset = true;
        this._audioRing = [];
        this._inUtterance = false;
        this._utteranceFrames = [];
        this._trailingSilenceFrames = 0;
        this._msSinceLastUtterance = 0;
        this._asrUtterancesTried = 0;
        this._consensus?.reset();

        this._frames = [];
        this._activePlaybackMs = 0;
        this._dialogueReadySinceMs = undefined;
        this._lastEvalAtMs = 0;
        this._lastVideoMs = undefined;
        this._silentDurationMs = 0;
        this._sawNonSilentAudio = false;
        this._previousEvaluation = undefined;
        this._bestEvaluation = undefined;
    }

    private async _pollAsrModel(generation: number): Promise<void> {
        if (!this._listening || generation !== this._generation) return;

        try {
            const status = await this._callbacks.prepareAsrModel(this._language);
            if (!this._listening || generation !== this._generation) return;

            if (status.status === 'ready') {
                this._asrState = 'ready';
                this._callbacks.onProgress?.({ kind: 'listening' });
                // If we already buffered speech while model loaded, probe immediately!
                this._maybeTriggerBufferedProbe();
                return;
            }

            if (status.status === 'downloading') {
                this._asrState = 'downloading';
                this._callbacks.onProgress?.({ kind: 'downloading', progressPct: status.progressPct });
                this._modelPollTimer = setTimeout(() => {
                    void this._pollAsrModel(generation);
                }, MODEL_POLL_INTERVAL_MS);
                return;
            }

            // Unsupported or failed download -> fall back gracefully to pure Silero VAD
            this._asrState = 'fallback';
            this._callbacks.onProgress?.({ kind: 'listening' });
        } catch (error) {
            if (!this._listening || generation !== this._generation) return;
            asbError('subtitle/audio-sync', 'ASR model preparation error; falling back to Silero VAD:', error);
            this._asrState = 'fallback';
            this._callbacks.onProgress?.({ kind: 'listening' });
        }
    }

    private _maybeTriggerBufferedProbe(): void {
        if (this._asrState !== 'ready' || this._audioRing.length < UTTERANCE_MIN_FRAMES) return;
        const recent = this._audioRing.slice(-Math.min(this._audioRing.length, FORCED_PROBE_FRAMES));
        const voicedCount = recent.filter((f) => f.prob >= 0.35).length;
        if (voicedCount >= 20) {
            this._dispatchUtterance(recent);
        }
    }

    private _handleSeek(): void {
        if (!this._listening || this._lastVideoMs === undefined) return;
        const currentMs = this._video.currentTime * 1000;
        const delta = currentMs - this._lastVideoMs;
        if (delta < -2_000 || delta > SEEK_RESET_THRESHOLD_MS) {
            this._generation++;
            this._resetWindowState();
            if (this._asrState === 'checking' || this._asrState === 'downloading') {
                void this._pollAsrModel(this._generation);
            }
        }
        this._lastVideoMs = currentMs;
    }

    private _handleAudioProcess(event: AudioProcessingEvent): void {
        if (!this._listening || !this._audioContext) return;

        if (this._video.paused || this._video.ended) {
            this._pcmTail = [];
            return;
        }

        const nowVideoMs = this._video.currentTime * 1000;
        if (!Number.isFinite(nowVideoMs)) return;

        if (this._lastVideoMs !== undefined) {
            const delta = nowVideoMs - this._lastVideoMs;
            if (delta < -2_000 || delta > SEEK_RESET_THRESHOLD_MS) {
                this._generation++;
                this._resetWindowState();
                if (this._asrState === 'checking' || this._asrState === 'downloading') {
                    void this._pollAsrModel(this._generation);
                }
            }
        }
        this._lastVideoMs = nowVideoMs;

        const rawChannel = event.inputBuffer.getChannelData(0);
        const resampled = downsampleAntiAliased(rawChannel, this._audioContext.sampleRate, TARGET_SAMPLE_RATE);

        let peakAbs = 0;
        let sumSq = 0;
        for (let i = 0; i < resampled.length; i++) {
            const v = resampled[i];
            sumSq += v * v;
            const abs = Math.abs(v);
            if (abs > peakAbs) peakAbs = abs;
            this._pcmTail.push(v);
        }

        const blockDurationMs = (resampled.length / TARGET_SAMPLE_RATE) * 1000;
        if (peakAbs >= DIGITAL_SILENCE_PEAK) {
            this._sawNonSilentAudio = true;
            this._silentDurationMs = 0;
            const blockRms = Math.sqrt(sumSq / Math.max(1, resampled.length));
            if (blockRms > 0.002) {
                const alpha = blockRms > this._agcRms ? 0.15 : 0.008;
                this._agcRms = this._agcRms * (1 - alpha) + blockRms * alpha;
            }
        } else if (!this._sawNonSilentAudio) {
            this._silentDurationMs += blockDurationMs;
            if (this._silentDurationMs >= SILENT_CHECK_MS) {
                this.stop({ notify: true });
                this._callbacks.onError('silent_stream');
                return;
            }
        }

        const vadGain = Math.max(1.0, Math.min(10.0, 0.1 / Math.max(0.01, this._agcRms)));
        const playbackRate =
            Number.isFinite(this._video.playbackRate) && this._video.playbackRate > 0 ? this._video.playbackRate : 1;

        while (this._pcmTail.length >= FRAME_SAMPLES) {
            const remainingAfter = this._pcmTail.length - FRAME_SAMPLES;
            const frameStartMs =
                nowVideoMs - ((remainingAfter + FRAME_SAMPLES) / TARGET_SAMPLE_RATE) * 1000 * playbackRate;

            const batchOffset = this._batchFrameCount * FRAME_SAMPLES;
            for (let i = 0; i < FRAME_SAMPLES; i++) {
                const raw = this._pcmTail[i];
                this._batchRawSamples[batchOffset + i] = raw;
                const boosted = raw * vadGain;
                this._batchSamples[batchOffset + i] = boosted < -1 ? -1 : boosted > 1 ? 1 : boosted;
            }
            this._pcmTail.splice(0, FRAME_SAMPLES);
            this._batchTimesMs.push(Math.max(0, frameStartMs));
            this._batchFrameCount++;

            if (this._batchFrameCount >= BATCH_FRAMES) {
                this._flushVadBatch();
            }
        }
    }

    private _flushVadBatch(): void {
        if (!this._listening || this._sessionId === undefined || this._batchFrameCount === 0) return;

        const frameCount = this._batchFrameCount;
        const vadSamplesCopy = this._batchSamples.slice(0, frameCount * FRAME_SAMPLES);
        const rawSamplesCopy = this._batchRawSamples.slice(0, frameCount * FRAME_SAMPLES);
        const timesCopy = this._batchTimesMs.slice();
        const reset = this._needsVadReset;
        this._batchFrameCount = 0;
        this._batchTimesMs = [];
        this._needsVadReset = false;

        if (this._pendingVadBatches >= MAX_PENDING_VAD_BATCHES) {
            this._needsVadReset = true;
            return;
        }

        const sessionId = this._sessionId;
        const generation = this._generation;
        const base64 = encodeFloat32ToInt16Base64(vadSamplesCopy);
        this._pendingVadBatches++;

        this._vadQueue = this._vadQueue
            .then(async () => {
                if (!this._listening || generation !== this._generation) return;
                const probabilities = await this._callbacks.inferPcm(sessionId, base64, reset);
                if (!this._listening || generation !== this._generation) return;
                this._onVadProbabilities(timesCopy, rawSamplesCopy, probabilities);
            })
            .catch((error) => {
                if (!this._listening || generation !== this._generation) return;
                asbError('subtitle/audio-sync', 'VAD inference batch failed:', error);
                this.stop({ notify: true });
                this._callbacks.onError('capture_blocked');
            })
            .finally(() => {
                this._pendingVadBatches = Math.max(0, this._pendingVadBatches - 1);
            });
    }

    private _onVadProbabilities(
        timesMs: readonly number[],
        rawPcm: Float32Array,
        probabilities: readonly number[]
    ): void {
        const count = Math.min(timesMs.length, probabilities.length);
        for (let i = 0; i < count; i++) {
            const prob = probabilities[i];
            const timeMs = timesMs[i];
            const samples = rawPcm.slice(i * FRAME_SAMPLES, (i + 1) * FRAME_SAMPLES);

            this._frames.push({ timeMs, probability: prob });

            const ringFrame: RingAudioFrame = { timeMs, samples, prob };
            this._audioRing.push(ringFrame);
            if (this._audioRing.length > MAX_AUDIO_RING_FRAMES) {
                this._audioRing.shift();
            }

            this._stepUtteranceSlicer(ringFrame);
        }

        if (this._frames.length > MAX_ROLLING_FRAMES) {
            this._frames.splice(0, this._frames.length - MAX_ROLLING_FRAMES);
        }

        this._activePlaybackMs += count * FRAME_MS;
        this._msSinceLastUtterance += count * FRAME_MS;

        // Failsafe probe: if ASR is ready and Silero hasn't cut an utterance in 7.5 s of audible playback,
        // send the last 4.5 s anyway so quiet / BGM-heavy speech still gets transcribed.
        if (
            this._asrState === 'ready' &&
            this._sawNonSilentAudio &&
            this._msSinceLastUtterance >= FORCED_PROBE_INTERVAL_MS &&
            this._audioRing.length >= FORCED_PROBE_FRAMES
        ) {
            this._msSinceLastUtterance = 0;
            this._dispatchUtterance(this._audioRing.slice(-FORCED_PROBE_FRAMES));
        }

        // Run fallback Silero-only correlator when ASR is unavailable, OR enforce hard timeout
        if (this._activePlaybackMs - this._lastEvalAtMs >= EVAL_INTERVAL_MS) {
            this._lastEvalAtMs = this._activePlaybackMs;
            if (this._asrState === 'fallback') {
                this._evaluateVadFallback();
            } else if (this._asrState === 'ready' && this._activePlaybackMs >= MAX_ASR_ACTIVE_MS) {
                this.stop({ notify: true });
                this._callbacks.onError(this._asrUtterancesTried > 0 ? 'no_match' : 'timeout');
            }
        }
    }

    private _stepUtteranceSlicer(frame: RingAudioFrame): void {
        if (!this._inUtterance) {
            if (frame.prob >= UTTERANCE_START_PROB) {
                this._inUtterance = true;
                this._trailingSilenceFrames = 0;
                const preRollStart = Math.max(0, this._audioRing.length - 1 - UTTERANCE_PRE_ROLL_FRAMES);
                this._utteranceFrames = this._audioRing.slice(preRollStart);
            }
            return;
        }

        this._utteranceFrames.push(frame);

        if (frame.prob < UTTERANCE_END_PROB) {
            this._trailingSilenceFrames++;
        } else {
            this._trailingSilenceFrames = 0;
        }

        // Clean pause after enough speech
        if (this._trailingSilenceFrames >= UTTERANCE_END_SILENCE_FRAMES) {
            const clip = this._utteranceFrames.slice(0, Math.max(0, this._utteranceFrames.length - 6));
            this._inUtterance = false;
            this._utteranceFrames = [];
            this._trailingSilenceFrames = 0;

            if (clip.length >= UTTERANCE_MIN_FRAMES && this._asrState === 'ready') {
                this._msSinceLastUtterance = 0;
                this._dispatchUtterance(clip);
            }
            return;
        }

        // Dense non-stop dialogue with no pauses: split at lowest probability dip inside [3.8 s, 5.5 s]
        if (this._utteranceFrames.length >= UTTERANCE_MAX_FRAMES) {
            let cutIdx = this._utteranceFrames.length;
            let minProb = Number.POSITIVE_INFINITY;
            for (let i = UTTERANCE_DIP_SEARCH_START; i < this._utteranceFrames.length; i++) {
                if (this._utteranceFrames[i].prob < minProb) {
                    minProb = this._utteranceFrames[i].prob;
                    cutIdx = i;
                }
            }
            const clip = this._utteranceFrames.slice(0, cutIdx);
            const remainder = this._utteranceFrames.slice(Math.max(0, cutIdx - 2));
            this._utteranceFrames = remainder;
            this._trailingSilenceFrames = 0;

            if (clip.length >= UTTERANCE_MIN_FRAMES && this._asrState === 'ready') {
                this._msSinceLastUtterance = 0;
                this._dispatchUtterance(clip);
            }
        }
    }

    private _dispatchUtterance(frames: readonly RingAudioFrame[]): void {
        if (!this._listening || this._asrState !== 'ready' || frames.length === 0) return;
        if (this._pendingAsrClips >= MAX_PENDING_ASR_CLIPS) return;

        const startMs = frames[0].timeMs;
        const endMs = frames[frames.length - 1].timeMs + FRAME_MS;
        const totalSamples = frames.length * FRAME_SAMPLES;
        const merged = new Float32Array(totalSamples);
        for (let i = 0; i < frames.length; i++) {
            merged.set(frames[i].samples, i * FRAME_SAMPLES);
        }

        const normalized = normalizeUtterancePcm(merged);
        const base64 = encodeFloat32ToInt16Base64(normalized);
        const generation = this._generation;
        const language = this._language;
        this._pendingAsrClips++;

        this._asrQueue = this._asrQueue
            .then(async () => {
                if (!this._listening || generation !== this._generation) return;
                const transcript = await this._callbacks.transcribeUtterance(language, base64);
                if (!this._listening || generation !== this._generation) return;
                this._handleAsrTranscript(transcript, startMs, endMs);
            })
            .catch((error) => {
                if (!this._listening || generation !== this._generation) return;
                asbError('subtitle/audio-sync', 'ASR transcription failed; falling back to Silero VAD:', error);
                this._asrState = 'fallback';
            })
            .finally(() => {
                this._pendingAsrClips = Math.max(0, this._pendingAsrClips - 1);
            });
    }

    private _handleAsrTranscript(transcript: string, speechStartMs: number, speechEndMs: number): void {
        if (!this._listening || !this._phoneticIndex || !this._consensus) return;
        const cleaned = transcript.trim();
        if (cleaned.length < 2) return;

        this._asrUtterancesTried++;
        const match = this._phoneticIndex.matchUtterance(cleaned, speechStartMs, speechEndMs, speechEndMs);
        const lock = this._consensus.addMatch(match);

        if (lock.locked) {
            const primaryCues = this._callbacks.getPrimaryCues(this._targetTrack);
            const refined = refineOffsetWithSpeechOnsets(lock.offsetMs, this._frames, primaryCues);
            const result = buildAsrAlignmentResult(primaryCues, refined.offsetMs, lock.confidence);
            const speechCues = speechProbabilitiesToCues(this._frames);
            const track = this._targetTrack;
            this.stop({ notify: true });
            this._callbacks.onComplete(track, result, speechCues);
            return;
        }

        if (match.queryLength >= 8) {
            const snippet = cleaned.length > 26 ? `${cleaned.slice(0, 26)}…` : cleaned;
            this._callbacks.onProgress?.({ kind: 'confirming', snippet });
        }
    }

    private _evaluateVadFallback(): void {
        const primaryCues = this._callbacks.getPrimaryCues(this._targetTrack);
        if (primaryCues.length === 0) {
            this.stop({ notify: true });
            return;
        }

        const evaluation = alignSubtitlesToSpeechProbabilities(primaryCues, this._frames);

        if (evaluation.ready) {
            if (this._dialogueReadySinceMs === undefined) {
                this._dialogueReadySinceMs = this._activePlaybackMs;
            }

            if (evaluation.metrics.isUniqueMatch && evaluation.result.segments.length > 0) {
                if (!this._bestEvaluation || evaluation.metrics.pearsonR > this._bestEvaluation.metrics.pearsonR) {
                    this._bestEvaluation = evaluation;
                }

                const stable = isAudioAlignmentStable(this._previousEvaluation, evaluation);
                this._previousEvaluation = evaluation;

                if (evaluation.metrics.isImmediateLock || stable) {
                    const track = this._targetTrack;
                    this.stop({ notify: true });
                    this._callbacks.onComplete(track, evaluation.result, evaluation.speechCues);
                    return;
                }
            } else {
                this._previousEvaluation = undefined;
            }

            const dialogueElapsedMs = this._activePlaybackMs - this._dialogueReadySinceMs;
            if (dialogueElapsedMs >= NO_MATCH_DIALOGUE_MS && evaluation.speechDurationMs >= NO_MATCH_MIN_SPEECH_MS) {
                const best = this._bestEvaluation;
                const track = this._targetTrack;
                this.stop({ notify: true });
                if (best && best.metrics.isUniqueMatch && best.result.segments.length > 0) {
                    this._callbacks.onComplete(track, best.result, best.speechCues);
                } else {
                    this._callbacks.onError('no_match');
                }
                return;
            }
        }

        if (this._activePlaybackMs >= MAX_VAD_ACTIVE_MS) {
            const best = this._bestEvaluation;
            const track = this._targetTrack;
            this.stop({ notify: true });
            if (best && best.metrics.isUniqueMatch && best.result.segments.length > 0) {
                this._callbacks.onComplete(track, best.result, best.speechCues);
            } else {
                this._callbacks.onError('timeout');
            }
        }
    }
}
