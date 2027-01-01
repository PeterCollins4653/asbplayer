import {
    alignSubtitlesToSpeechProbabilities,
    isAudioAlignmentStable,
    SILERO_VAD_CHUNK_SAMPLES,
    SILERO_VAD_FRAME_MS,
    SILERO_VAD_SAMPLE_RATE,
} from '@project/common/subtitle-sync';
import type {
    AudioAlignmentEvaluation,
    SpeechProbabilityFrame,
    SubtitleAlignmentResult,
    TimingCue,
} from '@project/common/subtitle-sync';
import { asbError } from '@project/common/log';
import { v4 as uuidv4 } from 'uuid';

export type AudioSyncErrorReason = 'capture_blocked' | 'silent_stream' | 'vad_error' | 'no_match' | 'timeout';

export type AudioSyncProgress = { readonly kind: 'recovering_cors' } | { readonly kind: 'listening' };

export interface AudioSyncCallbacks {
    readonly captureStream: () => Promise<MediaStream>;
    readonly resetCapturedStream?: () => void;
    readonly enableMediaCors?: (pageOrigin: string) => Promise<boolean>;
    readonly startTabCapture?: (sessionId: string) => Promise<boolean>;
    readonly stopTabCapture?: (sessionId: string) => void;
    readonly getPrimaryCues: (track: number) => TimingCue[];
    readonly inferPcm: (sessionId: string, pcmInt16Base64: string, reset?: boolean) => Promise<number[]>;
    readonly disposeVadSession: (sessionId: string) => void;
    readonly onComplete: (track: number, result: SubtitleAlignmentResult, speechCues: readonly TimingCue[]) => void;
    readonly onError: (reason: AudioSyncErrorReason) => void;
    readonly onStateChange: (listening: boolean) => void;
    readonly onProgress?: (progress: AudioSyncProgress) => void;
}

const TARGET_SAMPLE_RATE = SILERO_VAD_SAMPLE_RATE; // 16_000 Hz
const FRAME_SAMPLES = SILERO_VAD_CHUNK_SAMPLES; // 512 samples (32 ms)
const FRAME_MS = SILERO_VAD_FRAME_MS; // 32 ms
const PROCESSOR_BUFFER_SIZE = 4096;
/** Batch 16 × 512-sample frames (~512 ms) per Silero VAD v6.3 IPC round-trip. */
const BATCH_FRAMES = 16;
const EVAL_INTERVAL_MS = 5_000;
/** Rolling 90-second window of 32 ms probability frames (~2,812 frames, matching Chimahon PR #288). */
const MAX_ROLLING_FRAMES = 2812;
/** Advancing-media silence window before attempting CORS / tabCapture recovery. */
const RECOVERY_SILENT_CHECK_MS = 3_500;
/** Advancing-media silence window before giving up with silent_stream (avoids false fails on studio intros). */
const SAME_ORIGIN_SILENT_CHECK_MS = 12_000;
const DIGITAL_SILENCE_PEAK = 1e-5;
const MAX_PENDING_VAD_BATCHES = 6;
/** Hard cap of active listening playback time (handles long silent/music intros). */
const MAX_ACTIVE_PLAYBACK_MS = 180_000;
const SEEK_RESET_THRESHOLD_MS = 20_000;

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

function decodeBase64Int16ToFloat32(base64: string): Float32Array {
    const binary = atob(base64);
    const byteLength = binary.length;
    const sampleCount = Math.floor(byteLength / 2);
    const bytes = new Uint8Array(byteLength);
    for (let i = 0; i < byteLength; i++) {
        bytes[i] = binary.charCodeAt(i);
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, sampleCount * 2);
    const out = new Float32Array(sampleCount);
    for (let i = 0; i < sampleCount; i++) {
        out[i] = view.getInt16(i * 2, true) / 32768;
    }
    return out;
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

function isCrossOriginHttpMedia(video: HTMLMediaElement): boolean {
    const src = video.currentSrc || video.src;
    if (!src || !/^https?:\/\//i.test(src)) return false;
    try {
        return new URL(src).origin !== window.location.origin;
    } catch {
        return false;
    }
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
    private _usingTabCapture = false;
    private _recoveryAttempted = false;
    private _recovering = false;

    private _pcmTail: number[] = [];
    private _batchSamples = new Float32Array(BATCH_FRAMES * FRAME_SAMPLES);
    private _batchTimesMs: number[] = [];
    private _batchFrameCount = 0;
    private _needsVadReset = true;
    private _pendingVadBatches = 0;
    private _vadQueue: Promise<void> = Promise.resolve();

    // Smooth AGC tracker for Silero VAD on low-volume streams
    private _agcRms = 0.08;

    private _frames: SpeechProbabilityFrame[] = [];
    private _activePlaybackMs = 0;
    private _lastEvalAtMs = 0;
    private _lastVideoMs?: number;
    private _silentDurationMs = 0;
    private _sawNonSilentAudio = false;
    private _previousEvaluation?: AudioAlignmentEvaluation;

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

        this._sessionId = uuidv4();
        this._generation++;
        this._recoveryAttempted = false;
        this._recovering = false;
        this._usingTabCapture = false;
        this._resetWindowState();
        this._listening = true;

        this._seekListener = () => this._handleSeek();
        this._video.addEventListener('seeked', this._seekListener);

        let attached = await this._attachVideoStream();
        if (!attached) {
            attached = await this._attemptCaptureRecovery(this._generation);
        }

        if (!attached || !this._listening) {
            this.stop({ notify: false });
            this._callbacks.onError('capture_blocked');
            return false;
        }

        this._callbacks.onStateChange(true);
        this._callbacks.onProgress?.({ kind: 'listening' });
        return true;
    }

    private _teardownAudioNodes(): void {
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
    }

    private async _attachVideoStream(): Promise<boolean> {
        this._teardownAudioNodes();

        let stream: MediaStream;
        try {
            stream = await this._callbacks.captureStream();
        } catch (error) {
            asbError('subtitle/audio-sync', 'Failed to capture video audio stream:', error);
            return false;
        }

        if (stream.getAudioTracks().length === 0) {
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

            processorNode.onaudioprocess = (event: AudioProcessingEvent) => {
                this._handleAudioProcess(event);
            };
            return true;
        } catch (error) {
            asbError('subtitle/audio-sync', 'Failed to initialize Web Audio PCM capture:', error);
            this._teardownAudioNodes();
            return false;
        }
    }

    private async _attemptCaptureRecovery(generation: number): Promise<boolean> {
        if (this._recoveryAttempted || this._recovering || !this._listening || generation !== this._generation) {
            return false;
        }
        this._recoveryAttempted = true;
        this._recovering = true;

        try {
            // Strategy 1 (Firefox MV2): Tab-scoped webRequest CORS header injection + video.crossOrigin = 'anonymous'
            if (
                this._callbacks.enableMediaCors &&
                isCrossOriginHttpMedia(this._video) &&
                this._video.crossOrigin !== 'anonymous'
            ) {
                const enabled = await this._callbacks.enableMediaCors(window.location.origin).catch(() => false);
                if (!this._listening || generation !== this._generation) return false;

                if (enabled) {
                    this._callbacks.onProgress?.({ kind: 'recovering_cors' });
                    const reloaded = await this._reloadVideoWithCors();
                    if (!this._listening || generation !== this._generation) return false;
                    if (reloaded) {
                        this._resetWindowState();
                        const ok = await this._attachVideoStream();
                        if (ok) {
                            this._callbacks.onProgress?.({ kind: 'listening' });
                            return true;
                        }
                    }
                }
            }

            // Strategy 2 (Chrome MV3): Fall back to chrome.tabCapture in offscreen document (bypasses CORS & DRM)
            if (this._callbacks.startTabCapture && this._sessionId) {
                this._teardownAudioNodes();
                const started = await this._callbacks.startTabCapture(this._sessionId).catch(() => false);
                if (!this._listening || generation !== this._generation) {
                    if (started && this._sessionId) {
                        this._callbacks.stopTabCapture?.(this._sessionId);
                    }
                    return false;
                }
                if (started) {
                    this._usingTabCapture = true;
                    this._resetWindowState();
                    this._callbacks.onProgress?.({ kind: 'listening' });
                    return true;
                }
            }

            return false;
        } finally {
            this._recovering = false;
        }
    }

    private _reloadVideoWithCors(): Promise<boolean> {
        return new Promise((resolve) => {
            const video = this._video;
            const resumeTime = Number.isFinite(video.currentTime) ? video.currentTime : 0;
            const wasPlaying = !video.paused && !video.ended;
            const prevCrossOrigin = video.crossOrigin;

            this._teardownAudioNodes();
            this._callbacks.resetCapturedStream?.();

            let settled = false;
            const finish = (ok: boolean) => {
                if (settled) return;
                settled = true;
                clearTimeout(timeoutId);
                video.removeEventListener('loadedmetadata', onLoaded);
                video.removeEventListener('error', onError);
                resolve(ok);
            };

            const restorePlayback = () => {
                try {
                    if (resumeTime > 0.5 && Number.isFinite(video.duration) && resumeTime < video.duration) {
                        video.currentTime = resumeTime;
                    }
                } catch {
                    // ignore seek errors
                }
                if (wasPlaying) {
                    void video.play().catch(() => undefined);
                }
            };

            const onLoaded = () => {
                restorePlayback();
                finish(true);
            };

            const onError = () => {
                video.crossOrigin = prevCrossOrigin;
                try {
                    video.load();
                    const onRevert = () => {
                        video.removeEventListener('loadedmetadata', onRevert);
                        restorePlayback();
                    };
                    video.addEventListener('loadedmetadata', onRevert);
                } catch {
                    // ignore rollback errors
                }
                finish(false);
            };

            const timeoutId = setTimeout(onError, 6_000);
            video.addEventListener('loadedmetadata', onLoaded);
            video.addEventListener('error', onError);

            try {
                video.crossOrigin = 'anonymous';
                video.load();
            } catch {
                onError();
            }
        });
    }

    /** Receives 16 kHz Int16 PCM batches from Chrome offscreen tabCapture fallback. */
    onTabCapturePcmBatch(sessionId: string, pcmInt16Base64: string): void {
        if (!this._listening || !this._usingTabCapture || this._sessionId !== sessionId) return;
        const pcm16k = decodeBase64Int16ToFloat32(pcmInt16Base64);
        this._ingest16kPcm(pcm16k);
    }

    stop({ notify = true }: { notify?: boolean } = {}): void {
        const wasListening = this._listening;
        this._listening = false;
        this._generation++;

        const sessionId = this._sessionId;
        this._sessionId = undefined;
        if (sessionId !== undefined) {
            if (this._usingTabCapture) {
                try {
                    this._callbacks.stopTabCapture?.(sessionId);
                } catch {
                    // ignore stop errors
                }
            }
            try {
                this._callbacks.disposeVadSession(sessionId);
            } catch {
                // ignore dispose errors during teardown
            }
        }
        this._usingTabCapture = false;
        this._recovering = false;

        if (this._seekListener) {
            this._video.removeEventListener('seeked', this._seekListener);
            this._seekListener = undefined;
        }

        this._teardownAudioNodes();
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
        this._frames = [];
        this._activePlaybackMs = 0;
        this._lastEvalAtMs = 0;
        this._lastVideoMs = undefined;
        this._silentDurationMs = 0;
        this._sawNonSilentAudio = false;
        this._previousEvaluation = undefined;
    }

    private _handleSeek(): void {
        if (!this._listening || this._recovering || this._lastVideoMs === undefined) return;
        const currentMs = this._video.currentTime * 1000;
        const delta = currentMs - this._lastVideoMs;
        if (delta < -2_000 || delta > SEEK_RESET_THRESHOLD_MS) {
            this._generation++;
            this._resetWindowState();
        }
        this._lastVideoMs = currentMs;
    }

    private _handleAudioProcess(event: AudioProcessingEvent): void {
        if (!this._listening || this._recovering || !this._audioContext) return;
        const rawChannel = event.inputBuffer.getChannelData(0);
        const resampled = downsampleAntiAliased(rawChannel, this._audioContext.sampleRate, TARGET_SAMPLE_RATE);
        this._ingest16kPcm(resampled);
    }

    private _ingest16kPcm(pcm16k: Float32Array): void {
        if (!this._listening || this._recovering) return;

        if (this._video.paused || this._video.ended) {
            this._pcmTail = [];
            return;
        }

        const nowVideoMs = this._video.currentTime * 1000;
        if (!Number.isFinite(nowVideoMs)) return;

        let mediaDeltaMs = 0;
        if (this._lastVideoMs !== undefined) {
            const delta = nowVideoMs - this._lastVideoMs;
            if (delta < -2_000 || delta > SEEK_RESET_THRESHOLD_MS) {
                this._generation++;
                this._resetWindowState();
            } else if (delta > 0) {
                mediaDeltaMs = delta;
            }
        }
        this._lastVideoMs = nowVideoMs;

        // Ignore blocks while the video is stalled/buffering (currentTime not advancing)
        if (mediaDeltaMs === 0 && this._frames.length > 0) {
            return;
        }

        let peakAbs = 0;
        let sumSq = 0;
        for (let i = 0; i < pcm16k.length; i++) {
            const v = pcm16k[i];
            sumSq += v * v;
            const abs = Math.abs(v);
            if (abs > peakAbs) peakAbs = abs;
            this._pcmTail.push(v);
        }

        if (peakAbs >= DIGITAL_SILENCE_PEAK) {
            this._sawNonSilentAudio = true;
            this._silentDurationMs = 0;
            const blockRms = Math.sqrt(sumSq / Math.max(1, pcm16k.length));
            if (blockRms > 0.002) {
                const alpha = blockRms > this._agcRms ? 0.15 : 0.008;
                this._agcRms = this._agcRms * (1 - alpha) + blockRms * alpha;
            }
        } else if (!this._sawNonSilentAudio && mediaDeltaMs > 0) {
            this._silentDurationMs += mediaDeltaMs;

            const canTryRecovery =
                !this._recoveryAttempted &&
                (isCrossOriginHttpMedia(this._video) || Boolean(this._callbacks.startTabCapture));

            if (canTryRecovery && this._silentDurationMs >= RECOVERY_SILENT_CHECK_MS) {
                const gen = this._generation;
                void this._attemptCaptureRecovery(gen).then((recovered) => {
                    if (!recovered && this._listening && gen === this._generation) {
                        if (this._silentDurationMs >= SAME_ORIGIN_SILENT_CHECK_MS) {
                            this.stop({ notify: true });
                            this._callbacks.onError('silent_stream');
                        }
                    }
                });
                return;
            }

            if (this._silentDurationMs >= SAME_ORIGIN_SILENT_CHECK_MS) {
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
                const boosted = this._pcmTail[i] * vadGain;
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
                this._onVadProbabilities(timesCopy, probabilities);
            })
            .catch((error) => {
                if (!this._listening || generation !== this._generation) return;
                asbError('subtitle/audio-sync', 'Silero VAD v6.3 inference batch failed:', error);
                this.stop({ notify: true });
                this._callbacks.onError('vad_error');
            })
            .finally(() => {
                this._pendingVadBatches = Math.max(0, this._pendingVadBatches - 1);
            });
    }

    private _onVadProbabilities(timesMs: readonly number[], probabilities: readonly number[]): void {
        const count = Math.min(timesMs.length, probabilities.length);
        for (let i = 0; i < count; i++) {
            this._frames.push({ timeMs: timesMs[i], probability: probabilities[i] });
        }

        if (this._frames.length > MAX_ROLLING_FRAMES) {
            this._frames.splice(0, this._frames.length - MAX_ROLLING_FRAMES);
        }

        this._activePlaybackMs += count * FRAME_MS;

        if (this._activePlaybackMs - this._lastEvalAtMs >= EVAL_INTERVAL_MS) {
            this._lastEvalAtMs = this._activePlaybackMs;
            this._evaluate();
        }
    }

    private _evaluate(): void {
        const primaryCues = this._callbacks.getPrimaryCues(this._targetTrack);
        if (primaryCues.length === 0) {
            this.stop({ notify: true });
            return;
        }

        const evaluation = alignSubtitlesToSpeechProbabilities(primaryCues, this._frames);

        if (evaluation.ready && evaluation.metrics.isConfidentMatch && evaluation.result.segments.length > 0) {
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

        if (this._activePlaybackMs >= MAX_ACTIVE_PLAYBACK_MS) {
            this.stop({ notify: true });
            this._callbacks.onError('timeout');
        }
    }
}
