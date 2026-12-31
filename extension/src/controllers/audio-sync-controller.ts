import { alignSubtitlesToSpeechProbabilities, isAudioAlignmentStable } from '@project/common/subtitle-sync';
import type {
    AudioAlignmentEvaluation,
    SpeechProbabilityFrame,
    SubtitleAlignmentResult,
    TimingCue,
} from '@project/common/subtitle-sync';
import { asbError } from '@project/common/log';
import { v4 as uuidv4 } from 'uuid';

export type AudioSyncErrorReason = 'capture_blocked' | 'silent_stream' | 'no_match' | 'timeout';

export interface AudioSyncCallbacks {
    readonly captureStream: () => Promise<MediaStream>;
    readonly getPrimaryCues: (track: number) => TimingCue[];
    readonly inferPcm: (sessionId: string, pcmInt16Base64: string, reset?: boolean) => Promise<number[]>;
    readonly disposeVadSession: (sessionId: string) => void;
    readonly onComplete: (track: number, result: SubtitleAlignmentResult, speechCues: readonly TimingCue[]) => void;
    readonly onError: (reason: AudioSyncErrorReason) => void;
    readonly onStateChange: (listening: boolean) => void;
}

const TARGET_SAMPLE_RATE = 16000;
const FRAME_SAMPLES = 512; // 32 ms at 16 kHz
const FRAME_MS = (FRAME_SAMPLES / TARGET_SAMPLE_RATE) * 1000; // 32 ms
const PROCESSOR_BUFFER_SIZE = 4096;
/** Batch 16 × 512-sample frames (~512 ms, 16 KB Int16) per IPC round-trip. */
const BATCH_FRAMES = 16;
const EVAL_INTERVAL_MS = 5_000;
/** Rolling 90-second window of 32 ms probability frames (~2812 frames). */
const MAX_ROLLING_FRAMES = 2812;
/** 5 seconds of consecutive digital-zero PCM indicates DRM-silenced or muted capture. */
const SILENT_CHECK_MS = 5_000;
const DIGITAL_SILENCE_PEAK = 1e-5;
/** Cap queued IPC batches so slow machines never accumulate unbounded memory. */
const MAX_PENDING_BATCHES = 6;
/** After 75 s of active dialogue listening without a unique lock, stop with no_match instead of applying junk. */
const NO_MATCH_DIALOGUE_MS = 75_000;
const NO_MATCH_MIN_SPEECH_MS = 25_000;
/** Hard cap of total active playback time (handles long silent/music intros). */
const MAX_ACTIVE_PLAYBACK_MS = 180_000;
/** Seek jump larger than this resets the rolling buffer and Silero LSTM hidden state. */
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

function downsampleLinear(input: Float32Array, fromRate: number, toRate: number): Float32Array {
    if (fromRate === toRate || input.length === 0) {
        return input;
    }
    const ratio = fromRate / toRate;
    const outLength = Math.max(1, Math.floor(input.length / ratio));
    const output = new Float32Array(outLength);
    for (let i = 0; i < outLength; i++) {
        const srcPos = i * ratio;
        const idx = Math.floor(srcPos);
        const frac = srcPos - idx;
        const s0 = input[idx] ?? 0;
        const s1 = input[Math.min(idx + 1, input.length - 1)] ?? s0;
        output[i] = s0 + (s1 - s0) * frac;
    }
    return output;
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

    private _pcmTail: number[] = [];
    private _batchSamples = new Float32Array(BATCH_FRAMES * FRAME_SAMPLES);
    private _batchTimesMs: number[] = [];
    private _batchFrameCount = 0;
    private _needsVadReset = true;
    private _pendingBatchCount = 0;
    private _ipcQueue: Promise<void> = Promise.resolve();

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
            let audioContext: AudioContext;
            try {
                audioContext = new AudioContext({ sampleRate: TARGET_SAMPLE_RATE });
            } catch {
                audioContext = new AudioContext();
            }

            if (audioContext.state === 'suspended') {
                await audioContext.resume().catch(() => undefined);
            }

            const sourceNode = audioContext.createMediaStreamSource(stream);
            const processorNode = audioContext.createScriptProcessor(PROCESSOR_BUFFER_SIZE, 1, 1);
            const muteGain = audioContext.createGain();
            muteGain.gain.value = 0;

            // Connect through zero-gain sink so ScriptProcessorNode pulls audio with zero echo.
            sourceNode.connect(processorNode);
            processorNode.connect(muteGain);
            muteGain.connect(audioContext.destination);

            this._audioContext = audioContext;
            this._sourceNode = sourceNode;
            this._processorNode = processorNode;
            this._muteGain = muteGain;
            this._sessionId = uuidv4();
            this._generation++;
            this._resetWindowState();
            this._listening = true;

            processorNode.onaudioprocess = (event: AudioProcessingEvent) => {
                this._handleAudioProcess(event);
            };
            this._seekListener = () => this._handleSeek();
            this._video.addEventListener('seeked', this._seekListener);
            this._callbacks.onStateChange(true);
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
        this._dialogueReadySinceMs = undefined;
        this._lastEvalAtMs = 0;
        this._lastVideoMs = undefined;
        this._silentDurationMs = 0;
        this._sawNonSilentAudio = false;
        this._previousEvaluation = undefined;
        this._bestEvaluation = undefined;
    }

    private _handleSeek(): void {
        if (!this._listening || this._lastVideoMs === undefined) return;
        const currentMs = this._video.currentTime * 1000;
        const delta = currentMs - this._lastVideoMs;
        if (delta < -2_000 || delta > SEEK_RESET_THRESHOLD_MS) {
            this._generation++;
            this._resetWindowState();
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

        // Guard against undetected seek jumps between audio callbacks
        if (this._lastVideoMs !== undefined) {
            const delta = nowVideoMs - this._lastVideoMs;
            if (delta < -2_000 || delta > SEEK_RESET_THRESHOLD_MS) {
                this._generation++;
                this._resetWindowState();
            }
        }
        this._lastVideoMs = nowVideoMs;

        const rawChannel = event.inputBuffer.getChannelData(0);
        const resampled = downsampleLinear(rawChannel, this._audioContext.sampleRate, TARGET_SAMPLE_RATE);

        let peakAbs = 0;
        for (let i = 0; i < resampled.length; i++) {
            const abs = Math.abs(resampled[i]);
            if (abs > peakAbs) peakAbs = abs;
            this._pcmTail.push(resampled[i]);
        }

        const blockDurationMs = (resampled.length / TARGET_SAMPLE_RATE) * 1000;
        if (peakAbs >= DIGITAL_SILENCE_PEAK) {
            this._sawNonSilentAudio = true;
            this._silentDurationMs = 0;
        } else if (!this._sawNonSilentAudio) {
            this._silentDurationMs += blockDurationMs;
            if (this._silentDurationMs >= SILENT_CHECK_MS) {
                this.stop({ notify: true });
                this._callbacks.onError('silent_stream');
                return;
            }
        }

        const playbackRate =
            Number.isFinite(this._video.playbackRate) && this._video.playbackRate > 0 ? this._video.playbackRate : 1;

        while (this._pcmTail.length >= FRAME_SAMPLES) {
            const remainingAfter = this._pcmTail.length - FRAME_SAMPLES;
            const frameStartMs =
                nowVideoMs - ((remainingAfter + FRAME_SAMPLES) / TARGET_SAMPLE_RATE) * 1000 * playbackRate;

            const batchOffset = this._batchFrameCount * FRAME_SAMPLES;
            for (let i = 0; i < FRAME_SAMPLES; i++) {
                this._batchSamples[batchOffset + i] = this._pcmTail[i];
            }
            this._pcmTail.splice(0, FRAME_SAMPLES);
            this._batchTimesMs.push(Math.max(0, frameStartMs));
            this._batchFrameCount++;

            if (this._batchFrameCount >= BATCH_FRAMES) {
                this._flushBatch();
            }
        }
    }

    private _flushBatch(): void {
        if (!this._listening || this._sessionId === undefined || this._batchFrameCount === 0) return;

        const frameCount = this._batchFrameCount;
        const samplesCopy = this._batchSamples.slice(0, frameCount * FRAME_SAMPLES);
        const timesCopy = this._batchTimesMs.slice();
        const reset = this._needsVadReset;
        this._batchFrameCount = 0;
        this._batchTimesMs = [];
        this._needsVadReset = false;

        // Avoid unbounded IPC backlog on very slow CPUs; drop newest batch and reset LSTM on next send.
        if (this._pendingBatchCount >= MAX_PENDING_BATCHES) {
            this._needsVadReset = true;
            return;
        }

        const sessionId = this._sessionId;
        const generation = this._generation;
        const base64 = encodeFloat32ToInt16Base64(samplesCopy);
        this._pendingBatchCount++;

        this._ipcQueue = this._ipcQueue
            .then(async () => {
                if (!this._listening || generation !== this._generation) return;
                const probabilities = await this._callbacks.inferPcm(sessionId, base64, reset);
                if (!this._listening || generation !== this._generation) return;
                this._onProbabilitiesReceived(timesCopy, probabilities);
            })
            .catch((error) => {
                if (!this._listening || generation !== this._generation) return;
                asbError('subtitle/audio-sync', 'VAD inference batch failed:', error);
                this.stop({ notify: true });
                this._callbacks.onError('capture_blocked');
            })
            .finally(() => {
                this._pendingBatchCount = Math.max(0, this._pendingBatchCount - 1);
            });
    }

    private _onProbabilitiesReceived(timesMs: readonly number[], probabilities: readonly number[]): void {
        const count = Math.min(timesMs.length, probabilities.length);
        for (let i = 0; i < count; i++) {
            this._frames.push({
                timeMs: timesMs[i],
                probability: probabilities[i],
            });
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

            // If we have accumulated plenty of dialogue and still cannot find a unique peak,
            // refuse to apply an ambiguous offset rather than jumping to a random scene.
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

        if (this._activePlaybackMs >= MAX_ACTIVE_PLAYBACK_MS) {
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
