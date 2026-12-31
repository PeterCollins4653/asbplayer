import {
    alignSubtitlesToAudioFrames,
    extractAudioFeatures,
    isAudioAlignmentStable,
} from '@project/common/subtitle-sync';
import type { AudioFeatureFrame, SubtitleAlignmentResult, TimingCue } from '@project/common/subtitle-sync';
import { asbError } from '@project/common/log';

export type AudioSyncErrorReason = 'capture_blocked' | 'silent_stream' | 'no_match' | 'timeout';

export interface AudioSyncCallbacks {
    readonly captureStream: () => Promise<MediaStream>;
    readonly getPrimaryCues: (track: number) => TimingCue[];
    readonly onComplete: (track: number, result: SubtitleAlignmentResult, speechCues: readonly TimingCue[]) => void;
    readonly onError: (reason: AudioSyncErrorReason) => void;
    readonly onStateChange: (listening: boolean) => void;
}

const SAMPLE_INTERVAL_MS = 50;
const EVAL_INTERVAL_MS = 5_000;
const FFT_SIZE = 1024;
/** Maximum rolling buffer of active media frames (~90 seconds at 20 Hz). */
const MAX_ROLLING_FRAMES = 1800;
/** Active playback duration after which all-zero FFT frames indicate DRM/silent capture. */
const SILENT_CHECK_FRAMES = 100; // 5 seconds
/** Speech duration at which we finalize without waiting for another stability check. */
const TARGET_SPEECH_MS = 22_000;
/** Minimum speech required to attempt correlation. */
const MIN_SPEECH_MS = 12_000;
/** Hard cap of active listening playback time before giving up if no speech is heard. */
const MAX_ACTIVE_PLAYBACK_MS = 180_000; // 3 minutes
/** Minimum confidence accepted for final audio sync application. */
const MIN_ACCEPT_CONFIDENCE = 0.35;
/** Seek jump larger than this resets the captured window cleanly. */
const SEEK_RESET_THRESHOLD_MS = 20_000;

export default class AudioSyncController {
    private readonly _video: HTMLMediaElement;
    private readonly _callbacks: AudioSyncCallbacks;

    private _listening = false;
    private _targetTrack = 0;
    private _audioContext?: AudioContext;
    private _analyser?: AnalyserNode;
    private _sourceNode?: MediaStreamAudioSourceNode;
    private _freqBuffer?: Float32Array<ArrayBuffer>;
    private _prevVoiceLinear: Float32Array | null = null;
    private _frames: AudioFeatureFrame[] = [];
    private _sampleTimer?: ReturnType<typeof setInterval>;
    private _lastEvalAtMs = 0;
    private _activePlaybackMs = 0;
    private _lastSampleVideoMs?: number;
    private _previousResult?: SubtitleAlignmentResult;
    private _bestResult?: { result: SubtitleAlignmentResult; speechCues: readonly TimingCue[] };
    private _seekListener?: () => void;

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
            const audioContext = new AudioContext();
            if (audioContext.state === 'suspended') {
                await audioContext.resume().catch(() => undefined);
            }
            const sourceNode = audioContext.createMediaStreamSource(stream);
            const analyser = audioContext.createAnalyser();
            analyser.fftSize = FFT_SIZE;
            analyser.smoothingTimeConstant = 0.2;
            // Read-only tap: intentionally NOT connected to audioContext.destination (no echo).
            sourceNode.connect(analyser);

            this._audioContext = audioContext;
            this._sourceNode = sourceNode;
            this._analyser = analyser;
            this._freqBuffer = new Float32Array(new ArrayBuffer(analyser.frequencyBinCount * 4));
            this._prevVoiceLinear = null;
            this._frames = [];
            this._activePlaybackMs = 0;
            this._lastEvalAtMs = 0;
            this._lastSampleVideoMs = undefined;
            this._previousResult = undefined;
            this._bestResult = undefined;
            this._listening = true;

            this._seekListener = () => this._handleSeek();
            this._video.addEventListener('seeked', this._seekListener);
            this._sampleTimer = setInterval(() => this._sampleFrame(), SAMPLE_INTERVAL_MS);
            this._callbacks.onStateChange(true);
            return true;
        } catch (error) {
            asbError('subtitle/audio-sync', 'Failed to initialize Web Audio analyser:', error);
            this.stop({ notify: false });
            this._callbacks.onError('capture_blocked');
            return false;
        }
    }

    stop({ notify = true }: { notify?: boolean } = {}): void {
        const wasListening = this._listening;
        this._listening = false;

        if (this._sampleTimer !== undefined) {
            clearInterval(this._sampleTimer);
            this._sampleTimer = undefined;
        }
        if (this._seekListener) {
            this._video.removeEventListener('seeked', this._seekListener);
            this._seekListener = undefined;
        }
        try {
            this._sourceNode?.disconnect();
        } catch {
            // ignore disconnect errors
        }
        this._sourceNode = undefined;
        this._analyser = undefined;
        this._freqBuffer = undefined;
        this._prevVoiceLinear = null;

        if (this._audioContext) {
            void this._audioContext.close().catch(() => undefined);
            this._audioContext = undefined;
        }

        this._frames = [];
        this._previousResult = undefined;
        this._bestResult = undefined;

        if (notify && wasListening) {
            this._callbacks.onStateChange(false);
        }
    }

    private _handleSeek(): void {
        if (!this._listening || this._lastSampleVideoMs === undefined) return;
        const currentMs = this._video.currentTime * 1000;
        const delta = currentMs - this._lastSampleVideoMs;
        if (delta < -2_000 || delta > SEEK_RESET_THRESHOLD_MS) {
            this._frames = [];
            this._prevVoiceLinear = null;
            this._previousResult = undefined;
            this._lastEvalAtMs = this._activePlaybackMs;
        }
        this._lastSampleVideoMs = currentMs;
    }

    private _sampleFrame(): void {
        if (!this._listening || !this._analyser || !this._audioContext || !this._freqBuffer) return;
        if (this._video.paused || this._video.ended) return;

        if (this._audioContext.state === 'suspended') {
            void this._audioContext.resume().catch(() => undefined);
            return;
        }

        const timeMs = this._video.currentTime * 1000;
        if (!Number.isFinite(timeMs)) return;

        if (this._lastSampleVideoMs !== undefined && timeMs <= this._lastSampleVideoMs) {
            return;
        }
        this._lastSampleVideoMs = timeMs;
        this._activePlaybackMs += SAMPLE_INTERVAL_MS;

        this._analyser.getFloatFrequencyData(this._freqBuffer);
        const { frame, voiceLinear } = extractAudioFeatures(
            this._freqBuffer,
            this._prevVoiceLinear,
            this._audioContext.sampleRate,
            FFT_SIZE,
            timeMs
        );
        this._prevVoiceLinear = voiceLinear;
        this._frames.push(frame);

        if (this._frames.length > MAX_ROLLING_FRAMES) {
            this._frames.shift();
        }

        // Fast-fail if active playback produces all-zero audio (DRM-protected or muted capture)
        if (this._frames.length === SILENT_CHECK_FRAMES) {
            const evalCheck = alignSubtitlesToAudioFrames([], this._frames, { minSpeechMs: MIN_SPEECH_MS });
            if (evalCheck.isSilent) {
                this.stop({ notify: true });
                this._callbacks.onError('silent_stream');
                return;
            }
        }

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

        const evaluation = alignSubtitlesToAudioFrames(primaryCues, this._frames, {
            minSpeechMs: MIN_SPEECH_MS,
        });

        if (evaluation.isSilent && this._frames.length >= SILENT_CHECK_FRAMES) {
            this.stop({ notify: true });
            this._callbacks.onError('silent_stream');
            return;
        }

        if (evaluation.ready && evaluation.result.confidence > 0 && evaluation.result.segments.length > 0) {
            if (!this._bestResult || evaluation.result.confidence > this._bestResult.result.confidence) {
                this._bestResult = { result: evaluation.result, speechCues: evaluation.speechCues };
            }

            const stable = isAudioAlignmentStable(this._previousResult, evaluation.result);
            this._previousResult = evaluation.result;

            if (stable || evaluation.speechDurationMs >= TARGET_SPEECH_MS) {
                const chosen =
                    evaluation.result.confidence >= (this._bestResult?.result.confidence ?? 0)
                        ? { result: evaluation.result, speechCues: evaluation.speechCues }
                        : this._bestResult;

                const track = this._targetTrack;
                this.stop({ notify: true });
                if (chosen.result.confidence >= MIN_ACCEPT_CONFIDENCE) {
                    this._callbacks.onComplete(track, chosen.result, chosen.speechCues);
                } else {
                    this._callbacks.onError('no_match');
                }
                return;
            }
        }

        if (this._activePlaybackMs >= MAX_ACTIVE_PLAYBACK_MS) {
            const best = this._bestResult;
            const track = this._targetTrack;
            this.stop({ notify: true });
            if (best && best.result.confidence >= MIN_ACCEPT_CONFIDENCE) {
                this._callbacks.onComplete(track, best.result, best.speechCues);
            } else {
                this._callbacks.onError('timeout');
            }
        }
    }
}
