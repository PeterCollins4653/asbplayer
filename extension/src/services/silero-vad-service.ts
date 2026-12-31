import * as ort from 'onnxruntime-web/wasm';

const SAMPLE_RATE = 16000;
const FRAME_SAMPLES = 512; // 32 ms at 16 kHz
const CONTEXT_SAMPLES = 64; // Mandatory 64-sample rolling context tail for Silero VAD v5
const WINDOW_SAMPLES = FRAME_SAMPLES + CONTEXT_SAMPLES; // 576 samples
const STATE_SIZE = 2 * 1 * 128; // [2, 1, 128] LSTM state
const SESSION_TTL_MS = 5 * 60_000;

interface VadSessionState {
    state: Float32Array;
    context: Float32Array;
    lastUsedAt: number;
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

export class SileroVadService {
    private _sessionPromise?: Promise<ort.InferenceSession>;
    private readonly _sessions = new Map<string, VadSessionState>();
    private readonly _srTensor = new ort.Tensor('int64', BigInt64Array.from([BigInt(SAMPLE_RATE)]), [1]);
    // ONNX Runtime WASM single-threaded sessions reject concurrent run() calls ("Session already started"),
    // so serialize inference across tabs through a lightweight queue.
    private _inferenceQueue: Promise<unknown> = Promise.resolve();

    private _getSession(): Promise<ort.InferenceSession> {
        if (!this._sessionPromise) {
            this._sessionPromise = this._createSession().catch((error) => {
                this._sessionPromise = undefined;
                throw error;
            });
        }
        return this._sessionPromise;
    }

    private async _createSession(): Promise<ort.InferenceSession> {
        ort.env.wasm.numThreads = 1;
        ort.env.wasm.simd = true;
        ort.env.wasm.proxy = false;
        // WXT resolves public paths via browser.runtime.getURL; cast because '/vad/' is a directory prefix.
        ort.env.wasm.wasmPaths = browser.runtime.getURL('/vad/' as any);

        const modelUrl = browser.runtime.getURL('/vad/silero_vad.onnx');
        const response = await fetch(modelUrl);
        if (!response.ok) {
            throw new Error(`Failed to fetch Silero VAD model (${response.status})`);
        }
        const modelBuffer = await response.arrayBuffer();

        return ort.InferenceSession.create(modelBuffer, {
            executionProviders: ['wasm'],
            graphOptimizationLevel: 'all',
        });
    }

    private _pruneStaleSessions(now: number): void {
        for (const [id, entry] of this._sessions) {
            if (now - entry.lastUsedAt > SESSION_TTL_MS) {
                this._sessions.delete(id);
            }
        }
    }

    private _getOrCreateSessionState(sessionId: string, reset?: boolean): VadSessionState {
        const now = Date.now();
        this._pruneStaleSessions(now);

        let entry = this._sessions.get(sessionId);
        if (!entry || reset) {
            entry = {
                state: new Float32Array(STATE_SIZE),
                context: new Float32Array(CONTEXT_SAMPLES),
                lastUsedAt: now,
            };
            this._sessions.set(sessionId, entry);
        } else {
            entry.lastUsedAt = now;
        }
        return entry;
    }

    inferPcm(sessionId: string, pcmInt16Base64: string, reset?: boolean): Promise<number[]> {
        const task = this._inferenceQueue.then(() => this._runInference(sessionId, pcmInt16Base64, reset));
        // Keep the queue alive even if an individual call rejects.
        this._inferenceQueue = task.then(
            () => undefined,
            () => undefined
        );
        return task;
    }

    private async _runInference(sessionId: string, pcmInt16Base64: string, reset?: boolean): Promise<number[]> {
        const pcm = decodeBase64Int16ToFloat32(pcmInt16Base64);
        const frameCount = Math.floor(pcm.length / FRAME_SAMPLES);
        if (frameCount === 0) {
            if (reset) {
                this._getOrCreateSessionState(sessionId, true);
            }
            return [];
        }

        const session = await this._getSession();
        const sessionState = this._getOrCreateSessionState(sessionId, reset);
        const probabilities: number[] = new Array(frameCount);
        const inputBuffer = new Float32Array(WINDOW_SAMPLES);

        for (let i = 0; i < frameCount; i++) {
            const offset = i * FRAME_SAMPLES;
            inputBuffer.set(sessionState.context, 0);
            inputBuffer.set(pcm.subarray(offset, offset + FRAME_SAMPLES), CONTEXT_SAMPLES);

            const inputTensor = new ort.Tensor('float32', inputBuffer, [1, WINDOW_SAMPLES]);
            const stateTensor = new ort.Tensor('float32', sessionState.state, [2, 1, 128]);
            const outputs = await session.run({
                input: inputTensor,
                state: stateTensor,
                sr: this._srTensor,
            });

            const outData = outputs.output?.data as Float32Array | undefined;
            const rawProb = outData && outData.length > 0 ? outData[0] : 0;
            probabilities[i] = Number.isFinite(rawProb) ? Math.max(0, Math.min(1, rawProb)) : 0;

            const nextStateTensor = outputs.stateN ?? outputs.state;
            if (nextStateTensor?.data) {
                sessionState.state = new Float32Array(nextStateTensor.data as Float32Array);
            }

            sessionState.context.set(inputBuffer.subarray(WINDOW_SAMPLES - CONTEXT_SAMPLES));
            sessionState.lastUsedAt = Date.now();

            inputTensor.dispose?.();
            stateTensor.dispose?.();
            outputs.output?.dispose?.();
            nextStateTensor?.dispose?.();
        }

        return probabilities;
    }

    disposeSession(sessionId: string): void {
        this._sessions.delete(sessionId);
    }
}

let sharedService: SileroVadService | undefined;

export function getSileroVadService(): SileroVadService {
    if (!sharedService) {
        sharedService = new SileroVadService();
    }
    return sharedService;
}
