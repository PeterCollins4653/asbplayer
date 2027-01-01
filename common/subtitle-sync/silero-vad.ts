/**
 * Pure-TypeScript 16 kHz Silero VAD v6.3 inference engine.
 *
 * Direct port of Chimahon PR #288's SileroVad.kt: runs the 6-layer network
 * (periodic Hann 256-point STFT -> 4x Conv1d+ReLU -> 128-unit LSTM -> 1x1 Conv+Sigmoid)
 * directly from the MIT-licensed float32 weight asset (`silero_vad_16k.bin`) with zero external
 * dependencies and exact numerical parity to official `silero_vad.onnx` v6.3.
 */

export const SILERO_VAD_SAMPLE_RATE = 16_000;
export const SILERO_VAD_CHUNK_SAMPLES = 512;
export const SILERO_VAD_FRAME_MS = 32;

const CONTEXT_SAMPLES = 64;
const REFLECT_PAD = 64;
const FFT_SIZE = 256;
const STFT_HOP = 128;
const STFT_BINS = 129;
const STFT_FRAMES = 4;
const HIDDEN = 128;
const PCM_SCALE = 1 / 32768;
const MAGIC = 0x44415653; // "SVAD" little-endian
const VERSION = 1;
const TOTAL_FLOATS =
    128 * 129 * 3 + 128 + 64 * 128 * 3 + 64 + 64 * 64 * 3 + 64 + 128 * 64 * 3 + 128 + 512 * 128 * 2 + 512 * 2 + 128 + 1;
const EXPECTED_BYTES = 8 + TOTAL_FLOATS * 4;

const HANN_WINDOW = new Float32Array(FFT_SIZE);
for (let n = 0; n < FFT_SIZE; n++) {
    HANN_WINDOW[n] = Math.fround(0.5 * (1.0 - Math.cos((2.0 * Math.PI * n) / FFT_SIZE)));
}

const BIT_REVERSE = new Int32Array(FFT_SIZE);
for (let i = 0; i < FFT_SIZE; i++) {
    let rev = 0;
    let x = i;
    for (let b = 0; b < 8; b++) {
        rev = (rev << 1) | (x & 1);
        x >>>= 1;
    }
    BIT_REVERSE[i] = rev;
}

const TWIDDLE_COS = new Float32Array(FFT_SIZE / 2);
const TWIDDLE_SIN = new Float32Array(FFT_SIZE / 2);
for (let k = 0; k < FFT_SIZE / 2; k++) {
    const angle = (-2.0 * Math.PI * k) / FFT_SIZE;
    TWIDDLE_COS[k] = Math.fround(Math.cos(angle));
    TWIDDLE_SIN[k] = Math.fround(Math.sin(angle));
}

interface SileroVadWeights {
    readonly enc0W: Float32Array;
    readonly enc0B: Float32Array;
    readonly enc1W: Float32Array;
    readonly enc1B: Float32Array;
    readonly enc2W: Float32Array;
    readonly enc2B: Float32Array;
    readonly enc3W: Float32Array;
    readonly enc3B: Float32Array;
    readonly lstmWih: Float32Array;
    readonly lstmWhh: Float32Array;
    readonly lstmBias: Float32Array;
    readonly decW: Float32Array;
    readonly decB: number;
}

function sigmoid(x: number): number {
    return 1.0 / (1.0 + Math.exp(-x));
}

// Precondition: im is zero-filled before calling fft256.
function fft256(re: Float32Array, im: Float32Array): void {
    for (let i = 0; i < FFT_SIZE; i++) {
        const j = BIT_REVERSE[i];
        if (i < j) {
            const tr = re[i];
            re[i] = re[j];
            re[j] = tr;
        }
    }
    let size = 2;
    while (size <= FFT_SIZE) {
        const half = size >>> 1;
        const step = FFT_SIZE / size;
        for (let i = 0; i < FFT_SIZE; i += size) {
            let k = 0;
            for (let j = 0; j < half; j++) {
                const wr = TWIDDLE_COS[k];
                const wi = TWIDDLE_SIN[k];
                const uIdx = i + j;
                const vIdx = uIdx + half;
                const tr = wr * re[vIdx] - wi * im[vIdx];
                const ti = wr * im[vIdx] + wi * re[vIdx];
                re[vIdx] = re[uIdx] - tr;
                im[vIdx] = im[uIdx] - ti;
                re[uIdx] += tr;
                im[uIdx] += ti;
                k += step;
            }
        }
        size <<= 1;
    }
}

function conv1dRelu(
    input: Float32Array,
    inCh: number,
    inLen: number,
    weight: Float32Array,
    bias: Float32Array,
    outCh: number,
    stride: number,
    out: Float32Array
): void {
    const outLen = Math.floor((inLen - 1) / stride) + 1;
    for (let oc = 0; oc < outCh; oc++) {
        const wOutBase = oc * inCh * 3;
        const outBase = oc * outLen;
        for (let ot = 0; ot < outLen; ot++) {
            const t1 = ot * stride;
            const t0 = t1 - 1;
            const t2 = t1 + 1;
            const has0 = t0 >= 0;
            const has2 = t2 < inLen;
            let sum = bias[oc];
            let wIdx = wOutBase;
            let iIdx = 0;
            for (let ic = 0; ic < inCh; ic++) {
                if (has0) sum += input[iIdx + t0] * weight[wIdx];
                sum += input[iIdx + t1] * weight[wIdx + 1];
                if (has2) sum += input[iIdx + t2] * weight[wIdx + 2];
                wIdx += 3;
                iIdx += inLen;
            }
            out[outBase + ot] = sum > 0 ? sum : 0;
        }
    }
}

function parseWeights(buffer: ArrayBuffer | Uint8Array): SileroVadWeights {
    const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
    if (bytes.byteLength !== EXPECTED_BYTES) {
        throw new Error(`Unexpected Silero VAD weight size: ${bytes.byteLength} (expected ${EXPECTED_BYTES})`);
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const magic = view.getUint32(0, true);
    const version = view.getUint32(4, true);
    if (magic !== MAGIC || version !== VERSION) {
        throw new Error('Invalid Silero VAD weight header');
    }

    let offset = 8;
    const next = (count: number): Float32Array => {
        const arr = new Float32Array(count);
        for (let i = 0; i < count; i++) {
            arr[i] = view.getFloat32(offset, true);
            offset += 4;
        }
        return arr;
    };

    const enc0W = next(128 * 129 * 3);
    const enc0B = next(128);
    const enc1W = next(64 * 128 * 3);
    const enc1B = next(64);
    const enc2W = next(64 * 64 * 3);
    const enc2B = next(64);
    const enc3W = next(128 * 64 * 3);
    const enc3B = next(128);
    const lstmWih = next(512 * 128);
    const lstmWhh = next(512 * 128);
    const biasIh = next(512);
    const biasHh = next(512);
    const lstmBias = new Float32Array(512);
    for (let i = 0; i < 512; i++) {
        lstmBias[i] = biasIh[i] + biasHh[i];
    }
    const decW = next(128);
    const decB = next(1)[0];

    return {
        enc0W,
        enc0B,
        enc1W,
        enc1B,
        enc2W,
        enc2B,
        enc3W,
        enc3B,
        lstmWih,
        lstmWhh,
        lstmBias,
        decW,
        decB,
    };
}

/** Stateful streaming session for consecutive 512-sample (32 ms) 16 kHz frames. */
export class SileroVadSession {
    private readonly _weights: SileroVadWeights;
    private readonly _padded = new Float32Array(CONTEXT_SAMPLES + SILERO_VAD_CHUNK_SAMPLES + REFLECT_PAD);
    private readonly _fftRe = new Float32Array(FFT_SIZE);
    private readonly _fftIm = new Float32Array(FFT_SIZE);
    private readonly _stft = new Float32Array(STFT_BINS * STFT_FRAMES);
    private readonly _enc0 = new Float32Array(128 * 4);
    private readonly _enc1 = new Float32Array(64 * 2);
    private readonly _enc2 = new Float32Array(64);
    private readonly _enc3 = new Float32Array(128);
    private readonly _h = new Float32Array(HIDDEN);
    private readonly _c = new Float32Array(HIDDEN);
    private readonly _gates = new Float32Array(HIDDEN * 4);
    private _hasContext = false;

    constructor(weights: SileroVadWeights) {
        this._weights = weights;
    }

    reset(): void {
        this._padded.fill(0);
        this._h.fill(0);
        this._c.fill(0);
        this._hasContext = false;
    }

    scoreInt16(pcm16: Int16Array): Float32Array {
        const frames = Math.floor(pcm16.length / SILERO_VAD_CHUNK_SAMPLES);
        if (frames === 0) return new Float32Array(0);
        const probabilities = new Float32Array(frames);

        for (let frame = 0; frame < frames; frame++) {
            const srcOffset = frame * SILERO_VAD_CHUNK_SAMPLES;
            if (!this._hasContext) {
                this._padded.fill(0, 0, CONTEXT_SAMPLES);
                this._hasContext = true;
            } else {
                this._padded.copyWithin(0, SILERO_VAD_CHUNK_SAMPLES, SILERO_VAD_CHUNK_SAMPLES + CONTEXT_SAMPLES);
            }
            for (let i = 0; i < SILERO_VAD_CHUNK_SAMPLES; i++) {
                this._padded[CONTEXT_SAMPLES + i] = pcm16[srcOffset + i] * PCM_SCALE;
            }
            probabilities[frame] = this._runCurrentPaddedFrame();
        }
        return probabilities;
    }

    private _runCurrentPaddedFrame(): number {
        const padded = this._padded;
        // ONNX reflect pad [0, 64] mirrors around the final sample without repeating it.
        const lastIdx = CONTEXT_SAMPLES + SILERO_VAD_CHUNK_SAMPLES - 1;
        for (let i = 0; i < REFLECT_PAD; i++) {
            padded[lastIdx + 1 + i] = padded[lastIdx - 1 - i];
        }

        this._computeStft();
        const w = this._weights;
        conv1dRelu(this._stft, STFT_BINS, STFT_FRAMES, w.enc0W, w.enc0B, 128, 1, this._enc0);
        conv1dRelu(this._enc0, 128, 4, w.enc1W, w.enc1B, 64, 2, this._enc1);
        conv1dRelu(this._enc1, 64, 2, w.enc2W, w.enc2B, 64, 2, this._enc2);
        conv1dRelu(this._enc2, 64, 1, w.enc3W, w.enc3B, 128, 1, this._enc3);
        return this._lstmAndHead();
    }

    private _computeStft(): void {
        const padded = this._padded;
        const re = this._fftRe;
        const im = this._fftIm;
        const out = this._stft;

        for (let f = 0; f < STFT_FRAMES; f++) {
            const base = f * STFT_HOP;
            for (let n = 0; n < FFT_SIZE; n++) {
                re[n] = padded[base + n] * HANN_WINDOW[n];
                im[n] = 0;
            }
            fft256(re, im);
            for (let k = 0; k < STFT_BINS; k++) {
                const r = re[k];
                const i = im[k];
                out[k * STFT_FRAMES + f] = Math.sqrt(r * r + i * i);
            }
        }
    }

    private _lstmAndHead(): number {
        const x = this._enc3;
        const h = this._h;
        const c = this._c;
        const gates = this._gates;
        const wIh = this._weights.lstmWih;
        const wHh = this._weights.lstmWhh;
        const bias = this._weights.lstmBias;

        for (let g = 0; g < HIDDEN * 4; g++) {
            let sum = bias[g];
            const row = g * HIDDEN;
            for (let j = 0; j < HIDDEN; j++) {
                sum += wIh[row + j] * x[j] + wHh[row + j] * h[j];
            }
            gates[g] = sum;
        }

        const decW = this._weights.decW;
        let logit = this._weights.decB;
        for (let j = 0; j < HIDDEN; j++) {
            const iGate = sigmoid(gates[j]);
            const fGate = sigmoid(gates[HIDDEN + j]);
            const gGate = Math.tanh(gates[HIDDEN * 2 + j]);
            const oGate = sigmoid(gates[HIDDEN * 3 + j]);
            const nextC = fGate * c[j] + iGate * gGate;
            const nextH = oGate * Math.tanh(nextC);
            c[j] = nextC;
            h[j] = nextH;
            if (nextH > 0) logit += nextH * decW[j];
        }
        return sigmoid(logit);
    }
}

export class SileroVad {
    private readonly _weights: SileroVadWeights;

    private constructor(weights: SileroVadWeights) {
        this._weights = weights;
    }

    static fromBuffer(buffer: ArrayBuffer | Uint8Array): SileroVad {
        return new SileroVad(parseWeights(buffer));
    }

    createSession(): SileroVadSession {
        return new SileroVadSession(this._weights);
    }

    /** Stateless batch scoring (equivalent to a fresh SileroVadSession). */
    score(pcm16: Int16Array): Float32Array {
        return this.createSession().scoreInt16(pcm16);
    }
}
