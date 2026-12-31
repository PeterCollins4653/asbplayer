import * as ort from 'onnxruntime-web/wasm';
import type { AsrModelStatusResponse } from '@project/common';
import { asbError } from '@project/common/log';

const CACHE_NAME = 'asbplayer-asr-models-v1';
const SAMPLE_RATE = 16000;
const BOS_TOKEN_ID = 1;
const EOS_TOKEN_ID = 2;

interface MoonshineModelConfig {
    readonly repo: string;
    readonly encoderFile: string;
    readonly decoderFile: string;
    readonly tokenizerFile: string;
    readonly approxBytes: number;
}

const MOONSHINE_MODELS: Readonly<Record<string, MoonshineModelConfig>> = {
    ko: {
        repo: 'onnx-community/moonshine-tiny-ko-ONNX',
        encoderFile: 'onnx/encoder_model_quantized.onnx',
        decoderFile: 'onnx/decoder_model_merged_quantized.onnx',
        tokenizerFile: 'tokenizer.json',
        approxBytes: 32_150_000,
    },
    en: {
        repo: 'onnx-community/moonshine-tiny-ONNX',
        encoderFile: 'onnx/encoder_model_quantized.onnx',
        decoderFile: 'onnx/decoder_model_merged_quantized.onnx',
        tokenizerFile: 'tokenizer.json',
        approxBytes: 31_000_000,
    },
};

interface MoonshineTokenizer {
    readonly idToToken: Map<number, string>;
    readonly specialIds: Set<number>;
}

interface LoadedMoonshineModel {
    readonly encoder: ort.InferenceSession;
    readonly decoder: ort.InferenceSession;
    readonly tokenizer: MoonshineTokenizer;
    readonly numLayers: number;
    readonly numHeads: number;
    readonly headDim: number;
}

interface ModelLoadEntry {
    status: 'downloading' | 'ready' | 'error';
    progressPct: number;
    error?: string;
    model?: LoadedMoonshineModel;
    promise?: Promise<LoadedMoonshineModel>;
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

function parseTokenizerJson(json: any): MoonshineTokenizer {
    const idToToken = new Map<number, string>();
    const specialIds = new Set<number>([0, BOS_TOKEN_ID, EOS_TOKEN_ID]);

    const vocab = json?.model?.vocab;
    if (Array.isArray(vocab)) {
        for (let i = 0; i < vocab.length; i++) {
            const entry = vocab[i];
            if (Array.isArray(entry) && typeof entry[0] === 'string') {
                idToToken.set(i, entry[0]);
            }
        }
    } else if (vocab && typeof vocab === 'object') {
        for (const [token, id] of Object.entries(vocab)) {
            if (typeof id === 'number') {
                idToToken.set(id, token);
            }
        }
    }

    if (Array.isArray(json?.added_tokens)) {
        for (const entry of json.added_tokens) {
            if (typeof entry?.id === 'number') {
                if (typeof entry?.content === 'string') {
                    idToToken.set(entry.id, entry.content);
                }
                if (entry?.special) {
                    specialIds.add(entry.id);
                }
            }
        }
    }

    return { idToToken, specialIds };
}

const BYTE_TOKEN_RE = /^<0x([0-9A-Fa-f]{2})>$/;
const utf8Decoder = new TextDecoder('utf-8', { fatal: false });

/** Decodes SentencePiece BPE token IDs with ByteFallback (<0xXX>) into UTF-8 text. */
export function decodeMoonshineTokens(tokenIds: readonly number[], tokenizer: MoonshineTokenizer): string {
    let result = '';
    const pendingBytes: number[] = [];

    const flushBytes = () => {
        if (pendingBytes.length > 0) {
            result += utf8Decoder.decode(Uint8Array.from(pendingBytes));
            pendingBytes.length = 0;
        }
    };

    for (const id of tokenIds) {
        if (tokenizer.specialIds.has(id)) continue;
        const token = tokenizer.idToToken.get(id);
        if (!token) continue;

        const byteMatch = BYTE_TOKEN_RE.exec(token);
        if (byteMatch) {
            pendingBytes.push(parseInt(byteMatch[1], 16));
        } else {
            flushBytes();
            result += token.replace(/▁/g, ' ');
        }
    }
    flushBytes();

    return result.trim();
}

function hasRepetitionLoop(tokens: readonly number[]): boolean {
    const n = tokens.length;
    if (
        n >= 4 &&
        tokens[n - 1] === tokens[n - 2] &&
        tokens[n - 2] === tokens[n - 3] &&
        tokens[n - 3] === tokens[n - 4]
    ) {
        return true;
    }
    if (n >= 8) {
        let same4 = true;
        for (let k = 1; k <= 4; k++) {
            if (tokens[n - k] !== tokens[n - k - 4]) {
                same4 = false;
                break;
            }
        }
        if (same4) return true;
    }
    if (n >= 6) {
        let same3 = true;
        for (let k = 1; k <= 3; k++) {
            if (tokens[n - k] !== tokens[n - k - 3]) {
                same3 = false;
                break;
            }
        }
        if (same3) return true;
    }
    return false;
}

function hfResolveUrl(repo: string, file: string): string {
    return `https://huggingface.co/${repo}/resolve/main/${file}`;
}

export class MoonshineAsrService {
    private readonly _entries = new Map<string, ModelLoadEntry>();
    private _inferenceQueue: Promise<unknown> = Promise.resolve();

    prepareModel(language: string): AsrModelStatusResponse {
        const config = MOONSHINE_MODELS[language];
        if (!config) {
            return { status: 'unsupported', progressPct: 0 };
        }

        const existing = this._entries.get(language);
        if (existing) {
            if (existing.status === 'ready') {
                return { status: 'ready', progressPct: 100 };
            }
            if (existing.status === 'downloading') {
                return { status: 'downloading', progressPct: existing.progressPct };
            }
            // Retry on previous transient error
            this._entries.delete(language);
        }

        const entry: ModelLoadEntry = {
            status: 'downloading',
            progressPct: 1,
        };
        this._entries.set(language, entry);

        entry.promise = this._loadModel(config, entry)
            .then((model) => {
                entry.model = model;
                entry.status = 'ready';
                entry.progressPct = 100;
                return model;
            })
            .catch((error) => {
                entry.status = 'error';
                entry.error = error instanceof Error ? error.message : String(error);
                asbError('subtitle/asr', `Failed to load Moonshine model (${language}):`, error);
                throw error;
            });

        // Prevent unhandled rejection when caller is polling status
        entry.promise.catch(() => undefined);

        return { status: 'downloading', progressPct: entry.progressPct };
    }

    private async _fetchCachedArrayBuffer(
        url: string,
        contentType: string,
        onBytes: (deltaBytes: number) => void
    ): Promise<ArrayBuffer> {
        let cache: Cache | undefined;
        try {
            if (typeof caches !== 'undefined') {
                cache = await caches.open(CACHE_NAME);
                const cached = await cache.match(url);
                if (cached && cached.ok) {
                    const buf = await cached.arrayBuffer();
                    onBytes(buf.byteLength);
                    return buf;
                }
            }
        } catch {
            // Proceed without CacheStorage if unavailable
        }

        const response = await fetch(url);
        if (!response.ok) {
            throw new Error(`HTTP ${response.status} fetching ${url}`);
        }

        let buffer: ArrayBuffer;
        if (response.body) {
            const reader = response.body.getReader();
            const chunks: Uint8Array[] = [];
            let received = 0;
            for (;;) {
                const { done, value } = await reader.read();
                if (done) break;
                if (value) {
                    chunks.push(value);
                    received += value.byteLength;
                    onBytes(value.byteLength);
                }
            }
            const merged = new Uint8Array(received);
            let offset = 0;
            for (const chunk of chunks) {
                merged.set(chunk, offset);
                offset += chunk.byteLength;
            }
            buffer = merged.buffer;
        } else {
            buffer = await response.arrayBuffer();
            onBytes(buffer.byteLength);
        }

        if (cache) {
            try {
                await cache.put(
                    url,
                    new Response(buffer.slice(0), {
                        status: 200,
                        headers: { 'Content-Type': contentType },
                    })
                );
            } catch {
                // Ignore quota / cache write errors; model still works in memory
            }
        }

        return buffer;
    }

    private async _loadModel(config: MoonshineModelConfig, entry: ModelLoadEntry): Promise<LoadedMoonshineModel> {
        ort.env.wasm.numThreads = 1;
        ort.env.wasm.simd = true;
        ort.env.wasm.proxy = false;
        ort.env.wasm.wasmPaths = browser.runtime.getURL('/vad/' as any);

        let downloaded = 0;
        const onBytes = (delta: number) => {
            downloaded += delta;
            const pct = Math.min(95, Math.max(1, Math.round((downloaded / config.approxBytes) * 95)));
            entry.progressPct = pct;
        };

        const encUrl = hfResolveUrl(config.repo, config.encoderFile);
        const decUrl = hfResolveUrl(config.repo, config.decoderFile);
        const tokUrl = hfResolveUrl(config.repo, config.tokenizerFile);

        const [encBuf, decBuf, tokBuf] = await Promise.all([
            this._fetchCachedArrayBuffer(encUrl, 'application/octet-stream', onBytes),
            this._fetchCachedArrayBuffer(decUrl, 'application/octet-stream', onBytes),
            this._fetchCachedArrayBuffer(tokUrl, 'application/json', onBytes),
        ]);

        entry.progressPct = 97;
        const tokenizerJson = JSON.parse(utf8Decoder.decode(new Uint8Array(tokBuf)));
        const tokenizer = parseTokenizerJson(tokenizerJson);

        const [encoder, decoder] = await Promise.all([
            ort.InferenceSession.create(encBuf, {
                executionProviders: ['wasm'],
                graphOptimizationLevel: 'all',
            }),
            ort.InferenceSession.create(decBuf, {
                executionProviders: ['wasm'],
                graphOptimizationLevel: 'all',
            }),
        ]);

        // Infer layer count from past_key_values.<L>.decoder.key inputs
        let maxLayer = -1;
        for (const name of decoder.inputNames) {
            const match = /^past_key_values\.(\d+)\.decoder\.key$/.exec(name);
            if (match) {
                const layerIdx = parseInt(match[1], 10);
                if (layerIdx > maxLayer) maxLayer = layerIdx;
            }
        }
        const numLayers = maxLayer >= 0 ? maxLayer + 1 : 6;

        return {
            encoder,
            decoder,
            tokenizer,
            numLayers,
            numHeads: 8,
            headDim: 36,
        };
    }

    transcribeUtterance(language: string, pcmInt16Base64: string): Promise<string> {
        const task = this._inferenceQueue.then(() => this._runTranscription(language, pcmInt16Base64));
        this._inferenceQueue = task.then(
            () => undefined,
            () => undefined
        );
        return task;
    }

    private async _runTranscription(language: string, pcmInt16Base64: string): Promise<string> {
        const entry = this._entries.get(language);
        let model = entry?.model;
        if (!model) {
            const prep = this.prepareModel(language);
            if (prep.status === 'unsupported') {
                return '';
            }
            const activeEntry = this._entries.get(language);
            if (!activeEntry?.promise) {
                return '';
            }
            model = await activeEntry.promise;
        }

        const pcm = decodeBase64Int16ToFloat32(pcmInt16Base64);
        if (pcm.length < SAMPLE_RATE * 0.4) {
            return '';
        }

        const durationSec = pcm.length / SAMPLE_RATE;
        const maxTokens = Math.min(96, Math.max(12, Math.ceil(durationSec * 14)));

        const audioTensor = new ort.Tensor('float32', pcm, [1, pcm.length]);
        let hiddenStates: ort.Tensor | undefined;
        const encoderKv: Record<string, ort.Tensor> = {};
        let decoderKv: Record<string, ort.Tensor> = {};

        try {
            const encOutputs = await model.encoder.run({ input_values: audioTensor });
            hiddenStates = encOutputs[model.encoder.outputNames[0]];

            const emptyKv = new ort.Tensor('float32', new Float32Array(0), [1, model.numHeads, 0, model.headDim]);
            const generated: number[] = [];
            let currentToken = BOS_TOKEN_ID;

            for (let step = 0; step < maxTokens; step++) {
                const useCache = step > 0;
                const inputIds = new ort.Tensor('int64', BigInt64Array.from([BigInt(currentToken)]), [1, 1]);
                const useCacheTensor = new ort.Tensor('bool', [useCache], [1]);

                const feeds: Record<string, ort.Tensor> = {
                    input_ids: inputIds,
                    encoder_hidden_states: hiddenStates,
                    use_cache_branch: useCacheTensor,
                };

                for (let l = 0; l < model.numLayers; l++) {
                    if (useCache) {
                        feeds[`past_key_values.${l}.decoder.key`] = decoderKv[`decoder.${l}.key`];
                        feeds[`past_key_values.${l}.decoder.value`] = decoderKv[`decoder.${l}.value`];
                        feeds[`past_key_values.${l}.encoder.key`] = encoderKv[`encoder.${l}.key`];
                        feeds[`past_key_values.${l}.encoder.value`] = encoderKv[`encoder.${l}.value`];
                    } else {
                        feeds[`past_key_values.${l}.decoder.key`] = emptyKv;
                        feeds[`past_key_values.${l}.decoder.value`] = emptyKv;
                        feeds[`past_key_values.${l}.encoder.key`] = emptyKv;
                        feeds[`past_key_values.${l}.encoder.value`] = emptyKv;
                    }
                }

                const decOutputs = await model.decoder.run(feeds);
                inputIds.dispose?.();
                useCacheTensor.dispose?.();

                const logitsTensor = decOutputs.logits;
                const logits = logitsTensor.data as Float32Array;
                let bestId = EOS_TOKEN_ID;
                let bestVal = Number.NEGATIVE_INFINITY;
                for (let i = 0; i < logits.length; i++) {
                    if (logits[i] > bestVal) {
                        bestVal = logits[i];
                        bestId = i;
                    }
                }
                logitsTensor.dispose?.();

                // Dispose previous step's decoder KV before swapping in the new present decoder KV
                for (const tensor of Object.values(decoderKv)) {
                    tensor.dispose?.();
                }
                const nextDecoderKv: Record<string, ort.Tensor> = {};
                for (let l = 0; l < model.numLayers; l++) {
                    nextDecoderKv[`decoder.${l}.key`] = decOutputs[`present.${l}.decoder.key`];
                    nextDecoderKv[`decoder.${l}.value`] = decOutputs[`present.${l}.decoder.value`];

                    const encK = decOutputs[`present.${l}.encoder.key`];
                    const encV = decOutputs[`present.${l}.encoder.value`];
                    if (!useCache) {
                        // Step 0 computes the full cross-attention KV cache; retain across all steps!
                        encoderKv[`encoder.${l}.key`] = encK;
                        encoderKv[`encoder.${l}.value`] = encV;
                    } else {
                        // Step >= 1 emits empty [0, 8, 1, 36] placeholder encoder KV; dispose immediately.
                        encK?.dispose?.();
                        encV?.dispose?.();
                    }
                }
                decoderKv = nextDecoderKv;

                if (bestId === EOS_TOKEN_ID) {
                    break;
                }

                generated.push(bestId);
                if (hasRepetitionLoop(generated)) {
                    break;
                }
                currentToken = bestId;
            }

            emptyKv.dispose?.();
            return decodeMoonshineTokens(generated, model.tokenizer);
        } finally {
            audioTensor.dispose?.();
            hiddenStates?.dispose?.();
            for (const tensor of Object.values(decoderKv)) {
                tensor?.dispose?.();
            }
            for (const tensor of Object.values(encoderKv)) {
                tensor?.dispose?.();
            }
        }
    }
}

let sharedAsrService: MoonshineAsrService | undefined;

export function getMoonshineAsrService(): MoonshineAsrService {
    if (!sharedAsrService) {
        sharedAsrService = new MoonshineAsrService();
    }
    return sharedAsrService;
}
