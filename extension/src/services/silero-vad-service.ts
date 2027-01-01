import { SileroVad } from '@project/common/subtitle-sync';
import type { SileroVadSession } from '@project/common/subtitle-sync';

const SESSION_TTL_MS = 5 * 60_000;

interface VadSessionEntry {
    readonly session: SileroVadSession;
    lastUsedAt: number;
}

function decodeBase64ToInt16(base64: string): Int16Array {
    const binary = atob(base64);
    const byteLength = binary.length;
    const sampleCount = Math.floor(byteLength / 2);
    const bytes = new Uint8Array(byteLength);
    for (let i = 0; i < byteLength; i++) {
        bytes[i] = binary.charCodeAt(i);
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, sampleCount * 2);
    const out = new Int16Array(sampleCount);
    for (let i = 0; i < sampleCount; i++) {
        out[i] = view.getInt16(i * 2, true);
    }
    return out;
}

/**
 * Pure-TypeScript 16 kHz Silero VAD v6.3 service backed by bundled `silero_vad_16k.bin`
 * (~888 KiB compressed, zero WASM/ONNX dependencies). Runs directly in `background.ts`
 * on both Firefox MV2 and Chrome MV3.
 */
export class SileroVadService {
    private _vadPromise?: Promise<SileroVad>;
    private readonly _sessions = new Map<string, VadSessionEntry>();

    private _getVad(): Promise<SileroVad> {
        if (!this._vadPromise) {
            this._vadPromise = this._loadVad().catch((error) => {
                this._vadPromise = undefined;
                throw error;
            });
        }
        return this._vadPromise;
    }

    private async _loadVad(): Promise<SileroVad> {
        const modelUrl = browser.runtime.getURL('/vad/silero_vad_16k.bin');
        const response = await fetch(modelUrl);
        if (!response.ok) {
            throw new Error(`Failed to fetch Silero VAD v6.3 weights (${response.status})`);
        }
        const buffer = await response.arrayBuffer();
        return SileroVad.fromBuffer(buffer);
    }

    private _pruneStaleSessions(now: number): void {
        for (const [id, entry] of this._sessions) {
            if (now - entry.lastUsedAt > SESSION_TTL_MS) {
                this._sessions.delete(id);
            }
        }
    }

    async inferPcm(sessionId: string, pcmInt16Base64: string, reset?: boolean): Promise<number[]> {
        const pcm16 = decodeBase64ToInt16(pcmInt16Base64);
        const vad = await this._getVad();

        const now = Date.now();
        this._pruneStaleSessions(now);

        let entry = this._sessions.get(sessionId);
        if (!entry) {
            entry = { session: vad.createSession(), lastUsedAt: now };
            this._sessions.set(sessionId, entry);
        } else {
            if (reset) {
                entry.session.reset();
            }
            entry.lastUsedAt = now;
        }

        const probs = entry.session.scoreInt16(pcm16);
        return Array.from(probs);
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
