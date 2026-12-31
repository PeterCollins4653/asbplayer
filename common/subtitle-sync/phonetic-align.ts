import type { SubtitleAlignmentResult, TimingCue } from '@project/common/subtitle-sync/align';
import type { SpeechProbabilityFrame } from '@project/common/subtitle-sync/audio-vad';

export interface TextTimingCue extends TimingCue {
    readonly text: string;
}

export type SubtitleAsrLanguage = 'ko' | 'ja' | 'zh' | 'es' | 'en' | 'other';

export interface UtteranceMatchCandidate {
    readonly offsetMs: number;
    readonly score: number;
    readonly matchedLength: number;
    readonly subStartMs: number;
    readonly subEndMs: number;
}

export interface UtteranceMatchResult {
    readonly normalizedQuery: string;
    readonly queryLength: number;
    readonly best: UtteranceMatchCandidate | null;
    readonly runnerUpScore: number;
    readonly margin: number;
    readonly candidates: readonly UtteranceMatchCandidate[];
}

export interface ConsensusLockResult {
    readonly locked: boolean;
    readonly offsetMs: number;
    readonly confidence: number;
    readonly matchedUtterances: number;
}

// Standard Hangul compatibility jamo tables
const CHOSEONG = [
    'ㄱ',
    'ㄲ',
    'ㄴ',
    'ㄷ',
    'ㄸ',
    'ㄹ',
    'ㅁ',
    'ㅂ',
    'ㅃ',
    'ㅅ',
    'ㅆ',
    'ㅇ',
    'ㅈ',
    'ㅉ',
    'ㅊ',
    'ㅋ',
    'ㅌ',
    'ㅍ',
    'ㅎ',
] as const;

const JUNGSEONG = [
    'ㅏ',
    'ㅐ',
    'ㅑ',
    'ㅒ',
    'ㅓ',
    'ㅔ',
    'ㅕ',
    'ㅖ',
    'ㅗ',
    'ㅘ',
    'ㅙ',
    'ㅚ',
    'ㅛ',
    'ㅜ',
    'ㅝ',
    'ㅞ',
    'ㅟ',
    'ㅠ',
    'ㅡ',
    'ㅢ',
    'ㅣ',
] as const;

// Coda index (1..27) -> Choseong index (0..18) for 연음 (liaison) before silent ㅇ
const SINGLE_CODA_TO_ONSET: Readonly<Record<number, number>> = {
    1: 0, // ㄱ
    2: 1, // ㄲ
    4: 2, // ㄴ
    7: 3, // ㄷ
    8: 5, // ㄹ
    16: 6, // ㅁ
    17: 7, // ㅂ
    19: 9, // ㅅ
    20: 10, // ㅆ
    22: 12, // ㅈ
    23: 14, // ㅊ
    24: 15, // ㅋ
    25: 16, // ㅌ
    26: 17, // ㅍ
};

// Double coda (1..27) -> [remaining coda index, liaised onset index]
const DOUBLE_CODA_LIAISON: Readonly<Record<number, readonly [number, number]>> = {
    3: [1, 9], // ㄳ -> ㄱ + ㅅ
    5: [4, 12], // ㄵ -> ㄴ + ㅈ
    9: [8, 0], // ㄺ -> ㄹ + ㄱ
    10: [8, 6], // ㄻ -> ㄹ + ㅁ
    11: [8, 7], // ㄼ -> ㄹ + ㅂ
    12: [8, 9], // ㄽ -> ㄹ + ㅅ
    13: [8, 16], // ㄾ -> ㄹ + ㅌ
    14: [8, 17], // ㄿ -> ㄹ + ㅍ
    18: [17, 9], // ㅄ -> ㅂ + ㅅ
};

// 7-coda neutralization (받침 7종성); velar nasal ㅇ uses 'ŋ' so it stays distinct from dropped silent onset ㅇ
const NEUTRALIZED_CODA: readonly string[] = [
    '', // 0: none
    'ㄱ', // 1: ㄱ
    'ㄱ', // 2: ㄲ
    'ㄱ', // 3: ㄳ
    'ㄴ', // 4: ㄴ
    'ㄴ', // 5: ㄵ
    'ㄴ', // 6: ㄶ
    'ㄷ', // 7: ㄷ
    'ㄹ', // 8: ㄹ
    'ㄱ', // 9: ㄺ
    'ㅁ', // 10: ㄻ
    'ㄹ', // 11: ㄼ
    'ㄹ', // 12: ㄽ
    'ㄹ', // 13: ㄾ
    'ㅂ', // 14: ㄿ
    'ㄹ', // 15: ㅀ
    'ㅁ', // 16: ㅁ
    'ㅂ', // 17: ㅂ
    'ㅂ', // 18: ㅄ
    'ㄷ', // 19: ㅅ
    'ㄷ', // 20: ㅆ
    'ŋ', // 21: ㅇ (/ŋ/)
    'ㄷ', // 22: ㅈ
    'ㄷ', // 23: ㅊ
    'ㄱ', // 24: ㅋ
    'ㄷ', // 25: ㅌ
    'ㅂ', // 26: ㅍ
    'ㄷ', // 27: ㅎ
];

// Modern Seoul vowel mergers
const NORMALIZED_VOWEL: Readonly<Record<string, string>> = {
    ㅐ: 'ㅔ',
    ㅒ: 'ㅖ',
    ㅙ: 'ㅞ',
    ㅚ: 'ㅞ',
};

// Acoustic confusability groups for Korean ASR (partial credit +1.0 instead of -1.5 mismatch)
const CONFUSABLE_GROUPS: readonly (readonly string[])[] = [
    ['ㄱ', 'ㄲ', 'ㅋ'],
    ['ㄷ', 'ㄸ', 'ㅌ'],
    ['ㅂ', 'ㅃ', 'ㅍ'],
    ['ㅅ', 'ㅆ'],
    ['ㅈ', 'ㅉ', 'ㅊ'],
    ['ㄴ', 'ㄹ'],
    ['ㅗ', 'ㅜ'],
    ['ㅛ', 'ㅠ'],
    ['ㅓ', 'ㅡ'],
    ['ㅏ', 'ㅓ'],
    ['ㅔ', 'ㅣ'],
    ['ㅁ', 'ㄴ'],
];

const CONFUSABLE_PAIRS = new Set<string>();
for (const group of CONFUSABLE_GROUPS) {
    for (let i = 0; i < group.length; i++) {
        for (let j = i + 1; j < group.length; j++) {
            CONFUSABLE_PAIRS.add(`${group[i]}|${group[j]}`);
            CONFUSABLE_PAIRS.add(`${group[j]}|${group[i]}`);
        }
    }
}

const SPANISH_HINT_REGEX = /[áéíóúüñ¿¡]|\b(que|los|las|una|por|con|para|pero|como|está|eso|esto|aquí|ahora)\b/gi;

/** Removes ASS/HTML tags, sound-effect brackets, music notes, and speaker labels before phonetic projection. */
export function stripNonSpokenSubtitleMarkup(text: string): string {
    return text
        .replace(/\{[^}]*\}/g, ' ')
        .replace(/<[^>]*>/g, ' ')
        .replace(/\[[^\]]*\]/g, ' ')
        .replace(/\([^)]*\)/g, ' ')
        .replace(/（[^）]*）/g, ' ')
        .replace(/【[^】]*】/g, ' ')
        .replace(/♪[^♪]*♪/g, ' ')
        .replace(/[♪♫♬]/g, ' ')
        .replace(/^\s*[-–—]\s*/gm, ' ')
        .replace(/^\s*[^\s:：]{1,12}[:：]\s*/gm, ' ')
        .trim();
}

/** Detects the dominant spoken script/language of a subtitle track to select the appropriate ASR model. */
export function detectSubtitleLanguage(cues: readonly TextTimingCue[]): SubtitleAsrLanguage {
    let hangul = 0;
    let kana = 0;
    let cjk = 0;
    let latin = 0;
    let spanishHits = 0;

    const step = Math.max(1, Math.floor(cues.length / 200));
    let sampled = 0;

    for (let idx = 0; idx < cues.length && sampled < 200; idx += step) {
        const cleaned = stripNonSpokenSubtitleMarkup(cues[idx].text);
        if (cleaned.length === 0) continue;
        sampled++;

        const spanishMatches = cleaned.match(SPANISH_HINT_REGEX);
        if (spanishMatches) {
            spanishHits += spanishMatches.length;
        }

        for (let i = 0; i < cleaned.length; i++) {
            const code = cleaned.charCodeAt(i);
            if ((code >= 0xac00 && code <= 0xd7a3) || (code >= 0x3131 && code <= 0x318e)) {
                hangul++;
            } else if (code >= 0x3040 && code <= 0x30ff) {
                kana++;
            } else if (code >= 0x4e00 && code <= 0x9fff) {
                cjk++;
            } else if (
                (code >= 0x41 && code <= 0x5a) ||
                (code >= 0x61 && code <= 0x7a) ||
                (code >= 0xc0 && code <= 0xff)
            ) {
                latin++;
            }
        }
    }

    const total = hangul + kana + cjk + latin;
    if (total < 10) return 'other';

    if (hangul / total >= 0.25) return 'ko';
    if (kana / total >= 0.12) return 'ja';
    if (cjk / total >= 0.3) return 'zh';
    if (latin / total >= 0.5) {
        return spanishHits >= Math.max(4, sampled * 0.12) ? 'es' : 'en';
    }
    return 'other';
}

interface HangulSyllable {
    l: number;
    v: number;
    t: number;
}

/**
 * Projects Korean text into a normalized phonological Jamo stream Φ(text) applying:
 * - Hangul syllable decomposition (L, V, T)
 * - Liaison (연음화) across word/syllable boundaries before silent ㅇ
 * - ㅎ-deletion before vowels (좋아 -> 조아, 않아 -> 아나)
 * - 7-coda neutralization (받침 7종성)
 * - Modern Seoul vowel mergers (ㅐ/ㅔ, ㅒ/ㅖ, ㅙ/ㅚ/ㅞ)
 */
export function projectKoreanPhonology(text: string): string {
    const cleaned = stripNonSpokenSubtitleMarkup(text);
    if (!cleaned) return '';

    const tokens: Array<HangulSyllable | string> = [];
    for (let i = 0; i < cleaned.length; i++) {
        const code = cleaned.charCodeAt(i);
        if (code >= 0xac00 && code <= 0xd7a3) {
            const offset = code - 0xac00;
            tokens.push({
                l: Math.floor(offset / 588),
                v: Math.floor((offset % 588) / 28),
                t: offset % 28,
            });
        } else if (code >= 0x3131 && code <= 0x3163) {
            const ch = cleaned[i];
            tokens.push(NORMALIZED_VOWEL[ch] ?? ch);
        } else if ((code >= 0x30 && code <= 0x39) || (code >= 0x41 && code <= 0x5a) || (code >= 0x61 && code <= 0x7a)) {
            tokens.push(cleaned[i].toLowerCase());
        }
    }

    // Apply liaison (연음화) and ㅎ-deletion between consecutive Hangul syllables
    for (let i = 0; i < tokens.length - 1; i++) {
        const cur = tokens[i];
        const next = tokens[i + 1];
        if (typeof cur === 'string' || typeof next === 'string') continue;
        if (cur.t === 0 || next.l !== 11) continue; // next must start with silent ㅇ

        if (cur.t === 27) {
            // ㅎ before vowel is silent (좋아 -> 조아)
            cur.t = 0;
        } else if (cur.t === 6) {
            // ㄶ before vowel -> ㄴ liaises (않아 -> 아나)
            cur.t = 0;
            next.l = 2;
        } else if (cur.t === 15) {
            // ㅀ before vowel -> ㄹ liaises (싫어 -> 시러)
            cur.t = 0;
            next.l = 5;
        } else if (cur.t in SINGLE_CODA_TO_ONSET) {
            next.l = SINGLE_CODA_TO_ONSET[cur.t];
            cur.t = 0;
        } else if (cur.t in DOUBLE_CODA_LIAISON) {
            const [remCoda, nextOnset] = DOUBLE_CODA_LIAISON[cur.t];
            cur.t = remCoda;
            next.l = nextOnset;
        }
    }

    let out = '';
    for (const token of tokens) {
        if (typeof token === 'string') {
            out += token;
            continue;
        }
        // Omit silent initial ㅇ (l === 11) so vowel-initial syllables don't inflate spurious matches
        if (token.l !== 11) {
            out += CHOSEONG[token.l];
        }
        const rawVowel = JUNGSEONG[token.v];
        out += NORMALIZED_VOWEL[rawVowel] ?? rawVowel;
        if (token.t !== 0) {
            out += NEUTRALIZED_CODA[token.t];
        }
    }

    return out;
}

/** Language-aware phonetic text normalization used for both subtitle indexing and ASR output. */
export function projectTextToPhonemes(text: string, language: SubtitleAsrLanguage): string {
    if (language === 'ko') {
        return projectKoreanPhonology(text);
    }

    const cleaned = stripNonSpokenSubtitleMarkup(text);
    if (!cleaned) return '';

    if (language === 'ja') {
        let out = '';
        for (let i = 0; i < cleaned.length; i++) {
            const code = cleaned.charCodeAt(i);
            if (code >= 0x30a1 && code <= 0x30f6) {
                // Fold Katakana -> Hiragana
                out += String.fromCharCode(code - 0x60);
            } else if ((code >= 0x3041 && code <= 0x3096) || (code >= 0x4e00 && code <= 0x9fff)) {
                out += cleaned[i];
            } else if (
                (code >= 0x30 && code <= 0x39) ||
                (code >= 0x41 && code <= 0x5a) ||
                (code >= 0x61 && code <= 0x7a)
            ) {
                out += cleaned[i].toLowerCase();
            }
        }
        return out;
    }

    if (language === 'zh') {
        let out = '';
        for (let i = 0; i < cleaned.length; i++) {
            const code = cleaned.charCodeAt(i);
            if (
                (code >= 0x4e00 && code <= 0x9fff) ||
                (code >= 0x30 && code <= 0x39) ||
                (code >= 0x41 && code <= 0x5a) ||
                (code >= 0x61 && code <= 0x7a)
            ) {
                out += cleaned[i].toLowerCase();
            }
        }
        return out;
    }

    // Latin (en / es / other): fold accents, lowercase, strip punctuation/spaces, collapse consecutive duplicates
    return cleaned
        .normalize('NFD')
        .replace(/[\u0300-\u036f]/g, '')
        .toLowerCase()
        .replace(/[^a-z0-9]/g, '')
        .replace(/(.)\1+/g, '$1');
}

function phonemeSimilarity(a: string, b: string): number {
    if (a === b) return 2.0;
    if (CONFUSABLE_PAIRS.has(`${a}|${b}`)) return 1.0;
    return -1.5;
}

const GAP_PENALTY = -1.5;

interface SwAlignment {
    readonly score: number;
    readonly qStart: number;
    readonly qEnd: number;
    readonly rStart: number;
    readonly rEnd: number;
}

/** Local Smith-Waterman alignment with traceback between query and a slice of reference stream. */
function smithWatermanLocal(query: string, refSlice: string): SwAlignment {
    const m = query.length;
    const n = refSlice.length;
    if (m === 0 || n === 0) {
        return { score: 0, qStart: 0, qEnd: 0, rStart: 0, rEnd: 0 };
    }

    const stride = n + 1;
    const dp = new Float32Array((m + 1) * stride);
    // 0 = stop, 1 = diag, 2 = up (gap in ref), 3 = left (gap in query)
    const dir = new Uint8Array((m + 1) * stride);

    let bestScore = 0;
    let bestI = 0;
    let bestJ = 0;

    for (let i = 1; i <= m; i++) {
        const qa = query[i - 1];
        const rowOff = i * stride;
        const prevRowOff = (i - 1) * stride;

        for (let j = 1; j <= n; j++) {
            const diag = dp[prevRowOff + j - 1] + phonemeSimilarity(qa, refSlice[j - 1]);
            const up = dp[prevRowOff + j] + GAP_PENALTY;
            const left = dp[rowOff + j - 1] + GAP_PENALTY;

            let best = 0;
            let d = 0;
            if (diag > best) {
                best = diag;
                d = 1;
            }
            if (up > best) {
                best = up;
                d = 2;
            }
            if (left > best) {
                best = left;
                d = 3;
            }

            dp[rowOff + j] = best;
            dir[rowOff + j] = d;

            if (best > bestScore) {
                bestScore = best;
                bestI = i;
                bestJ = j;
            }
        }
    }

    if (bestScore <= 0) {
        return { score: 0, qStart: 0, qEnd: 0, rStart: 0, rEnd: 0 };
    }

    let ci = bestI;
    let cj = bestJ;
    while (ci > 0 && cj > 0) {
        const d = dir[ci * stride + cj];
        if (d === 0) break;
        if (d === 1) {
            ci--;
            cj--;
        } else if (d === 2) {
            ci--;
        } else {
            cj--;
        }
    }

    return {
        score: bestScore,
        qStart: ci,
        qEnd: bestI,
        rStart: cj,
        rEnd: bestJ,
    };
}

const TRIGRAM_MAX_POSTINGS = 180;
const CANDIDATE_SEPARATION_MS = 1_500;
const LOCAL_SEARCH_WINDOW_MS = 90_000;

/**
 * Full-episode phonological index enabling <3 ms unlimited-range subtitle lookup
 * for short noisy ASR utterances.
 */
export class SubtitlePhoneticIndex {
    readonly language: SubtitleAsrLanguage;
    readonly stream: string;
    readonly timesMs: Float64Array;
    private readonly _trigrams: Map<string, number[]>;
    private readonly _nGramSize: number;

    constructor(cues: readonly TextTimingCue[], language?: SubtitleAsrLanguage) {
        this.language = language ?? detectSubtitleLanguage(cues);
        this._nGramSize = this.language === 'zh' || this.language === 'ja' ? 2 : 3;

        const sorted = [...cues]
            .filter(
                (c) => Number.isFinite(c.start) && Number.isFinite(c.end) && c.end > c.start && c.text.trim().length > 0
            )
            .sort((a, b) => a.start - b.start || a.end - b.end);

        const parts: string[] = [];
        const timeChunks: number[] = [];

        for (const cue of sorted) {
            const projected = projectTextToPhonemes(cue.text, this.language);
            if (projected.length === 0) continue;
            parts.push(projected);

            const duration = cue.end - cue.start;
            const len = projected.length;
            for (let i = 0; i < len; i++) {
                // Midpoint of each phoneme slice within the cue
                timeChunks.push(cue.start + ((i + 0.5) / len) * duration);
            }
        }

        this.stream = parts.join('');
        this.timesMs = Float64Array.from(timeChunks);

        const trigrams = new Map<string, number[]>();
        const g = this._nGramSize;
        for (let i = 0; i + g <= this.stream.length; i++) {
            const gram = this.stream.slice(i, i + g);
            let list = trigrams.get(gram);
            if (!list) {
                list = [];
                trigrams.set(gram, list);
            }
            if (list.length <= TRIGRAM_MAX_POSTINGS) {
                list.push(i);
            }
        }
        this._trigrams = trigrams;
    }

    get length(): number {
        return this.stream.length;
    }

    private _findPositionForTimeMs(targetMs: number): number {
        const times = this.timesMs;
        if (times.length === 0) return 0;
        let lo = 0;
        let hi = times.length - 1;
        while (lo < hi) {
            const mid = (lo + hi) >>> 1;
            if (times[mid] < targetMs) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    matchUtterance(
        transcript: string,
        speechStartMs: number,
        speechEndMs: number,
        preferredVideoMs?: number
    ): UtteranceMatchResult {
        const query = projectTextToPhonemes(transcript, this.language);
        const qLen = query.length;
        const minLen = this._nGramSize === 2 ? 4 : 6;
        if (qLen < minLen || this.stream.length < minLen) {
            return {
                normalizedQuery: query,
                queryLength: qLen,
                best: null,
                runnerUpScore: 0,
                margin: 0,
                candidates: [],
            };
        }

        const g = this._nGramSize;
        const bucketSize = Math.max(8, Math.floor(qLen / 3));
        const diagonalVotes = new Map<number, number>();

        for (let qi = 0; qi + g <= qLen; qi++) {
            const gram = query.slice(qi, qi + g);
            const postings = this._trigrams.get(gram);
            if (!postings || postings.length > TRIGRAM_MAX_POSTINGS) continue;

            for (let p = 0; p < postings.length; p++) {
                const diag = postings[p] - qi;
                const bucket = Math.floor(diag / bucketSize);
                diagonalVotes.set(bucket, (diagonalVotes.get(bucket) ?? 0) + 1);
            }
        }

        const sortedBuckets = [...diagonalVotes.entries()].sort((a, b) => b[1] - a[1]);
        const candidateCenters: number[] = [];
        const minCenterGap = Math.max(16, Math.floor(qLen * 0.75));

        for (const [bucket] of sortedBuckets) {
            const center = Math.max(0, Math.min(this.stream.length - 1, bucket * bucketSize));
            if (candidateCenters.every((c) => Math.abs(c - center) >= minCenterGap)) {
                candidateCenters.push(center);
                if (candidateCenters.length >= 20) break;
            }
        }

        // Always include local windows around current playback time so short/noisy lines near 0 offset are never missed
        if (preferredVideoMs !== undefined && Number.isFinite(preferredVideoMs)) {
            const localStart = this._findPositionForTimeMs(preferredVideoMs - LOCAL_SEARCH_WINDOW_MS);
            const localEnd = this._findPositionForTimeMs(preferredVideoMs + LOCAL_SEARCH_WINDOW_MS);
            const localStep = Math.max(20, Math.floor(qLen * 0.8));
            for (let pos = localStart; pos <= localEnd; pos += localStep) {
                if (candidateCenters.every((c) => Math.abs(c - pos) >= minCenterGap)) {
                    candidateCenters.push(pos);
                }
            }
        }

        const rawCandidates: UtteranceMatchCandidate[] = [];
        const pad = Math.max(20, Math.ceil(qLen * 0.65));
        const speechDur = Math.max(100, speechEndMs - speechStartMs);

        for (const center of candidateCenters) {
            const winStart = Math.max(0, center - pad);
            const winEnd = Math.min(this.stream.length, center + qLen + pad);
            if (winEnd - winStart < minLen) continue;

            const slice = this.stream.slice(winStart, winEnd);
            const aln = smithWatermanLocal(query, slice);
            if (aln.score <= 0 || aln.rEnd <= aln.rStart || aln.qEnd <= aln.qStart) continue;

            const normScore = Math.max(0, Math.min(1, aln.score / (2 * qLen)));
            const absRStart = winStart + aln.rStart;
            const absREnd = Math.min(this.timesMs.length - 1, winStart + aln.rEnd - 1);

            const subStartMs = this.timesMs[absRStart];
            const subEndMs = this.timesMs[absREnd];
            const audioMatchStartMs = speechStartMs + (aln.qStart / qLen) * speechDur;
            const audioMatchEndMs = speechStartMs + (aln.qEnd / qLen) * speechDur;

            // Midpoint offset is robust to both minor speech-onset clipping and trailing subtitle padding
            const offsetMs = 0.5 * (audioMatchStartMs - subStartMs + (audioMatchEndMs - subEndMs));

            rawCandidates.push({
                offsetMs,
                score: normScore,
                matchedLength: aln.qEnd - aln.qStart,
                subStartMs,
                subEndMs,
            });
        }

        rawCandidates.sort((a, b) => b.score - a.score || Math.abs(a.offsetMs) - Math.abs(b.offsetMs));

        // Non-maximum suppression: keep strongest match per 1.5 s offset neighborhood
        const deduped: UtteranceMatchCandidate[] = [];
        for (const cand of rawCandidates) {
            if (deduped.every((d) => Math.abs(d.offsetMs - cand.offsetMs) >= CANDIDATE_SEPARATION_MS)) {
                deduped.push(cand);
                if (deduped.length >= 6) break;
            }
        }

        const best = deduped[0] ?? null;
        const runnerUpScore = deduped[1]?.score ?? 0;
        const margin = best ? best.score - runnerUpScore : 0;

        return {
            normalizedQuery: query,
            queryLength: qLen,
            best,
            runnerUpScore,
            margin,
            candidates: deduped,
        };
    }
}

interface StoredUtterance {
    readonly queryLength: number;
    readonly candidates: readonly UtteranceMatchCandidate[];
}

const SINGLE_LOCK_MIN_QUERY_KO = 22;
const SINGLE_LOCK_MIN_QUERY_CJK = 7;
const SINGLE_LOCK_MIN_SCORE = 0.6;
const SINGLE_LOCK_GLOBAL_MARGIN = 0.2;
const SINGLE_LOCK_LOCAL_MARGIN = 0.14;
const SINGLE_LOCK_LOCAL_RANGE_MS = 120_000;

const CONSENSUS_TOLERANCE_MS = 1_400;
const CONSENSUS_COMPETING_SEP_MS = 2_500;
const CONSENSUS_MIN_CAND_SCORE = 0.36;
const CONSENSUS_MIN_AVG_SCORE = 0.44;
const CONSENSUS_MIN_WEIGHT = 1.1;

/**
 * Combines 1-utterance high-confidence instant locking (~5-7 s) with
 * multi-utterance RANSAC offset consensus (~10-14 s) to achieve near-zero false locks
 * across an entire 60-minute episode.
 */
export class UtteranceConsensusTracker {
    private readonly _language: SubtitleAsrLanguage;
    private readonly _utterances: StoredUtterance[] = [];

    constructor(language: SubtitleAsrLanguage) {
        this._language = language;
    }

    get utteranceCount(): number {
        return this._utterances.length;
    }

    reset(): void {
        this._utterances.length = 0;
    }

    addMatch(match: UtteranceMatchResult): ConsensusLockResult {
        const minQuerySingle =
            this._language === 'zh' || this._language === 'ja' ? SINGLE_LOCK_MIN_QUERY_CJK : SINGLE_LOCK_MIN_QUERY_KO;
        const minQueryConsensus = this._language === 'zh' || this._language === 'ja' ? 4 : 8;

        // Rule 1: 1-Utterance Instant Lock when a single sentence is unmistakably unique in the whole episode
        if (match.best && match.queryLength >= minQuerySingle && match.best.score >= SINGLE_LOCK_MIN_SCORE) {
            const isLocal = Math.abs(match.best.offsetMs) <= SINGLE_LOCK_LOCAL_RANGE_MS;
            const requiredMargin = isLocal ? SINGLE_LOCK_LOCAL_MARGIN : SINGLE_LOCK_GLOBAL_MARGIN;
            if (match.margin >= requiredMargin) {
                return {
                    locked: true,
                    offsetMs: match.best.offsetMs,
                    confidence: Math.min(0.99, match.best.score),
                    matchedUtterances: 1,
                };
            }
        }

        if (match.queryLength >= minQueryConsensus && match.candidates.length > 0) {
            const viable = match.candidates.slice(0, 3).filter((c) => c.score >= CONSENSUS_MIN_CAND_SCORE);
            if (viable.length > 0) {
                this._utterances.push({
                    queryLength: match.queryLength,
                    candidates: viable,
                });
            }
        }

        if (this._utterances.length < 2) {
            return { locked: false, offsetMs: 0, confidence: 0, matchedUtterances: 0 };
        }

        // Rule 2: Multi-Utterance RANSAC Consensus across top-3 candidates per utterance
        interface Cluster {
            offsetMs: number;
            totalWeight: number;
            avgScore: number;
            inlierCount: number;
        }

        const lengthNorm = this._language === 'zh' || this._language === 'ja' ? 7 : 20;
        const clusters: Cluster[] = [];

        for (let u = 0; u < this._utterances.length; u++) {
            for (const seed of this._utterances[u].candidates) {
                let weightedOffsetSum = 0;
                let totalWeight = 0;
                let scoreSum = 0;
                let inlierCount = 0;

                for (let v = 0; v < this._utterances.length; v++) {
                    const utt = this._utterances[v];
                    let bestInlier: UtteranceMatchCandidate | undefined;
                    for (const cand of utt.candidates) {
                        if (Math.abs(cand.offsetMs - seed.offsetMs) <= CONSENSUS_TOLERANCE_MS) {
                            if (!bestInlier || cand.score > bestInlier.score) {
                                bestInlier = cand;
                            }
                        }
                    }
                    if (bestInlier) {
                        const w = bestInlier.score * Math.min(1.5, utt.queryLength / lengthNorm);
                        weightedOffsetSum += bestInlier.offsetMs * w;
                        totalWeight += w;
                        scoreSum += bestInlier.score;
                        inlierCount++;
                    }
                }

                if (inlierCount >= 2 && totalWeight > 0) {
                    clusters.push({
                        offsetMs: weightedOffsetSum / totalWeight,
                        totalWeight,
                        avgScore: scoreSum / inlierCount,
                        inlierCount,
                    });
                }
            }
        }

        if (clusters.length === 0) {
            return { locked: false, offsetMs: 0, confidence: 0, matchedUtterances: 0 };
        }

        clusters.sort((a, b) => b.totalWeight - a.totalWeight || b.inlierCount - a.inlierCount);
        const best = clusters[0];
        const competing = clusters.find((c) => Math.abs(c.offsetMs - best.offsetMs) >= CONSENSUS_COMPETING_SEP_MS);

        const clearlyBeatsCompetitor =
            !competing ||
            (best.totalWeight >= competing.totalWeight * 1.45 && best.inlierCount >= competing.inlierCount);

        if (
            best.inlierCount >= 2 &&
            best.avgScore >= CONSENSUS_MIN_AVG_SCORE &&
            best.totalWeight >= CONSENSUS_MIN_WEIGHT &&
            clearlyBeatsCompetitor
        ) {
            return {
                locked: true,
                offsetMs: best.offsetMs,
                confidence: Math.min(0.99, best.avgScore + 0.08 * Math.min(3, best.inlierCount - 1)),
                matchedUtterances: best.inlierCount,
            };
        }

        return { locked: false, offsetMs: 0, confidence: 0, matchedUtterances: 0 };
    }
}

const ONSET_BIN_MS = 20;
const ONSET_FINE_RADIUS_MS = 1_800;
const ONSET_SIGMA_MS = 110;
const ENVELOPE_CLOSE_BINS = 7; // ±140 ms closing filter bridges brief inter-word breaths

/**
 * Refines an ASR-derived coarse offset to ±20 ms precision using local Silero speech-onset
 * impulses aligned against subtitle cue.start timestamps + closed-gap envelope overlap
 * within ±1.8 s of the coarse estimate.
 */
export function refineOffsetWithSpeechOnsets(
    coarseOffsetMs: number,
    frames: readonly SpeechProbabilityFrame[],
    primaryCues: readonly TimingCue[]
): { readonly offsetMs: number; readonly refined: boolean } {
    if (frames.length < 20 || primaryCues.length === 0) {
        return { offsetMs: Math.round(coarseOffsetMs / ONSET_BIN_MS) * ONSET_BIN_MS, refined: false };
    }

    let minT = Number.POSITIVE_INFINITY;
    let maxT = Number.NEGATIVE_INFINITY;
    for (const f of frames) {
        if (!Number.isFinite(f.timeMs) || !Number.isFinite(f.probability)) continue;
        if (f.timeMs < minT) minT = f.timeMs;
        if (f.timeMs > maxT) maxT = f.timeMs;
    }
    if (!Number.isFinite(minT) || maxT - minT < 1_000) {
        return { offsetMs: Math.round(coarseOffsetMs / ONSET_BIN_MS) * ONSET_BIN_MS, refined: false };
    }

    const originMs = Math.floor(minT / ONSET_BIN_MS) * ONSET_BIN_MS;
    const numBins = Math.ceil((maxT - originMs) / ONSET_BIN_MS) + 1;
    const sums = new Float64Array(numBins);
    const counts = new Uint16Array(numBins);

    for (const f of frames) {
        if (!Number.isFinite(f.timeMs) || !Number.isFinite(f.probability)) continue;
        const idx = Math.floor((f.timeMs - originMs) / ONSET_BIN_MS);
        if (idx >= 0 && idx < numBins) {
            sums[idx] += Math.max(0, Math.min(1, f.probability));
            counts[idx]++;
        }
    }

    // Interpolate 20 ms probability curve over observed frames
    const prob = new Float64Array(numBins);
    const valid = new Uint8Array(numBins);
    let lastProb = 0;
    let validCount = 0;
    for (let i = 0; i < numBins; i++) {
        if (counts[i] > 0) {
            lastProb = sums[i] / counts[i];
            prob[i] = lastProb;
            valid[i] = 1;
            validCount++;
        } else if (i > 0 && valid[i - 1] === 1 && i + 1 < numBins && counts[i + 1] > 0) {
            prob[i] = 0.5 * (lastProb + sums[i + 1] / counts[i + 1]);
            valid[i] = 1;
            validCount++;
        }
    }
    if (validCount < 40) {
        return { offsetMs: Math.round(coarseOffsetMs / ONSET_BIN_MS) * ONSET_BIN_MS, refined: false };
    }

    // 1. Speech-onset positive derivative: O(i) = max(0, mean(i..i+4) - mean(i-4..i-1))
    const onset = new Float64Array(numBins);
    let onsetEnergy = 0;
    for (let i = 4; i < numBins - 4; i++) {
        if (valid[i] === 0) continue;
        const after = 0.25 * (prob[i] + prob[i + 1] + prob[i + 2] + prob[i + 3]);
        const before = 0.25 * (prob[i - 4] + prob[i - 3] + prob[i - 2] + prob[i - 1]);
        const diff = after - before;
        if (diff > 0.12) {
            onset[i] = diff;
            onsetEnergy += diff;
        }
    }

    // 2. Closed-gap speech envelope (max-pool over ±140 ms bridges brief inter-word dips)
    const closed = new Float64Array(numBins);
    let envMean = 0;
    for (let i = 0; i < numBins; i++) {
        if (valid[i] === 0) continue;
        let peak = prob[i];
        const lo = Math.max(0, i - ENVELOPE_CLOSE_BINS);
        const hi = Math.min(numBins - 1, i + ENVELOPE_CLOSE_BINS);
        for (let k = lo; k <= hi; k++) {
            if (prob[k] > peak) peak = prob[k];
        }
        closed[i] = peak;
        envMean += peak;
    }
    envMean /= validCount;

    let envNormSq = 0;
    const centeredEnv = new Float64Array(numBins);
    for (let i = 0; i < numBins; i++) {
        if (valid[i] === 0) continue;
        const d = closed[i] - envMean;
        centeredEnv[i] = d;
        envNormSq += d * d;
    }
    const envNorm = Math.sqrt(envNormSq);

    // Filter primary cues relevant to the audio window ± (coarseOffset + 4 s)
    const subMinMs = minT - coarseOffsetMs - 4_000;
    const subMaxMs = maxT - coarseOffsetMs + 4_000;
    const localCues = primaryCues
        .filter((c) => Number.isFinite(c.start) && Number.isFinite(c.end) && c.end >= subMinMs && c.start <= subMaxMs)
        .sort((a, b) => a.start - b.start);

    if (localCues.length === 0) {
        return { offsetMs: Math.round(coarseOffsetMs / ONSET_BIN_MS) * ONSET_BIN_MS, refined: false };
    }

    const baseOffset = Math.round(coarseOffsetMs / ONSET_BIN_MS) * ONSET_BIN_MS;
    const invTwoSigmaSq = 1 / (2 * ONSET_SIGMA_MS * ONSET_SIGMA_MS);

    let bestDelta = 0;
    let bestJoint = Number.NEGATIVE_INFINITY;

    for (let delta = -ONSET_FINE_RADIUS_MS; delta <= ONSET_FINE_RADIUS_MS; delta += ONSET_BIN_MS) {
        const candidateOffset = baseOffset + delta;

        // Onset impulse correlation against cue.start timestamps
        let onsetMatch = 0;
        if (onsetEnergy > 0.2) {
            for (const cue of localCues) {
                const shiftedStart = cue.start + candidateOffset;
                const centerBin = Math.round((shiftedStart - originMs) / ONSET_BIN_MS);
                const lo = Math.max(0, centerBin - 14);
                const hi = Math.min(numBins - 1, centerBin + 14);
                for (let b = lo; b <= hi; b++) {
                    if (onset[b] <= 0) continue;
                    const dt = originMs + b * ONSET_BIN_MS - shiftedStart;
                    onsetMatch += onset[b] * Math.exp(-dt * dt * invTwoSigmaSq);
                }
            }
            onsetMatch /= onsetEnergy;
        }

        // Closed-gap envelope Pearson correlation
        let envR = 0;
        if (envNorm > 1e-6) {
            let dot = 0;
            let activeCount = 0;
            let cuePtr = 0;
            for (let b = 0; b < numBins; b++) {
                if (valid[b] === 0) continue;
                const subT = originMs + b * ONSET_BIN_MS - candidateOffset;
                while (cuePtr < localCues.length && localCues[cuePtr].end < subT) {
                    cuePtr++;
                }
                if (cuePtr < localCues.length && localCues[cuePtr].start <= subT && subT <= localCues[cuePtr].end) {
                    dot += centeredEnv[b];
                    activeCount++;
                }
            }
            if (activeCount > 0 && activeCount < validCount) {
                const subNorm = Math.sqrt((activeCount * (validCount - activeCount)) / validCount);
                envR = subNorm > 1e-9 ? dot / (envNorm * subNorm) : 0;
            }
        }

        // Gentle quadratic prior keeps refinement anchored near the ASR coarse offset
        const priorPenalty = 0.08 * (delta / ONSET_FINE_RADIUS_MS) * (delta / ONSET_FINE_RADIUS_MS);
        const joint = 0.55 * onsetMatch + 0.45 * envR - priorPenalty;

        if (joint > bestJoint || (joint === bestJoint && Math.abs(delta) < Math.abs(bestDelta))) {
            bestJoint = joint;
            bestDelta = delta;
        }
    }

    return {
        offsetMs: baseOffset + bestDelta,
        refined: true,
    };
}

/** Builds a constant-offset SubtitleAlignmentResult from a locked ASR+Onset alignment. */
export function buildAsrAlignmentResult(
    primaryCues: readonly TimingCue[],
    offsetMs: number,
    confidence: number
): SubtitleAlignmentResult {
    const roundedOffset = Math.round(offsetMs);
    const clampedConfidence = Math.max(0, Math.min(1, confidence));
    return {
        offsetMs: roundedOffset,
        confidence: clampedConfidence,
        segments: [
            {
                fromOriginalMs: null,
                toOriginalMs: null,
                cueCount: primaryCues.length,
                offsetMs: roundedOffset,
                confidence: clampedConfidence,
            },
        ],
        usedSplits: false,
    };
}
