import { describe, expect, it } from 'vitest';
import {
    detectSubtitleLanguage,
    projectKoreanPhonology,
    refineOffsetWithSpeechOnsets,
    SubtitlePhoneticIndex,
    UtteranceConsensusTracker,
} from '@project/common/subtitle-sync/phonetic-align';
import type { TextTimingCue } from '@project/common/subtitle-sync/phonetic-align';
import type { SpeechProbabilityFrame } from '@project/common/subtitle-sync/audio-vad';

const SAMPLE_KDRAMA_LINES = [
    '어머니 오늘 병원에 가셨어요?',
    '김 비서 당장 차 준비해 주세요.',
    '그날 밤에 무슨 일이 있었는지 솔직하게 말해봐.',
    '내가 어제 분명히 말했잖아 잊어버린 거야?',
    '잠깐만요 여기 지갑 떨어뜨리셨어요!',
    '우리 이제 그만 만나자 나도 너무 지쳤어.',
    '회장님께서 지금 당장 사무실로 들어오라고 하십니다.',
    '어떻게 해야 할지 정말 하나도 모르겠어.',
    '한국어 공부 열심히 하고 있어요?',
    '비가 너무 많이 와서 우산이 필요할 것 같아.',
    '그 사람은 절대 그런 짓을 할 사람이 아니에요.',
    '내일 아침 일찍 공항에서 만나기로 약속했잖아.',
    '경찰에 신고하기 전에 마지막으로 기회를 줄게.',
    '할아버지께서 남기신 유언장이 금고 안에 있었어.',
    '지금 어디야 빨리 전화 좀 받아봐 제발.',
    '괜찮아?',
];

function buildDramaEpisode(cueCount = 600): TextTimingCue[] {
    const cues: TextTimingCue[] = [];
    let t = 30_000;
    for (let i = 0; i < cueCount; i++) {
        // Make every cue unique except periodic repeated short cues like "괜찮아?"
        const base = SAMPLE_KDRAMA_LINES[i % (SAMPLE_KDRAMA_LINES.length - 1)];
        const text =
            i % 40 === 15
                ? '괜찮아?'
                : i === 240
                  ? '[긴장감 넘치는 음악] 내가 어제 분명히 말했잖아 절대 혼자 가지 말라고!'
                  : i === 241
                    ? '미안해 그래도 직접 확인해야 직성이 풀릴 것 같았어.'
                    : `${base} ${String(i)}화 장면`;
        const dur = 2_400 + (i % 5) * 350;
        cues.push({ start: t, end: t + dur, text });
        t += dur + 1_200 + (i % 4) * 400;
    }
    return cues;
}

describe('Korean phonological projection & ASR phonetic alignment', () => {
    it('normalizes Korean liaison, ㅎ-deletion, 7-coda, and vowel mergers identically', () => {
        expect(projectKoreanPhonology('있어')).toBe(projectKoreanPhonology('이써'));
        expect(projectKoreanPhonology('한국어')).toBe(projectKoreanPhonology('한구거'));
        expect(projectKoreanPhonology('좋아')).toBe(projectKoreanPhonology('조아'));
        expect(projectKoreanPhonology('않아')).toBe(projectKoreanPhonology('아나'));
        expect(projectKoreanPhonology('싫어')).toBe(projectKoreanPhonology('시러'));
        expect(projectKoreanPhonology('[웃음] ♪노래♪ 철수: 개가 게를 먹었어!')).toBe(
            projectKoreanPhonology('게가 개를 머거써')
        );
    });

    it('detects subtitle language accurately from cue text', () => {
        expect(detectSubtitleLanguage(buildDramaEpisode(40))).toBe('ko');
        expect(
            detectSubtitleLanguage([
                { start: 0, end: 2000, text: 'おはようございます、今日もいい天気ですね。' },
                { start: 3000, end: 5000, text: 'これから学校へ行きます。' },
            ])
        ).toBe('ja');
        expect(
            detectSubtitleLanguage([
                { start: 0, end: 2000, text: 'We need to talk about what happened last night.' },
                { start: 3000, end: 5000, text: 'I told you not to go there alone.' },
            ])
        ).toBe('en');
    });

    it('locks on a SINGLE noisy Korean utterance even when subtitles are off by +18 minutes', () => {
        const cues = buildDramaEpisode(600);
        const index = new SubtitlePhoneticIndex(cues, 'ko');
        const tracker = new UtteranceConsensusTracker('ko');

        const targetCue = cues[240]; // "내가 어제 분명히 말했잖아 절대 혼자 가지 말라고!"
        const trueOffsetMs = 18 * 60_000 + 340; // +18m 0.34s!

        // Simulate realistic noisy ASR output (liaison/spelling differences + 2 misheard syllables)
        const noisyAsr = '네가 어제 분명히 마래짜나 절데 혼자 가지 마라고';
        const match = index.matchUtterance(
            noisyAsr,
            targetCue.start + trueOffsetMs,
            targetCue.end + trueOffsetMs,
            targetCue.start + trueOffsetMs
        );

        expect(match.best).not.toBeNull();
        expect(match.best!.score).toBeGreaterThan(0.7);
        expect(match.margin).toBeGreaterThan(0.25);

        const lock = tracker.addMatch(match);
        expect(lock.locked).toBe(true);
        expect(lock.matchedUtterances).toBe(1);
        expect(Math.abs(lock.offsetMs - trueOffsetMs)).toBeLessThan(600);
    });

    it('refuses to false-lock on repeated short utterance ("괜찮아?") and locks via 2-utterance RANSAC consensus', () => {
        const cues = buildDramaEpisode(600);
        const index = new SubtitlePhoneticIndex(cues, 'ko');
        const tracker = new UtteranceConsensusTracker('ko');

        const trueOffsetMs = -7 * 60_000 - 420; // -7m 0.42s!

        // Utterance 1: very short ambiguous line repeated 15 times across the episode
        const ambiguousCue = cues[215]; // "괜찮아?"
        const m1 = index.matchUtterance('괜차나', ambiguousCue.start + trueOffsetMs, ambiguousCue.end + trueOffsetMs);
        const lock1 = tracker.addMatch(m1);
        expect(lock1.locked).toBe(false);

        // Utterance 2: a noisy follow-up line (only partially heard, too noisy for 1-utterance lock)
        const followCue = cues[241];
        const m2 = index.matchUtterance(
            '미안해 그레도 직점 확인헤야',
            followCue.start + trueOffsetMs,
            followCue.end + trueOffsetMs - 900
        );
        const lock2 = tracker.addMatch(m2);
        // Should lock cleanly around the true -7m 0.42s offset (either immediately on m2 or via consensus)
        if (!lock2.locked) {
            const m3 = index.matchUtterance(
                '내가 어제 분명히 마래짜나',
                cues[240].start + trueOffsetMs,
                cues[240].end + trueOffsetMs - 1000
            );
            const lock3 = tracker.addMatch(m3);
            expect(lock3.locked).toBe(true);
            expect(Math.abs(lock3.offsetMs - trueOffsetMs)).toBeLessThan(1_200);
        } else {
            expect(Math.abs(lock2.offsetMs - trueOffsetMs)).toBeLessThan(1_200);
        }
    });

    it('rejects completely unrelated wrong-episode dialogue without false locking', () => {
        const cues = buildDramaEpisode(400);
        const index = new SubtitlePhoneticIndex(cues, 'ko');
        const tracker = new UtteranceConsensusTracker('ko');

        const unrelated = [
            { text: '우주선이 화성 궤도에 성공적으로 진입했습니다', start: 500_000, end: 503_500 },
            { text: '양자 컴퓨터의 큐비트 오류율이 크게 감소했어요', start: 505_000, end: 508_500 },
            { text: '북극 빙하가 녹으면서 해수면이 상승하고 있습니다', start: 510_000, end: 513_500 },
        ];

        for (const u of unrelated) {
            const match = index.matchUtterance(u.text, u.start, u.end, u.start);
            const lock = tracker.addMatch(match);
            expect(lock.locked).toBe(false);
        }
    });

    it('snaps a ±500 ms coarse ASR offset to within ±40 ms using Silero speech onsets', () => {
        const cues = buildDramaEpisode(100);
        const trueOffsetMs = 14_260;
        const coarseOffsetMs = trueOffsetMs - 480; // 480 ms ASR estimation error

        // Generate 25 s of Silero-like frames around cues[30..36] with realistic intra-word dips and cue-end padding
        const winStart = cues[30].start + trueOffsetMs - 1_000;
        const winEnd = cues[36].end + trueOffsetMs + 1_000;
        const frames: SpeechProbabilityFrame[] = [];

        for (let t = winStart; t <= winEnd; t += 32) {
            let prob = 0.04;
            for (let i = 30; i <= 36; i++) {
                const s = cues[i].start + trueOffsetMs;
                const e = cues[i].end + trueOffsetMs - 250; // Realistic 250 ms subtitle reading tail
                if (t >= s && t <= e) {
                    // Simulate brief 80ms inter-word breath dips inside each line
                    const rel = (t - s) % 650;
                    prob = rel > 560 ? 0.15 : 0.92;
                    break;
                }
            }
            frames.push({ timeMs: t, probability: prob });
        }

        const refined = refineOffsetWithSpeechOnsets(coarseOffsetMs, frames, cues);
        expect(refined.refined).toBe(true);
        expect(Math.abs(refined.offsetMs - trueOffsetMs)).toBeLessThanOrEqual(40);
    });
});
