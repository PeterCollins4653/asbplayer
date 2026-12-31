import React, { act } from 'react';
import { createRoot } from 'react-dom/client';
import type { Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import SubtitleSyncDialog from '@project/common/ui/components/SubtitleSyncDialog';
import type { SubtitleModel, VideoDataSubtitleTrack } from '@project/common/model';
import type { SubtitleReader } from '@project/common/subtitle-reader';

vi.mock('react-i18next', () => ({
    useTranslation: () => ({ t: (key: string) => key }),
}));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

function makeSubtitles(track: number, offsetMs: number, count = 30): SubtitleModel[] {
    let t = 5_000;
    const cues: SubtitleModel[] = [];
    for (let i = 0; i < count; i++) {
        t += 1_000 + ((i * 733) % 3_500);
        const start = t + offsetMs;
        const end = start + 1_800;
        cues.push({
            text: `Line ${i}`,
            start,
            end,
            originalStart: start,
            originalEnd: end,
            track,
        });
        t += 1_800;
    }
    return cues;
}

describe('SubtitleSyncDialog', () => {
    let container: HTMLDivElement;
    let root: Root;

    beforeEach(() => {
        container = document.createElement('div');
        document.body.appendChild(container);
        root = createRoot(container);
    });

    afterEach(() => {
        act(() => root.unmount());
        container.remove();
    });

    it('detects, applies, and undoes alignment against a detected website subtitle track', async () => {
        const primarySubs = makeSubtitles(0, 0, 40);
        const refSubs = makeSubtitles(1, 4_200, 40);
        const detectedTracks: VideoDataSubtitleTrack[] = [
            {
                id: 'eng-1',
                label: 'English (Detected)',
                language: 'en',
                url: 'https://example.com/en.vtt',
                extension: 'vtt',
            },
        ];
        const onFetchDetectedTrackCues = vi.fn(async () =>
            refSubs.map((s) => ({ start: s.originalStart, end: s.originalEnd }))
        );
        const onApplyAlignment = vi.fn();
        const onUndoAlignment = vi.fn();
        const subtitleReader = { subtitles: vi.fn(async () => []) } as unknown as SubtitleReader;

        await act(async () => {
            root.render(
                <SubtitleSyncDialog
                    subtitles={primarySubs}
                    subtitleFileNames={['korean.srt']}
                    subtitleReader={subtitleReader}
                    detectedTracks={detectedTracks}
                    onFetchDetectedTrackCues={onFetchDetectedTrackCues}
                    onApplyAlignment={onApplyAlignment}
                    onUndoAlignment={onUndoAlignment}
                    onClose={vi.fn()}
                />
            );
        });

        const findButton = (label: string) =>
            Array.from(document.querySelectorAll('button')).find((b) => b.textContent?.includes(label));

        const detectBtn = findButton('subtitleSync.detect');
        expect(detectBtn).toBeDefined();

        await act(async () => {
            detectBtn!.click();
        });

        expect(onFetchDetectedTrackCues).toHaveBeenCalledWith(detectedTracks[0]);

        const applyBtn = findButton('subtitleSync.apply');
        expect(applyBtn).toBeDefined();
        expect(applyBtn!.disabled).toBe(false);

        await act(async () => {
            applyBtn!.click();
        });

        expect(onApplyAlignment).toHaveBeenCalledTimes(1);
        const [appliedTrack, appliedSegments] = onApplyAlignment.mock.calls[0];
        expect(appliedTrack).toBe(0);
        expect(appliedSegments).toHaveLength(1);
        expect(Math.abs(appliedSegments[0].offsetMs - 4_200)).toBeLessThanOrEqual(40);

        const undoBtn = findButton('subtitleSync.undo');
        expect(undoBtn).toBeDefined();

        await act(async () => {
            undoBtn!.click();
        });

        expect(onUndoAlignment).toHaveBeenCalledTimes(1);
        expect(onUndoAlignment.mock.calls[0][0]).toBe(0);
        expect(onUndoAlignment.mock.calls[0][1]).toHaveLength(40);
    });
});
