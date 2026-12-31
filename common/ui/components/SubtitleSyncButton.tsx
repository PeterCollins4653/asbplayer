import { useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import IconButton from '@mui/material/IconButton';
import type { IconButtonProps } from '@mui/material/IconButton';
import SyncAltIcon from '@mui/icons-material/SyncAlt';
import Tooltip from '@project/common/ui/components/Tooltip';
import type { SubtitleModel, VideoDataSubtitleTrack } from '@project/common/model';
import type { TrackCueTimingSnapshot } from '@project/common/protocol/message';
import type { AlignmentMode, AlignmentSegment, TimingCue } from '@project/common/subtitle-sync';
import type { SubtitleReader } from '@project/common/subtitle-reader';
import SubtitleSyncDialog from '@project/common/ui/components/SubtitleSyncDialog';

export interface SubtitleSyncButtonProps {
    subtitles: readonly SubtitleModel[];
    subtitleFileNames: readonly string[];
    subtitleReader: SubtitleReader;
    onRequestDetectedTracks?: () => Promise<VideoDataSubtitleTrack[]>;
    onFetchDetectedTrackCues?: (track: VideoDataSubtitleTrack) => Promise<TimingCue[]>;
    onApplyAlignment: (
        track: number,
        segments: readonly AlignmentSegment[],
        mode?: AlignmentMode,
        referenceCues?: readonly TimingCue[]
    ) => void;
    onUndoAlignment: (track: number, previousTimings: readonly TrackCueTimingSnapshot[]) => void;
    color?: IconButtonProps['color'];
    className?: string;
}

const SubtitleSyncButton = ({
    subtitles,
    subtitleFileNames,
    subtitleReader,
    onRequestDetectedTracks,
    onFetchDetectedTrackCues,
    onApplyAlignment,
    onUndoAlignment,
    color,
    className,
}: SubtitleSyncButtonProps) => {
    const { t } = useTranslation();
    const [open, setOpen] = useState(false);
    const [detectedTracks, setDetectedTracks] = useState<VideoDataSubtitleTrack[]>([]);

    useEffect(() => {
        if (!open || !onRequestDetectedTracks) return;
        let cancelled = false;
        void onRequestDetectedTracks()
            .then((tracks) => {
                if (!cancelled) setDetectedTracks(tracks);
            })
            .catch(() => {
                if (!cancelled) setDetectedTracks([]);
            });
        return () => {
            cancelled = true;
        };
    }, [open, onRequestDetectedTracks]);

    if (subtitles.length === 0) {
        return null;
    }

    return (
        <>
            <Tooltip title={t('controls.subtitleSync')}>
                <IconButton color={color} onClick={() => setOpen(true)}>
                    <SyncAltIcon className={className} />
                </IconButton>
            </Tooltip>
            {open && (
                <SubtitleSyncDialog
                    subtitles={subtitles}
                    subtitleFileNames={subtitleFileNames}
                    subtitleReader={subtitleReader}
                    detectedTracks={detectedTracks}
                    onFetchDetectedTrackCues={onFetchDetectedTrackCues}
                    onApplyAlignment={onApplyAlignment}
                    onUndoAlignment={onUndoAlignment}
                    onClose={() => setOpen(false)}
                />
            )}
        </>
    );
};

export default SubtitleSyncButton;
