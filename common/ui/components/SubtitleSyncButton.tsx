import { useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import IconButton from '@mui/material/IconButton';
import type { IconButtonProps } from '@mui/material/IconButton';
import SyncAltIcon from '@mui/icons-material/SyncAlt';
import Tooltip from '@project/common/ui/components/Tooltip';
import type { SubtitleModel, VideoDataSubtitleTrack } from '@project/common/model';
import type { SubtitleSyncStatusResponse, TrackCueTimingSnapshot } from '@project/common/protocol/message';
import type { AlignmentMode, AlignmentSegment, TimingCue } from '@project/common/subtitle-sync';
import type { SubtitleReader } from '@project/common/subtitle-reader';
import SubtitleSyncDialog from '@project/common/ui/components/SubtitleSyncDialog';

export interface SubtitleSyncButtonProps {
    subtitles: readonly SubtitleModel[];
    subtitleFileNames: readonly string[];
    subtitleReader: SubtitleReader;
    onRequestDetectedTracks?: () => Promise<VideoDataSubtitleTrack[]>;
    onRequestSyncStatus?: () => Promise<SubtitleSyncStatusResponse | undefined>;
    onFetchDetectedTrackCues?: (track: VideoDataSubtitleTrack) => Promise<TimingCue[]>;
    onApplyAlignment: (
        track: number,
        segments: readonly AlignmentSegment[],
        mode?: AlignmentMode,
        referenceCues?: readonly TimingCue[],
        referenceLabel?: string
    ) => void;
    onUndoAlignment: (track: number, previousTimings: readonly TrackCueTimingSnapshot[]) => void;
    onToggleAudioSync?: (track: number) => void;
    color?: IconButtonProps['color'];
    className?: string;
}

const SubtitleSyncButton = ({
    subtitles,
    subtitleFileNames,
    subtitleReader,
    onRequestDetectedTracks,
    onRequestSyncStatus,
    onFetchDetectedTrackCues,
    onApplyAlignment,
    onUndoAlignment,
    onToggleAudioSync,
    color,
    className,
}: SubtitleSyncButtonProps) => {
    const { t } = useTranslation();
    const [open, setOpen] = useState(false);
    const [detectedTracks, setDetectedTracks] = useState<VideoDataSubtitleTrack[]>([]);
    const [syncStatus, setSyncStatus] = useState<SubtitleSyncStatusResponse>();

    useEffect(() => {
        if (!open) return;
        let cancelled = false;
        if (onRequestDetectedTracks) {
            void onRequestDetectedTracks()
                .then((tracks) => {
                    if (!cancelled) setDetectedTracks(tracks);
                })
                .catch(() => {
                    if (!cancelled) setDetectedTracks([]);
                });
        }
        if (onRequestSyncStatus) {
            void onRequestSyncStatus()
                .then((status) => {
                    if (!cancelled) setSyncStatus(status);
                })
                .catch(() => {
                    if (!cancelled) setSyncStatus(undefined);
                });
        }
        return () => {
            cancelled = true;
        };
    }, [open, onRequestDetectedTracks, onRequestSyncStatus]);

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
                    syncStatus={syncStatus}
                    onFetchDetectedTrackCues={onFetchDetectedTrackCues}
                    onApplyAlignment={onApplyAlignment}
                    onUndoAlignment={onUndoAlignment}
                    onToggleAudioSync={onToggleAudioSync}
                    onClose={() => setOpen(false)}
                />
            )}
        </>
    );
};

export default SubtitleSyncButton;
