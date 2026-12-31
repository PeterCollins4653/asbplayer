import type { ChangeEvent } from 'react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import Alert from '@mui/material/Alert';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import CircularProgress from '@mui/material/CircularProgress';
import Dialog from '@mui/material/Dialog';
import DialogActions from '@mui/material/DialogActions';
import DialogContent from '@mui/material/DialogContent';
import DialogTitle from '@mui/material/DialogTitle';
import Divider from '@mui/material/Divider';
import MenuItem from '@mui/material/MenuItem';
import Stack from '@mui/material/Stack';
import TextField from '@mui/material/TextField';
import Typography from '@mui/material/Typography';
import GraphicEqIcon from '@mui/icons-material/GraphicEq';
import SubtitlesOutlinedIcon from '@mui/icons-material/SubtitlesOutlined';
import type { SubtitleModel, VideoDataSubtitleTrack } from '@project/common/model';
import type { SubtitleSyncStatusResponse, TrackCueTimingSnapshot } from '@project/common/protocol/message';
import { alignSubtitles } from '@project/common/subtitle-sync';
import type {
    AlignmentMode,
    AlignmentSegment,
    SubtitleAlignmentResult,
    TimingCue,
} from '@project/common/subtitle-sync';
import type { SubtitleReader } from '@project/common/subtitle-reader';
import { formatAsSignedMs, timeDurationDisplay } from '@project/common/util';

const UPLOAD = 'upload';
const AUDIO_REF = 'audio';
const TRACK_PREFIX = 'track:';
const DETECTED_PREFIX = 'detected:';
const LOW_CONFIDENCE = 0.45;

export interface SubtitleSyncDialogProps {
    subtitles: readonly SubtitleModel[];
    subtitleFileNames: readonly string[];
    subtitleReader: SubtitleReader;
    detectedTracks?: readonly VideoDataSubtitleTrack[];
    syncStatus?: SubtitleSyncStatusResponse;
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
    onClose: () => void;
}

const formatSegmentRange = (segment: AlignmentSegment, startLabel: string, endLabel: string) => {
    const from =
        segment.fromOriginalMs === null
            ? startLabel
            : timeDurationDisplay(Math.max(0, segment.fromOriginalMs), 1, false);
    const to =
        segment.toOriginalMs === null ? endLabel : timeDurationDisplay(Math.max(0, segment.toOriginalMs), 1, false);
    return `${from} → ${to}`;
};

const SubtitleSyncDialog = ({
    subtitles,
    subtitleFileNames,
    subtitleReader,
    detectedTracks = [],
    syncStatus,
    onFetchDetectedTrackCues,
    onApplyAlignment,
    onUndoAlignment,
    onToggleAudioSync,
    onClose,
}: SubtitleSyncDialogProps) => {
    const { t } = useTranslation();
    const tracks = useMemo(() => Array.from(new Set(subtitles.map((s) => s.track))).sort((a, b) => a - b), [subtitles]);
    const usableDetectedTracks = useMemo(
        () => detectedTracks.filter((track) => !track.disabledReason && !track.progressive && track.url !== '-'),
        [detectedTracks]
    );
    const trackLabel = useCallback(
        (track: number) => subtitleFileNames[track] || t('subtitleSync.trackLabel', { number: track + 1 }),
        [subtitleFileNames, t]
    );

    const defaultReference = useMemo(() => {
        if (usableDetectedTracks.length > 0 && onFetchDetectedTrackCues) {
            return `${DETECTED_PREFIX}${usableDetectedTracks[0].id}`;
        }
        if (tracks.length > 1) {
            return `${TRACK_PREFIX}${tracks[1]}`;
        }
        return UPLOAD;
    }, [usableDetectedTracks, onFetchDetectedTrackCues, tracks]);

    const [primaryTrack, setPrimaryTrack] = useState(tracks[0] ?? 0);
    const [reference, setReference] = useState(defaultReference);
    const userChangedReferenceRef = useRef(false);
    const [mode, setMode] = useState<AlignmentMode>('auto');
    const [file, setFile] = useState<File>();
    const [result, setResult] = useState<SubtitleAlignmentResult>();
    const [detectedReferenceCues, setDetectedReferenceCues] = useState<TimingCue[]>();
    const [detectedReferenceLabel, setDetectedReferenceLabel] = useState<string>();
    const [previousTimings, setPreviousTimings] = useState<TrackCueTimingSnapshot[]>();
    const [error, setError] = useState(false);
    const [loading, setLoading] = useState(false);

    useEffect(() => {
        if (!userChangedReferenceRef.current && usableDetectedTracks.length > 0 && onFetchDetectedTrackCues) {
            setReference(`${DETECTED_PREFIX}${usableDetectedTracks[0].id}`);
        }
    }, [usableDetectedTracks, onFetchDetectedTrackCues]);

    const applied = previousTimings !== undefined;
    const isAudioRef = reference === AUDIO_REF;
    const detected = result !== undefined && result.confidence > 0 && result.segments.length > 0;
    const canDetect = !isAudioRef && (reference !== UPLOAD || file !== undefined);

    const resetDetection = () => {
        setResult(undefined);
        setDetectedReferenceCues(undefined);
        setDetectedReferenceLabel(undefined);
        setError(false);
    };

    const handlePrimaryChange = (value: string) => {
        const nextPrimary = Number(value);
        setPrimaryTrack(nextPrimary);
        if (reference === `${TRACK_PREFIX}${nextPrimary}`) {
            setReference(UPLOAD);
        }
        resetDetection();
    };

    const handleReferenceChange = (value: string) => {
        userChangedReferenceRef.current = true;
        setReference(value);
        resetDetection();
    };

    const handleModeChange = (value: string) => {
        setMode(value as AlignmentMode);
        resetDetection();
    };

    const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
        const selected = e.target.files?.[0];
        e.target.value = '';
        if (selected) {
            setFile(selected);
            resetDetection();
        }
    };

    const handleDetect = async () => {
        setError(false);
        setLoading(true);

        try {
            const primaryCues: TimingCue[] = subtitles
                .filter((s) => s.track === primaryTrack)
                .map((s) => ({
                    start: s.unalignedStart ?? s.originalStart,
                    end: s.unalignedEnd ?? s.originalEnd,
                }));

            let referenceCues: TimingCue[] = [];
            let referenceLabel: string | undefined;
            if (reference === UPLOAD) {
                if (!file) return;
                referenceLabel = file.name;
                const nodes = await subtitleReader.subtitles([{ fileParts: [file] }]);
                referenceCues = nodes.map((n) => ({ start: n.start, end: n.end }));
            } else if (reference.startsWith(TRACK_PREFIX)) {
                const refTrackIndex = Number(reference.slice(TRACK_PREFIX.length));
                referenceLabel = trackLabel(refTrackIndex);
                referenceCues = subtitles
                    .filter((s) => s.track === refTrackIndex)
                    .map((s) => ({ start: s.originalStart, end: s.originalEnd }));
            } else if (reference.startsWith(DETECTED_PREFIX)) {
                const trackId = reference.slice(DETECTED_PREFIX.length);
                const detectedTrack = usableDetectedTracks.find((tr) => tr.id === trackId);
                if (!detectedTrack || !onFetchDetectedTrackCues) {
                    setError(true);
                    return;
                }
                referenceLabel = detectedTrack.label;
                referenceCues = await onFetchDetectedTrackCues(detectedTrack);
            }

            setDetectedReferenceCues(referenceCues);
            setDetectedReferenceLabel(referenceLabel);
            setResult(alignSubtitles(primaryCues, referenceCues, { mode }));
        } catch {
            setError(true);
        } finally {
            setLoading(false);
        }
    };

    const handleApply = () => {
        if (!result || result.segments.length === 0) return;

        const snapshot: TrackCueTimingSnapshot[] = subtitles
            .filter((s) => s.track === primaryTrack)
            .map((s) => ({
                start: s.start,
                end: s.end,
                originalStart: s.originalStart,
                originalEnd: s.originalEnd,
            }));
        setPreviousTimings(snapshot);
        onApplyAlignment(primaryTrack, result.segments, mode, detectedReferenceCues, detectedReferenceLabel);
    };

    const activeStatusText = useMemo(() => {
        if (!syncStatus) return undefined;
        if (syncStatus.listening) {
            return t('subtitleSync.statusListening');
        }
        if (syncStatus.source === 'subtitle') {
            const modeText =
                syncStatus.mode === 'auto'
                    ? t('subtitleSync.modeShortAuto')
                    : syncStatus.mode === 'constant'
                      ? t('subtitleSync.modeShortConstant')
                      : t('subtitleSync.modeShortOff');
            return t('subtitleSync.statusSubtitle', {
                reference: syncStatus.referenceLabel || t('subtitleSync.reference'),
                mode: modeText,
            });
        }
        if (syncStatus.source === 'audio') {
            const modeText =
                syncStatus.mode === 'none' ? t('subtitleSync.modeShortOff') : t('subtitleSync.modeShortConstant');
            return t('subtitleSync.statusAudio', { mode: modeText });
        }
        return undefined;
    }, [syncStatus, t]);

    const handleUndo = () => {
        if (previousTimings === undefined) return;
        onUndoAlignment(primaryTrack, previousTimings);
        setPreviousTimings(undefined);
    };

    return (
        <Dialog open onClose={onClose} fullWidth maxWidth="xs">
            <DialogTitle>{t('subtitleSync.title')}</DialogTitle>
            <DialogContent>
                <Stack spacing={2} sx={{ mt: 1 }}>
                    <Typography variant="body2" color="text.secondary">
                        {t('subtitleSync.description')}
                    </Typography>
                    {activeStatusText && <Alert severity="info">{activeStatusText}</Alert>}
                    {tracks.length > 1 && (
                        <TextField
                            select
                            fullWidth
                            disabled={applied}
                            label={t('subtitleSync.primaryTrack')}
                            value={String(primaryTrack)}
                            onChange={(e) => handlePrimaryChange(e.target.value)}
                        >
                            {tracks.map((track) => (
                                <MenuItem key={track} value={String(track)}>
                                    {trackLabel(track)}
                                </MenuItem>
                            ))}
                        </TextField>
                    )}
                    <TextField
                        select
                        fullWidth
                        disabled={applied}
                        label={t('subtitleSync.reference')}
                        value={reference}
                        onChange={(e) => handleReferenceChange(e.target.value)}
                    >
                        {onFetchDetectedTrackCues &&
                            usableDetectedTracks.map((track) => (
                                <MenuItem key={`detected:${track.id}`} value={`${DETECTED_PREFIX}${track.id}`}>
                                    <SubtitlesOutlinedIcon fontSize="small" sx={{ mr: 1, verticalAlign: 'middle' }} />
                                    {track.label}
                                </MenuItem>
                            ))}
                        {tracks
                            .filter((track) => track !== primaryTrack)
                            .map((track) => (
                                <MenuItem key={`track:${track}`} value={`${TRACK_PREFIX}${track}`}>
                                    {trackLabel(track)}
                                </MenuItem>
                            ))}
                        <MenuItem value={UPLOAD}>{t('subtitleSync.uploadFile')}</MenuItem>
                        {onToggleAudioSync && <Divider />}
                        {onToggleAudioSync && (
                            <MenuItem value={AUDIO_REF}>
                                <GraphicEqIcon fontSize="small" sx={{ mr: 1, verticalAlign: 'middle' }} />
                                {t('subtitleSync.audioReference')}
                            </MenuItem>
                        )}
                    </TextField>
                    {reference === UPLOAD && (
                        <Button variant="outlined" component="label" disabled={applied}>
                            {file?.name ?? t('subtitleSync.chooseFile')}
                            <input
                                type="file"
                                accept=".srt,.ass,.vtt,.sup,.dfxp,.ttml2"
                                hidden
                                onChange={handleFileChange}
                            />
                        </Button>
                    )}
                    {isAudioRef ? (
                        <Alert severity="info">{t('subtitleSync.audioReferenceHint')}</Alert>
                    ) : (
                        <TextField
                            select
                            fullWidth
                            size="small"
                            disabled={applied}
                            label={t('subtitleSync.mode')}
                            value={mode}
                            onChange={(e) => handleModeChange(e.target.value)}
                        >
                            <MenuItem value="auto">{t('subtitleSync.modeAuto')}</MenuItem>
                            <MenuItem value="constant">{t('subtitleSync.modeConstant')}</MenuItem>
                        </TextField>
                    )}
                    {loading && <CircularProgress size={24} sx={{ alignSelf: 'center' }} />}
                    {error && <Alert severity="error">{t('subtitleSync.fileError')}</Alert>}
                    {!applied &&
                        result &&
                        (result.confidence > 0 && result.segments.length > 0 ? (
                            <Stack spacing={1}>
                                {result.usedSplits ? (
                                    <>
                                        <Typography>
                                            {t('subtitleSync.detectedSplits', { count: result.segments.length })}
                                        </Typography>
                                        <Box
                                            sx={{
                                                maxHeight: 140,
                                                overflowY: 'auto',
                                                px: 1.5,
                                                py: 1,
                                                borderRadius: 1,
                                                bgcolor: 'action.hover',
                                            }}
                                        >
                                            {result.segments.map((seg, idx) => (
                                                <Typography key={idx} variant="caption" display="block">
                                                    {`${formatSegmentRange(
                                                        seg,
                                                        t('subtitleSync.segmentStart'),
                                                        t('subtitleSync.segmentEnd')
                                                    )}: ${formatAsSignedMs(seg.offsetMs)}`}
                                                </Typography>
                                            ))}
                                        </Box>
                                    </>
                                ) : (
                                    <Typography>
                                        {t('subtitleSync.detectedOffset', {
                                            offset: formatAsSignedMs(result.offsetMs),
                                        })}
                                    </Typography>
                                )}
                                <Typography variant="body2" color="text.secondary">
                                    {t('subtitleSync.confidence', { percent: Math.round(result.confidence * 100) })}
                                </Typography>
                                {result.confidence < LOW_CONFIDENCE && (
                                    <Alert severity="warning">{t('subtitleSync.lowConfidence')}</Alert>
                                )}
                            </Stack>
                        ) : (
                            <Alert severity="warning">{t('subtitleSync.noMatch')}</Alert>
                        ))}
                    {applied && result && (
                        <Alert severity="success">
                            {result.usedSplits
                                ? t('subtitleSync.appliedSplits', { count: result.segments.length })
                                : t('subtitleSync.applied', { offset: formatAsSignedMs(result.offsetMs) })}
                        </Alert>
                    )}
                </Stack>
            </DialogContent>
            <DialogActions>
                <Button onClick={onClose}>{t('action.close')}</Button>
                {isAudioRef && onToggleAudioSync ? (
                    <Button
                        variant="contained"
                        color={syncStatus?.listening ? 'secondary' : 'primary'}
                        onClick={() => {
                            onToggleAudioSync(primaryTrack);
                            onClose();
                        }}
                    >
                        {syncStatus?.listening ? t('subtitleSync.stopAudioSync') : t('subtitleSync.startAudioSync')}
                    </Button>
                ) : applied ? (
                    <Button onClick={handleUndo}>{t('subtitleSync.undo')}</Button>
                ) : (
                    <>
                        <Button onClick={handleDetect} disabled={!canDetect || loading}>
                            {t('subtitleSync.detect')}
                        </Button>
                        <Button variant="contained" onClick={handleApply} disabled={!detected}>
                            {t('subtitleSync.apply')}
                        </Button>
                    </>
                )}
            </DialogActions>
        </Dialog>
    );
};

export default SubtitleSyncDialog;
