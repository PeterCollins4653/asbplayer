import Button from '@mui/material/Button';
import CircularProgress from '@mui/material/CircularProgress';
import CloseIcon from '@mui/icons-material/Close';
import MovieOutlinedIcon from '@mui/icons-material/MovieOutlined';
import DescriptionOutlinedIcon from '@mui/icons-material/DescriptionOutlined';
import CloudOutlinedIcon from '@mui/icons-material/CloudOutlined';
import GraphicEqIcon from '@mui/icons-material/GraphicEq';
import SubtitlesOutlinedIcon from '@mui/icons-material/SubtitlesOutlined';
import Dialog from '@mui/material/Dialog';
import Divider from '@mui/material/Divider';
import DialogActions from '@mui/material/DialogActions';
import DialogContent from '@mui/material/DialogContent';
import DialogContentText from '@mui/material/DialogContentText';
import Grid from '@mui/material/Grid';
import IconButton from '@mui/material/IconButton';
import SettingsIcon from '@mui/icons-material/Settings';
import MenuItem from '@mui/material/MenuItem';
import TextField from '@mui/material/TextField';
import Toolbar from '@mui/material/Toolbar';
import Typography from '@mui/material/Typography';
import makeStyles from '@mui/styles/makeStyles';
import Switch from '@mui/material/Switch';
import LabelWithHoverEffect from '@project/common/ui/components/LabelWithHoverEffect';
import type { ConfirmedVideoDataSubtitleTrack, VideoDataSubtitleTrack } from '@project/common/model';
import { VideoDataUiOpenReason } from '@project/common/model';
import type { TrackSyncRequest } from '@project/common/protocol/message';
import type { AlignmentMode } from '@project/common/subtitle-sync';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { isMobile } from 'react-device-detect';
import { fullScreenDialogSlotProps } from '@project/common/ui/components/PanelDialog';
import MiniProfileSelector from '@project/common/ui/components/MiniProfileSelector';
import type { Profile } from '@project/common/settings';
import Alert from '@mui/material/Alert';
import type { ButtonBaseActions } from '@mui/material/ButtonBase';
import type { GenericParseType, OnlineSubtitleSourceConfig } from '@project/common/global-state';
import OnlineSubtitleSourceDialog from '@project/common/ui/components/OnlineSubtitleSourceDialog';
import type { TFunction } from 'i18next';
import type { FileSelector, FileWithId } from '@project/common/file-selector';
import type { ProbedAudioTrack } from '@project/common/media-probe';
import { audioCodecDisplayName } from '@project/common/media-probe';
import { emptySubtitleSlotId, isEmptySubtitleSlot } from '@project/common/util';
import { genericSubtitleDisplayLabel } from '@project/common/util/subtitle-language';
import { AUDIO_EXT_SET, VIDEO_EXT_SET, getExtension } from '@project/common/media-sources';

const downloadedSubtitleIdPattern = /^https?:/;
const audioSyncReferenceId = '__asbplayer_audio_sync__';

const isFileSubtitle = (subtitle: VideoDataSubtitleTrack) =>
    subtitle.file !== undefined || downloadedSubtitleIdPattern.test(subtitle.id);

const subtitleTrackIcon = (subtitle: VideoDataSubtitleTrack) => {
    if (subtitle.embedded) return MovieOutlinedIcon;
    if (downloadedSubtitleIdPattern.test(subtitle.id)) return CloudOutlinedIcon;
    if (subtitle.url) return SubtitlesOutlinedIcon;
    return DescriptionOutlinedIcon;
};

const createClasses = makeStyles(() => ({
    relative: {
        position: 'relative',
    },
    spinner: {
        position: 'absolute',
        right: 'calc(1em + 14px)',
        top: 'calc(50% - 13px)',
        fontSize: '1.5em',
    },
    hide: {
        display: 'none',
    },
}));

// An auto-calculated video name based on selected track
function calculateVideoName(baseName: string, label: string, fileSubtitle: boolean) {
    if (baseName === '' && label) {
        return label;
    }

    if (label && !baseName.includes(label) && !fileSubtitle) {
        return `${baseName} - ${label}`;
    }

    return baseName;
}

const normalizeOnlineSubtitleFileName = (name: string, sourceUrl: string) => {
    const trimmedName = name.trim();
    const defaultExtension = 'srt';
    const sourceUrlPath = (() => {
        try {
            return new URL(sourceUrl).pathname;
        } catch {
            return sourceUrl;
        }
    })();
    const sourceUrlFileName = sourceUrlPath.split('/').pop() ?? '';
    const sourceUrlLastDotIndex = sourceUrlFileName.lastIndexOf('.');
    const sourceUrlExtension =
        sourceUrlLastDotIndex > 0 && sourceUrlLastDotIndex < sourceUrlFileName.length - 1
            ? sourceUrlFileName.substring(sourceUrlLastDotIndex + 1)
            : undefined;

    if (trimmedName.length === 0) {
        // Handle incomplete source metadata (empty display name) deterministically.
        const fallbackExtension = sourceUrlExtension ?? defaultExtension;
        return {
            normalizedName: `subtitle.${fallbackExtension}`,
            extension: fallbackExtension,
        };
    }

    const lastDotIndex = trimmedName.lastIndexOf('.');
    if (lastDotIndex > 0 && lastDotIndex < trimmedName.length - 1) {
        return {
            normalizedName: trimmedName,
            extension: trimmedName.substring(lastDotIndex + 1),
        };
    }

    // Keep name/extension consistent when display name has no extension but URL still has one.
    const fallbackExtension = sourceUrlExtension ?? defaultExtension;
    return {
        normalizedName: `${trimmedName}.${fallbackExtension}`,
        extension: fallbackExtension,
    };
};

export const emptySubtitleTrack = (t: TFunction) => {
    return {
        id: emptySubtitleSlotId,
        language: '-',
        url: '-',
        label: t('extension.videoDataSync.emptySubtitleTrack'),
        extension: 'srt',
    };
};

const initialTrackIds = [emptySubtitleSlotId, emptySubtitleSlotId, emptySubtitleSlotId];

export const useVideoDataSyncDialogState = (files?: readonly (FileWithId | undefined)[]) => {
    const { t } = useTranslation();
    const [subtitleTrackSelectorOpen, setSubtitleTrackSelectorOpen] = useState<boolean>(false);
    const [subtitleTrackSelectorDisabled, setSubtitleTrackSelectorDisabled] = useState<boolean>(false);
    const [subtitleTrackSelectorTracks, setSubtitleTrackSelectorTracks] = useState<VideoDataSubtitleTrack[]>([
        emptySubtitleTrack(t),
    ]);
    useEffect(() => {
        for (const track of subtitleTrackSelectorTracks) {
            if (isEmptySubtitleSlot(track)) {
                track.label = t('extension.videoDataSync.emptySubtitleTrack');
            }
        }
    }, [t, subtitleTrackSelectorTracks]);
    const [subtitleTrackSelectorSelectedTrackIds, setSubtitleTrackSelectorSelectedTrackIds] =
        useState<string[]>(initialTrackIds);
    const openSubtitleTrackSelectorWithFiles = useCallback(
        (candidates?: readonly (FileWithId | undefined)[]) => {
            if (candidates !== undefined) {
                const loadedTracks = new Map<string, VideoDataSubtitleTrack>();
                for (const candidate of candidates) {
                    if (!candidate || isEmptySubtitleSlot(candidate)) continue;
                    const { file, id, embedded } = candidate;
                    loadedTracks.set(id, {
                        id,
                        embedded,
                        label: file.name,
                        file,
                        extension: file.name.substring(file.name.lastIndexOf('.') + 1),
                    });
                }
                // A zero-byte SRT preserves empty slots without making confirmation fetch the "-" URL.
                setSubtitleTrackSelectorTracks([
                    { ...emptySubtitleTrack(t), file: new File([''], '.srt') },
                    ...loadedTracks.values(),
                ]);
                setSubtitleTrackSelectorSelectedTrackIds(
                    initialTrackIds.map((_, index) => candidates[index]?.id ?? emptySubtitleSlotId)
                );
            }
            setSubtitleTrackSelectorOpen(true);
        },
        [t]
    );
    const openSubtitleTrackSelector = useCallback(
        () => openSubtitleTrackSelectorWithFiles(files),
        [files, openSubtitleTrackSelectorWithFiles]
    );
    const closeSubtitleTrackSelector = useCallback(() => setSubtitleTrackSelectorOpen(false), []);

    return {
        subtitleTrackSelectorOpen,
        openSubtitleTrackSelector,
        openSubtitleTrackSelectorWithFiles,
        closeSubtitleTrackSelector,
        subtitleTrackSelectorSelectedTrackIds,
        setSubtitleTrackSelectorSelectedTrackIds,
        subtitleTrackSelectorTracks,
        setSubtitleTrackSelectorTracks,
        subtitleTrackSelectorDisabled,
        setSubtitleTrackSelectorDisabled,
    };
};

interface Props {
    open: boolean;
    disabled: boolean;
    isLoading: boolean;
    discovering?: boolean;
    // The video name automatically supplied by asbplayer's content script
    // Not to be confused with the auto-calculated video name when user selects a subtitle track
    suggestedName: string;
    audioTracks?: readonly ProbedAudioTrack[];
    audioTrackIndex?: number;
    subtitleTracks: VideoDataSubtitleTrack[];
    selectedSubtitleTrackIds: readonly string[];
    defaultCheckboxState: boolean;
    error: string;
    openReason: VideoDataUiOpenReason;
    profiles: Profile[];
    activeProfile?: string;
    onlineSubtitleSourceConfig: OnlineSubtitleSourceConfig;
    clientId: string;
    hasSeenFtue?: boolean;
    hideRememberTrackPreferenceToggle?: boolean;
    hideVideoNameTextField?: boolean;
    isGenericPage?: boolean;
    showGenericPageOption?: boolean;
    genericSubtitleParser?: GenericParseType;
    showSubtitleSyncOption?: boolean;
    fileSelector: FileSelector;
    onCancel: () => void;
    onOpenSettings: () => void;
    onConfirm: (
        track: ConfirmedVideoDataSubtitleTrack[],
        shouldRememberTrackChoices: boolean,
        audioTrackIndex?: number,
        syncRequest?: TrackSyncRequest
    ) => void;
    onSetActiveProfile: (profile: string | undefined) => void;
    onOnlineSourceConfigChanged: (state: Partial<OnlineSubtitleSourceConfig>) => void;
    onDismissFtue: () => void;
    onGenericSubtitleParserChange?: (parse: GenericParseType) => void;
    onOpenFiles: (files: FileWithId[]) => void;
    onSubtitleTracks: (tracks: VideoDataSubtitleTrack[]) => void;
    onSelectedSubtitleTrackIds: (trackIds: string[]) => void;
}

export default function VideoDataSyncDialog({
    open,
    disabled,
    isLoading,
    discovering,
    suggestedName,
    audioTracks,
    audioTrackIndex,
    subtitleTracks,
    selectedSubtitleTrackIds,
    defaultCheckboxState,
    error,
    openReason,
    profiles,
    activeProfile,
    onlineSubtitleSourceConfig,
    clientId,
    hasSeenFtue,
    hideRememberTrackPreferenceToggle,
    hideVideoNameTextField,
    isGenericPage,
    showGenericPageOption,
    genericSubtitleParser,
    showSubtitleSyncOption,
    fileSelector,
    onCancel,
    onOpenSettings,
    onConfirm,
    onSetActiveProfile,
    onOnlineSourceConfigChanged,
    onDismissFtue,
    onGenericSubtitleParserChange,
    onOpenFiles,
    onSubtitleTracks,
    onSelectedSubtitleTrackIds,
}: Props) {
    const { t } = useTranslation();
    const [name, setName] = useState('');
    const [selectedAudioTrackIndex, setSelectedAudioTrackIndex] = useState(audioTrackIndex);
    useEffect(() => {
        if (open) setSelectedAudioTrackIndex(audioTrackIndex);
    }, [open, audioTrackIndex, audioTracks]);
    const [shouldRememberTrackChoices, setShouldRememberTrackChoices] = useState(false);
    const [genericSubtitleParserChanged, setGenericSubtitleParserChanged] = useState(false);
    const [syncTargetSlot, setSyncTargetSlot] = useState<number>(0);
    const [syncReferenceTrackId, setSyncReferenceTrackId] = useState<string>(emptySubtitleSlotId);
    const [syncMode, setSyncMode] = useState<AlignmentMode>('auto');
    const trimmedName = name.trim();
    const classes = createClasses();

    useEffect(() => {
        if (open) {
            setShouldRememberTrackChoices(defaultCheckboxState);
            setSyncReferenceTrackId(emptySubtitleSlotId);
            setSyncMode('auto');
        }
    }, [open, defaultCheckboxState]);

    const selectedFileTrackSlots = useMemo(() => {
        const slots: { slotIndex: number; track: VideoDataSubtitleTrack }[] = [];
        selectedSubtitleTrackIds.forEach((id, slotIndex) => {
            if (id === emptySubtitleSlotId) return;
            const track = subtitleTracks.find((t) => t.id === id);
            if (track && isFileSubtitle(track) && !track.disabledReason) {
                slots.push({ slotIndex, track });
            }
        });
        return slots;
    }, [selectedSubtitleTrackIds, subtitleTracks]);

    const activeSyncTargetSlot = useMemo(() => {
        if (selectedFileTrackSlots.some((s) => s.slotIndex === syncTargetSlot)) {
            return syncTargetSlot;
        }
        return selectedFileTrackSlots[0]?.slotIndex ?? 0;
    }, [selectedFileTrackSlots, syncTargetSlot]);

    const activeSyncTargetTrackId = selectedSubtitleTrackIds[activeSyncTargetSlot];

    const syncReferenceCandidates = useMemo(
        () =>
            subtitleTracks.filter(
                (track) =>
                    !isEmptySubtitleSlot(track) &&
                    !track.disabledReason &&
                    !track.progressive &&
                    track.id !== activeSyncTargetTrackId
            ),
        [subtitleTracks, activeSyncTargetTrackId]
    );

    const selectedSyncReferenceTrack = useMemo(
        () => syncReferenceCandidates.find((track) => track.id === syncReferenceTrackId),
        [syncReferenceCandidates, syncReferenceTrackId]
    );

    const audioSyncSelected = syncReferenceTrackId === audioSyncReferenceId;

    const canShowSubtitleSync = Boolean(showSubtitleSyncOption) && selectedFileTrackSlots.length > 0;

    useEffect(() => {
        if (open) setGenericSubtitleParserChanged(false);
    }, [open]);

    useEffect(() => {
        setName((name) => {
            if (!subtitleTracks) {
                // Unable to calculate the video name
                return name;
            }

            // If the video name is not calculated yet,
            // or has already been calculated and not changed by the user,
            // then calculate it (possibly again)
            if (
                !name ||
                name === suggestedName ||
                subtitleTracks.find(
                    (track) =>
                        track.url !== '-' &&
                        name === calculateVideoName(suggestedName, track.label, isFileSubtitle(track))
                )
            ) {
                const selectedTrack = subtitleTracks.find((track) => track.id === selectedSubtitleTrackIds[0]);

                if (selectedTrack === undefined || selectedTrack.url === '-') {
                    return suggestedName;
                }

                return calculateVideoName(suggestedName, selectedTrack.label, isFileSubtitle(selectedTrack));
            }

            // Otherwise, let the name be whatever the user set it to
            return name;
        });
    }, [suggestedName, selectedSubtitleTrackIds, subtitleTracks]);

    function toConfirmedSubtitleTrack(subtitle: VideoDataSubtitleTrack): ConfirmedVideoDataSubtitleTrack {
        const { file, label } = subtitle;
        const fileName = file?.name ?? label;
        const trackName = isFileSubtitle(subtitle)
            ? fileName.substring(0, fileName.lastIndexOf('.'))
            : calculateVideoName(trimmedName, label, false);

        return {
            name: trackName,
            ...subtitle,
        };
    }

    function handleOkButtonClick() {
        const selectedSubtitleTracks: ConfirmedVideoDataSubtitleTrack[] = allSelectedSubtitleTracks();
        const syncRequest: TrackSyncRequest | undefined = !canShowSubtitleSync
            ? undefined
            : audioSyncSelected
              ? {
                    targetTrackIndex: activeSyncTargetSlot,
                    source: 'audio',
                    mode: 'constant',
                }
              : selectedSyncReferenceTrack !== undefined
                ? {
                      targetTrackIndex: activeSyncTargetSlot,
                      source: 'subtitle',
                      referenceTrack: toConfirmedSubtitleTrack(selectedSyncReferenceTrack),
                      mode: syncMode,
                  }
                : undefined;
        onConfirm(
            selectedSubtitleTracks,
            shouldRememberTrackChoices,
            audioTracks?.length === 1 ? undefined : selectedAudioTrackIndex,
            syncRequest
        );
    }

    function handleRememberTrackChoices() {
        setShouldRememberTrackChoices(!shouldRememberTrackChoices);
    }

    function handleGenericSubtitleParserChange(parse: GenericParseType) {
        onGenericSubtitleParserChange?.(parse);
        setGenericSubtitleParserChanged(true);
    }

    function allSelectedSubtitleTracks() {
        const selectedSubtitleTracks: ConfirmedVideoDataSubtitleTrack[] = selectedSubtitleTrackIds
            .map((selected): ConfirmedVideoDataSubtitleTrack | undefined => {
                const subtitle = subtitleTracks.find((subtitle) => subtitle.id === selected) ??
                    subtitleTracks.find(isEmptySubtitleSlot) ?? {
                        id: emptySubtitleSlotId,
                        label: '',
                        language: '-',
                        url: '-',
                        extension: 'srt',
                    };
                if (subtitle) {
                    const { file, label } = subtitle;
                    if (subtitle.disabledReason) return;
                    const fileName = file?.name ?? label;
                    const trackName = isFileSubtitle(subtitle)
                        ? fileName.substring(0, fileName.lastIndexOf('.')) // Confirmed names omit the extension because download consumers add it back.
                        : calculateVideoName(trimmedName, label, false);

                    return {
                        name: trackName,
                        ...subtitle,
                    };
                }
            })
            .filter((track): track is ConfirmedVideoDataSubtitleTrack => track !== undefined);

        return selectedSubtitleTracks;
    }

    function generateSubtitleTrackSelectors(numberOfSubtitleTrackSelectors: number) {
        const subtitleTrackSelectors = [];
        for (let i = 0; i < numberOfSubtitleTrackSelectors; i++) {
            subtitleTrackSelectors.push(
                <Grid item key={i} style={{ width: '100%' }}>
                    <div className={classes.relative}>
                        <TextField
                            select
                            fullWidth
                            key={i}
                            error={!!error}
                            color="primary"
                            variant="filled"
                            label={`${t('extension.videoDataSync.subtitleTrack')} ${i + 1}`}
                            helperText={error || ''}
                            value={
                                subtitleTracks.find((track) => track.id === selectedSubtitleTrackIds[i])?.id ??
                                emptySubtitleSlotId
                            }
                            disabled={isLoading || disabled}
                            onChange={(e) => {
                                if (e.target.value === undefined) return;
                                const newSelectedSubtitles = [...selectedSubtitleTrackIds];
                                newSelectedSubtitles[i] = e.target.value;
                                onSelectedSubtitleTrackIds(newSelectedSubtitles);
                                setFocusOkAfterFileSelection(true);
                            }}
                        >
                            {[
                                ...subtitleTracks.filter((track) => !track.embedded),
                                ...subtitleTracks.filter((track) => track.embedded),
                            ].map((subtitle) => {
                                const Icon = subtitleTrackIcon(subtitle);
                                return (
                                    <MenuItem
                                        value={subtitle.id}
                                        key={subtitle.id}
                                        disabled={!!subtitle.disabledReason}
                                    >
                                        {!isEmptySubtitleSlot(subtitle) && (
                                            <Icon fontSize="small" sx={{ mr: 1, verticalAlign: 'middle' }} />
                                        )}
                                        {subtitle.label}
                                        {subtitle.disabledReason ? ` — ${subtitle.disabledReason}` : ''}
                                    </MenuItem>
                                );
                            })}
                            <MenuItem onClick={() => handleOpenFile(i)}>{t('action.openFiles')}</MenuItem>
                            <MenuItem onClick={() => handleOpenOnline(i)}>
                                {t('onlineSubtitleSources.searchOnlineSubtitles')}
                            </MenuItem>
                        </TextField>
                        {(isLoading || discovering) && (
                            <span className={classes.spinner}>
                                <CircularProgress size={20} color="primary" />
                            </span>
                        )}
                    </div>
                </Grid>
            );
        }
        return subtitleTrackSelectors;
    }

    const threeSubtitleTrackSelectors = generateSubtitleTrackSelectors(3);
    const okActionRef = useRef<ButtonBaseActions | null>(null);
    const videoNameRef = useRef<HTMLInputElement>(null);
    const [focusOkAfterFileSelection, setFocusOkAfterFileSelection] = useState(false);

    const hasDisabledSelection = selectedSubtitleTrackIds.some((id) =>
        subtitleTracks.some((track) => track.id === id && Boolean(track.disabledReason))
    );

    useEffect(() => {
        if (!open) {
            setFocusOkAfterFileSelection(false);
            return;
        }

        if (
            (hideVideoNameTextField || trimmedName) &&
            (focusOkAfterFileSelection || !videoNameRef.current?.contains(document.activeElement)) &&
            !disabled &&
            !hasDisabledSelection
        ) {
            okActionRef.current?.focusVisible();
            setFocusOkAfterFileSelection(false);
        }
    }, [open, trimmedName, disabled, hasDisabledSelection, hideVideoNameTextField, focusOkAfterFileSelection]);

    const [fileInputTrackNumber, setFileInputTrackNumber] = useState<number>();
    const [onlineDialogOpen, setOnlineDialogOpen] = useState(false);
    const [onlineDialogTrackNumber, setOnlineDialogTrackNumber] = useState<number>();
    const detectedTitleHint = useMemo(() => suggestedName.trim(), [suggestedName]);

    useEffect(() => {
        return fileSelector.onFilesSelected((files) => {
            if (!files || files.length === 0) {
                return;
            }

            setFocusOkAfterFileSelection(true);

            if (
                fileInputTrackNumber === undefined ||
                files.some(({ file }) => {
                    const extension = getExtension(file.name);
                    return VIDEO_EXT_SET.has(extension) || AUDIO_EXT_SET.has(extension);
                })
            ) {
                onOpenFiles(files);
            } else {
                const fileTracks: VideoDataSubtitleTrack[] = [...files].map((fileWithId) => {
                    const { file, id } = fileWithId;
                    const extension = file.name.substring(file.name.lastIndexOf('.') + 1, file.name.length);
                    return {
                        label: file.name,
                        id,
                        file,
                        extension,
                    };
                });

                if (fileTracks.length > 0) {
                    onSubtitleTracks([...subtitleTracks, ...fileTracks]);
                    const selectedIdsByTrackNumber = [...selectedSubtitleTrackIds];
                    selectedIdsByTrackNumber[fileInputTrackNumber] = fileTracks[0].id;
                    onSelectedSubtitleTrackIds(selectedIdsByTrackNumber);
                }
            }
        });
    }, [
        fileSelector,
        fileInputTrackNumber,
        subtitleTracks,
        selectedSubtitleTrackIds,
        onOpenFiles,
        onSubtitleTracks,
        onSelectedSubtitleTrackIds,
    ]);

    const handleOpenFile = useCallback(
        (track?: number) => {
            setFileInputTrackNumber(track);
            fileSelector.open();
        },
        [fileSelector]
    );

    const handleOpenOnline = useCallback((track?: number) => {
        setOnlineDialogTrackNumber(track);
        setOnlineDialogOpen(true);
    }, []);

    const handleOnlineDialogClose = useCallback(() => {
        setOnlineDialogOpen(false);
    }, []);

    const handleImportOnlineFile = useCallback(
        async ({ name, url }: { name: string; url: string }) => {
            const { normalizedName, extension } = normalizeOnlineSubtitleFileName(name, url);
            const track = {
                label: normalizedName,
                id: url,
                url,
                extension,
            } satisfies VideoDataSubtitleTrack;

            onSubtitleTracks([...subtitleTracks, track]);
            const newSelectedSubtitleTrackIds = [...selectedSubtitleTrackIds];
            if (onlineDialogTrackNumber !== undefined) {
                newSelectedSubtitleTrackIds[onlineDialogTrackNumber] = track.id;
            } else {
                const firstEmptyIndex = newSelectedSubtitleTrackIds.findIndex((id) => id === emptySubtitleSlotId);
                if (firstEmptyIndex >= 0) {
                    newSelectedSubtitleTrackIds[firstEmptyIndex] = track.id;
                } else {
                    newSelectedSubtitleTrackIds[0] = track.id;
                }
            }
            onSelectedSubtitleTrackIds(newSelectedSubtitleTrackIds);
        },
        [
            subtitleTracks,
            selectedSubtitleTrackIds,
            onlineDialogTrackNumber,
            onSubtitleTracks,
            onSelectedSubtitleTrackIds,
        ]
    );

    return (
        <>
            <Dialog
                disableRestoreFocus
                disableEnforceFocus
                fullWidth
                maxWidth="sm"
                fullScreen={isMobile}
                slotProps={fullScreenDialogSlotProps(isMobile)}
                open={open}
                onClose={onCancel}
            >
                <Toolbar>
                    <Typography variant="h6" style={{ flexGrow: 1 }}>
                        {t('extension.videoDataSync.selectSubtitles')}
                    </Typography>
                    <MiniProfileSelector
                        profiles={profiles}
                        activeProfile={activeProfile}
                        onSetActiveProfile={onSetActiveProfile}
                    />
                    {onOpenSettings && (
                        <IconButton edge="end" onClick={onOpenSettings}>
                            <SettingsIcon />
                        </IconButton>
                    )}
                    {onCancel && (
                        <IconButton edge="end" onClick={() => onCancel()}>
                            <CloseIcon />
                        </IconButton>
                    )}
                </Toolbar>
                <DialogContent>
                    {openReason === VideoDataUiOpenReason.miningCommand && (
                        <DialogContentText>{t('extension.videoDataSync.loadSubtitlesFirst')}</DialogContentText>
                    )}
                    {openReason === VideoDataUiOpenReason.failedToAutoLoadPreferredTrack && (
                        <DialogContentText>{t('extension.videoDataSync.failedToAutoLoad')}</DialogContentText>
                    )}
                    <form>
                        <Grid container direction="column" spacing={2}>
                            {!hasSeenFtue && (
                                <Grid item>
                                    <Alert
                                        severity="info"
                                        action={
                                            <Button onClick={onDismissFtue} size="small">
                                                {t('action.ok')}
                                            </Button>
                                        }
                                    >
                                        {t('extension.videoDataSync.ftue')}
                                    </Alert>
                                </Grid>
                            )}
                            {!hideVideoNameTextField && (
                                <Grid item>
                                    <TextField
                                        ref={videoNameRef}
                                        fullWidth
                                        multiline
                                        color="primary"
                                        variant="filled"
                                        label={t('extension.videoDataSync.videoName')}
                                        value={name}
                                        disabled={disabled}
                                        onChange={(e) => {
                                            setFocusOkAfterFileSelection(false);
                                            setName(e.target.value);
                                        }}
                                    />
                                </Grid>
                            )}
                            {audioTracks && audioTracks.length > 0 && (
                                <>
                                    <Grid item sx={{ minWidth: 0, width: '100%' }}>
                                        <TextField
                                            select
                                            fullWidth
                                            color="primary"
                                            variant="filled"
                                            label={t('ankiDialog.audio')}
                                            value={
                                                audioTracks.length === 1
                                                    ? audioTracks[0].trackIndex
                                                    : (selectedAudioTrackIndex ?? '')
                                            }
                                            disabled={isLoading || disabled}
                                            onChange={(event) =>
                                                setSelectedAudioTrackIndex(
                                                    event.target.value === '' ? undefined : Number(event.target.value)
                                                )
                                            }
                                            SelectProps={{
                                                displayEmpty: true,
                                                MenuProps: {
                                                    slotProps: { paper: { sx: { maxWidth: 'calc(100% - 32px)' } } },
                                                },
                                            }}
                                            InputLabelProps={{ shrink: true }}
                                        >
                                            {audioTracks.length > 1 && (
                                                <MenuItem value="">{t('settings.defaultProfile')}</MenuItem>
                                            )}
                                            {audioTracks.map((track) => (
                                                <MenuItem
                                                    key={track.trackIndex}
                                                    value={track.trackIndex}
                                                    sx={{
                                                        display: 'block',
                                                        whiteSpace: 'normal',
                                                        overflowWrap: 'anywhere',
                                                    }}
                                                >
                                                    {[
                                                        genericSubtitleDisplayLabel(track.title, track.language, ''),
                                                        audioCodecDisplayName(track.codec),
                                                        t('settings.subtitleTrackChoice', {
                                                            trackNumber: track.trackIndex + 1,
                                                        }),
                                                    ]
                                                        .filter(Boolean)
                                                        .join(' · ')}
                                                </MenuItem>
                                            ))}
                                        </TextField>
                                    </Grid>
                                    <Grid item>
                                        <Divider />
                                    </Grid>
                                </>
                            )}
                            {threeSubtitleTrackSelectors}
                            {canShowSubtitleSync && (
                                <>
                                    <Grid item>
                                        <Divider />
                                    </Grid>
                                    {selectedFileTrackSlots.length > 1 && (
                                        <Grid item style={{ width: '100%' }}>
                                            <TextField
                                                select
                                                fullWidth
                                                color="primary"
                                                variant="filled"
                                                label={t('subtitleSync.primaryTrack')}
                                                value={activeSyncTargetSlot}
                                                disabled={isLoading || disabled}
                                                onChange={(e) => setSyncTargetSlot(Number(e.target.value))}
                                            >
                                                {selectedFileTrackSlots.map(({ slotIndex, track }) => (
                                                    <MenuItem key={slotIndex} value={slotIndex}>
                                                        {`${t('extension.videoDataSync.subtitleTrack')} ${slotIndex + 1} — ${track.label}`}
                                                    </MenuItem>
                                                ))}
                                            </TextField>
                                        </Grid>
                                    )}
                                    <Grid item style={{ width: '100%' }}>
                                        <TextField
                                            select
                                            fullWidth
                                            color="primary"
                                            variant="filled"
                                            label={t('subtitleSync.syncTrackToReference', {
                                                trackNumber: activeSyncTargetSlot + 1,
                                            })}
                                            value={
                                                audioSyncSelected
                                                    ? audioSyncReferenceId
                                                    : (selectedSyncReferenceTrack?.id ?? emptySubtitleSlotId)
                                            }
                                            disabled={isLoading || disabled}
                                            onChange={(e) => setSyncReferenceTrackId(e.target.value)}
                                        >
                                            <MenuItem value={emptySubtitleSlotId}>
                                                {t('subtitleSync.noReference')}
                                            </MenuItem>
                                            {syncReferenceCandidates.map((subtitle) => {
                                                const Icon = subtitleTrackIcon(subtitle);
                                                return (
                                                    <MenuItem key={subtitle.id} value={subtitle.id}>
                                                        <Icon
                                                            fontSize="small"
                                                            sx={{ mr: 1, verticalAlign: 'middle' }}
                                                        />
                                                        {subtitle.label}
                                                    </MenuItem>
                                                );
                                            })}
                                            <Divider />
                                            <MenuItem value={audioSyncReferenceId}>
                                                <GraphicEqIcon
                                                    fontSize="small"
                                                    sx={{ mr: 1, verticalAlign: 'middle' }}
                                                />
                                                {t('subtitleSync.audioReference')}
                                            </MenuItem>
                                        </TextField>
                                    </Grid>
                                    {audioSyncSelected && (
                                        <Grid item>
                                            <Alert severity="info">{t('subtitleSync.audioReferenceHint')}</Alert>
                                        </Grid>
                                    )}
                                    {selectedSyncReferenceTrack !== undefined && (
                                        <Grid item style={{ width: '100%' }}>
                                            <TextField
                                                select
                                                fullWidth
                                                size="small"
                                                color="primary"
                                                variant="filled"
                                                label={t('subtitleSync.mode')}
                                                value={syncMode}
                                                disabled={isLoading || disabled}
                                                onChange={(e) => setSyncMode(e.target.value as AlignmentMode)}
                                            >
                                                <MenuItem value="auto">{t('subtitleSync.modeAuto')}</MenuItem>
                                                <MenuItem value="constant">{t('subtitleSync.modeConstant')}</MenuItem>
                                            </TextField>
                                        </Grid>
                                    )}
                                    {selectedSyncReferenceTrack?.capturedDuringPlayback && (
                                        <Grid item>
                                            <Alert severity="info">
                                                {t('subtitleSync.capturedDuringPlaybackHint')}
                                            </Alert>
                                        </Grid>
                                    )}
                                </>
                            )}
                            {!hideRememberTrackPreferenceToggle && (
                                <Grid item>
                                    <LabelWithHoverEffect
                                        control={
                                            <Switch
                                                checked={shouldRememberTrackChoices}
                                                onChange={handleRememberTrackChoices}
                                                color="primary"
                                            />
                                        }
                                        label={t('extension.videoDataSync.rememberTrackPreference')}
                                        labelPlacement="start"
                                        style={{
                                            display: 'flex',
                                            marginLeft: 'auto',
                                            marginRight: '-13px',
                                            width: 'fit-content',
                                        }}
                                    />
                                </Grid>
                            )}
                            {showGenericPageOption && (
                                <>
                                    <Grid item>
                                        <LabelWithHoverEffect
                                            control={
                                                <Switch
                                                    checked={genericSubtitleParser !== 'off'}
                                                    disabled={genericSubtitleParser === 'aggressive'}
                                                    onChange={(event) =>
                                                        handleGenericSubtitleParserChange(
                                                            event.target.checked ? 'base' : 'off'
                                                        )
                                                    }
                                                    color="primary"
                                                />
                                            }
                                            label={t('extension.videoDataSync.genericPage')}
                                            labelPlacement="start"
                                            style={{
                                                display: 'flex',
                                                marginLeft: 'auto',
                                                marginRight: '-13px',
                                                width: 'fit-content',
                                            }}
                                        />
                                    </Grid>
                                    {genericSubtitleParser !== 'off' && (
                                        <Grid item>
                                            <LabelWithHoverEffect
                                                control={
                                                    <Switch
                                                        checked={genericSubtitleParser === 'aggressive'}
                                                        onChange={(event) =>
                                                            handleGenericSubtitleParserChange(
                                                                event.target.checked ? 'aggressive' : 'base'
                                                            )
                                                        }
                                                        color="primary"
                                                    />
                                                }
                                                label={t('extension.videoDataSync.aggressiveGenericPage')}
                                                labelPlacement="start"
                                                style={{
                                                    display: 'flex',
                                                    marginLeft: 'auto',
                                                    marginRight: '-13px',
                                                    width: 'fit-content',
                                                }}
                                            />
                                        </Grid>
                                    )}
                                    <Grid item>
                                        <Alert
                                            severity={
                                                genericSubtitleParserChanged || !isGenericPage ? 'info' : 'warning'
                                            }
                                        >
                                            {genericSubtitleParserChanged
                                                ? t('info.refreshForChangesToTakeEffect')
                                                : t(
                                                      isGenericPage
                                                          ? 'extension.videoDataSync.genericPageWarning'
                                                          : 'extension.videoDataSync.genericPageInfo'
                                                  )}
                                        </Alert>
                                    </Grid>
                                </>
                            )}
                        </Grid>
                    </form>
                </DialogContent>
                <DialogActions>
                    <Button disabled={disabled} onClick={() => handleOpenFile()}>
                        {t('action.openFiles')}
                    </Button>
                    <Button disabled={disabled} onClick={() => handleOpenOnline(undefined)}>
                        {t('onlineSubtitleSources.searchOnlineSubtitles')}
                    </Button>
                    <Button
                        action={okActionRef}
                        disabled={(!hideVideoNameTextField && !trimmedName) || disabled || hasDisabledSelection}
                        onClick={handleOkButtonClick}
                    >
                        {t('action.ok')}
                    </Button>
                </DialogActions>
            </Dialog>
            <OnlineSubtitleSourceDialog
                open={onlineDialogOpen}
                onClose={handleOnlineDialogClose}
                onImport={handleImportOnlineFile}
                detectedTitleHint={detectedTitleHint}
                clientId={clientId}
                jimakuApiKey={onlineSubtitleSourceConfig.jimakuApiKey}
                onJimakuApiKeyChange={(jimakuApiKey) =>
                    onOnlineSourceConfigChanged({
                        jimakuApiKey,
                        jimakuRecentWorks: [],
                    })
                }
                jimakuSearchCategory={onlineSubtitleSourceConfig.jimakuSearchCategory}
                onJimakuSearchCategoryChange={(jimakuSearchCategory) =>
                    onOnlineSourceConfigChanged({ jimakuSearchCategory })
                }
                jimakuRecentWorks={onlineSubtitleSourceConfig.jimakuRecentWorks ?? []}
                onJimakuRecentWorksChange={(jimakuRecentWorks) => onOnlineSourceConfigChanged({ jimakuRecentWorks })}
                jimakuEpisodeRegex={onlineSubtitleSourceConfig.jimakuEpisodeRegex ?? ''}
                onJimakuEpisodeRegexChange={(jimakuEpisodeRegex) => onOnlineSourceConfigChanged({ jimakuEpisodeRegex })}
            />
        </>
    );
}
