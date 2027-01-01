import { asbError } from '@project/common/log';
import { isFirefoxBuild } from '@/services/build-flags';
import { ensureOffscreenAudioServiceDocument } from '@/services/offscreen-document';
import type {
    AudioSyncTabPcmBatchMessage,
    Command,
    ExtensionToOffscreenDocumentCommand,
    ExtensionToVideoCommand,
    Message,
    OffscreenDocumentToExtensionCommand,
    StartAudioSyncTabCaptureMessage,
    StartAudioSyncTabCaptureResponse,
    StopAudioSyncTabCaptureMessage,
    VideoToExtensionCommand,
} from '@project/common';
import { request, send, sendToTab } from '@project/extension/src/services/messaging';

interface TabCaptureSessionTarget {
    readonly tabId: number;
    readonly src: string;
}

export class AudioSyncTabCaptureRegistry {
    private readonly _sessions = new Map<string, TabCaptureSessionTarget>();

    register(sessionId: string, tabId: number, src: string): void {
        this._sessions.set(sessionId, { tabId, src });
    }

    get(sessionId: string): TabCaptureSessionTarget | undefined {
        return this._sessions.get(sessionId);
    }

    delete(sessionId: string): void {
        this._sessions.delete(sessionId);
    }
}

function getTabCaptureStreamId(tabId: number): Promise<string> {
    return new Promise((resolve, reject) => {
        browser.tabCapture.getMediaStreamId({ targetTabId: tabId }, (streamId) => {
            const error = browser.runtime.lastError;
            if (error || !streamId) {
                reject(new Error(error?.message ?? 'Failed to obtain tab capture stream ID'));
                return;
            }
            resolve(streamId);
        });
    });
}

export class StartAudioSyncTabCaptureHandler {
    private readonly _registry: AudioSyncTabCaptureRegistry;

    constructor(registry: AudioSyncTabCaptureRegistry) {
        this._registry = registry;
    }

    get sender() {
        return ['asbplayer-video', 'asbplayer-video-tab'];
    }

    get command() {
        return 'start-audio-sync-tab-capture';
    }

    handle(command: Command<Message>, sender: Browser.runtime.MessageSender, sendResponse: (response?: any) => void) {
        const tabId = sender.tab?.id;
        const videoCommand = command as VideoToExtensionCommand<StartAudioSyncTabCaptureMessage>;
        const { sessionId } = videoCommand.message;

        if (isFirefoxBuild || tabId === undefined || !browser.tabCapture?.getMediaStreamId) {
            const response: StartAudioSyncTabCaptureResponse = {
                started: false,
                error: 'tabCapture unavailable',
            };
            sendResponse(response);
            return false;
        }

        getTabCaptureStreamId(tabId)
            .then(async (streamId) => {
                await ensureOffscreenAudioServiceDocument();
                this._registry.register(sessionId, tabId, videoCommand.src);
                const offscreenCommand: ExtensionToOffscreenDocumentCommand<StartAudioSyncTabCaptureMessage> = {
                    sender: 'asbplayer-extension-to-offscreen-document',
                    message: {
                        command: 'start-audio-sync-tab-capture',
                        sessionId,
                        streamId,
                    },
                };
                const res = await request<StartAudioSyncTabCaptureResponse>(offscreenCommand, { timeoutMs: 15_000 });
                if (!res.started) {
                    this._registry.delete(sessionId);
                }
                sendResponse(res);
            })
            .catch((error) => {
                this._registry.delete(sessionId);
                asbError('subtitle/audio-sync', 'Failed to start tabCapture fallback:', error);
                const response: StartAudioSyncTabCaptureResponse = {
                    started: false,
                    error: error instanceof Error ? error.message : String(error),
                };
                sendResponse(response);
            });

        return true;
    }
}

export class StopAudioSyncTabCaptureHandler {
    private readonly _registry: AudioSyncTabCaptureRegistry;

    constructor(registry: AudioSyncTabCaptureRegistry) {
        this._registry = registry;
    }

    get sender() {
        return ['asbplayer-video', 'asbplayer-video-tab'];
    }

    get command() {
        return 'stop-audio-sync-tab-capture';
    }

    handle(command: Command<Message>) {
        const {
            message: { sessionId },
        } = command as VideoToExtensionCommand<StopAudioSyncTabCaptureMessage>;
        this._registry.delete(sessionId);

        if (!isFirefoxBuild) {
            void browser.runtime
                .getContexts({
                    contextTypes: [browser.runtime.ContextType.OFFSCREEN_DOCUMENT],
                })
                .then((contexts) => {
                    if (contexts.length === 0) return;
                    const offscreenCommand: ExtensionToOffscreenDocumentCommand<StopAudioSyncTabCaptureMessage> = {
                        sender: 'asbplayer-extension-to-offscreen-document',
                        message: {
                            command: 'stop-audio-sync-tab-capture',
                            sessionId,
                        },
                    };
                    send(offscreenCommand);
                })
                .catch(() => undefined);
        }

        return false;
    }
}

export class AudioSyncTabPcmBatchHandler {
    private readonly _registry: AudioSyncTabCaptureRegistry;

    constructor(registry: AudioSyncTabCaptureRegistry) {
        this._registry = registry;
    }

    get sender() {
        return 'asbplayer-offscreen-document';
    }

    get command() {
        return 'audio-sync-tab-pcm-batch';
    }

    handle(command: Command<Message>) {
        const offscreenCmd = command as OffscreenDocumentToExtensionCommand<AudioSyncTabPcmBatchMessage>;
        const target = this._registry.get(offscreenCmd.message.sessionId);
        if (!target) return false;

        const videoCommand: ExtensionToVideoCommand<AudioSyncTabPcmBatchMessage> = {
            sender: 'asbplayer-extension-to-video',
            message: offscreenCmd.message,
            src: target.src,
        };
        sendToTab(target.tabId, videoCommand);
        return false;
    }
}
