import { asbError } from '@project/common/log';
import { isFirefoxBuild } from '@/services/build-flags';
import { ensureOffscreenAudioServiceDocument } from '@/services/offscreen-document';
import { getSileroVadService } from '@/services/silero-vad-service';
import type {
    Command,
    ExtensionToOffscreenDocumentCommand,
    Message,
    VadDisposeSessionMessage,
    VadInferPcmMessage,
    VadInferPcmResponse,
    VideoToExtensionCommand,
} from '@project/common';
import { errorReply, request, send } from '@project/extension/src/services/messaging';

export class VadInferPcmHandler {
    get sender() {
        return ['asbplayer-video', 'asbplayer-video-tab'];
    }

    get command() {
        return 'vad-infer-pcm';
    }

    handle(command: Command<Message>, _sender: Browser.runtime.MessageSender, sendResponse: (response?: any) => void) {
        const {
            message: { sessionId, pcmInt16Base64, reset },
        } = command as VideoToExtensionCommand<VadInferPcmMessage>;

        if (isFirefoxBuild) {
            getSileroVadService()
                .inferPcm(sessionId, pcmInt16Base64, reset)
                .then((probabilities) => {
                    const response: VadInferPcmResponse = { probabilities };
                    sendResponse(response);
                })
                .catch((error) => {
                    asbError('subtitle/audio-sync', 'Silero VAD inference failed:', error);
                    sendResponse(errorReply(error));
                });
        } else {
            ensureOffscreenAudioServiceDocument()
                .then(() => {
                    const offscreenCommand: ExtensionToOffscreenDocumentCommand<VadInferPcmMessage> = {
                        sender: 'asbplayer-extension-to-offscreen-document',
                        message: {
                            command: 'vad-infer-pcm',
                            sessionId,
                            pcmInt16Base64,
                            reset,
                        },
                    };
                    return request<VadInferPcmResponse>(offscreenCommand, { timeoutMs: 30_000 });
                })
                .then(sendResponse)
                .catch((error) => {
                    asbError('subtitle/audio-sync', 'Offscreen Silero VAD inference failed:', error);
                    sendResponse(errorReply(error));
                });
        }

        return true;
    }
}

export class VadDisposeSessionHandler {
    get sender() {
        return ['asbplayer-video', 'asbplayer-video-tab'];
    }

    get command() {
        return 'vad-dispose-session';
    }

    handle(command: Command<Message>) {
        const {
            message: { sessionId },
        } = command as VideoToExtensionCommand<VadDisposeSessionMessage>;

        if (isFirefoxBuild) {
            getSileroVadService().disposeSession(sessionId);
        } else {
            void browser.runtime
                .getContexts({
                    contextTypes: [browser.runtime.ContextType.OFFSCREEN_DOCUMENT],
                })
                .then((contexts) => {
                    if (contexts.length === 0) return;
                    const offscreenCommand: ExtensionToOffscreenDocumentCommand<VadDisposeSessionMessage> = {
                        sender: 'asbplayer-extension-to-offscreen-document',
                        message: {
                            command: 'vad-dispose-session',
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
