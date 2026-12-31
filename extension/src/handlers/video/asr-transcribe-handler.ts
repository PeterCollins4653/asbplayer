import { asbError } from '@project/common/log';
import { isFirefoxBuild } from '@/services/build-flags';
import { ensureOffscreenAudioServiceDocument } from '@/services/offscreen-document';
import { getMoonshineAsrService } from '@/services/moonshine-asr-service';
import type {
    AsrModelStatusResponse,
    AsrPrepareModelMessage,
    AsrTranscribeUtteranceMessage,
    AsrTranscribeUtteranceResponse,
    Command,
    ExtensionToOffscreenDocumentCommand,
    Message,
    VideoToExtensionCommand,
} from '@project/common';
import { errorReply, request } from '@project/extension/src/services/messaging';

export class AsrPrepareModelHandler {
    get sender() {
        return ['asbplayer-video', 'asbplayer-video-tab'];
    }

    get command() {
        return 'asr-prepare-model';
    }

    handle(command: Command<Message>, _sender: Browser.runtime.MessageSender, sendResponse: (response?: any) => void) {
        const {
            message: { language },
        } = command as VideoToExtensionCommand<AsrPrepareModelMessage>;

        if (isFirefoxBuild) {
            const status = getMoonshineAsrService().prepareModel(language);
            sendResponse(status);
            return false;
        }

        ensureOffscreenAudioServiceDocument()
            .then(() => {
                const offscreenCommand: ExtensionToOffscreenDocumentCommand<AsrPrepareModelMessage> = {
                    sender: 'asbplayer-extension-to-offscreen-document',
                    message: {
                        command: 'asr-prepare-model',
                        language,
                    },
                };
                return request<AsrModelStatusResponse>(offscreenCommand, { timeoutMs: 15_000 });
            })
            .then(sendResponse)
            .catch((error) => {
                asbError('subtitle/asr', 'Offscreen ASR model preparation failed:', error);
                sendResponse(errorReply(error));
            });

        return true;
    }
}

export class AsrTranscribeUtteranceHandler {
    get sender() {
        return ['asbplayer-video', 'asbplayer-video-tab'];
    }

    get command() {
        return 'asr-transcribe-utterance';
    }

    handle(command: Command<Message>, _sender: Browser.runtime.MessageSender, sendResponse: (response?: any) => void) {
        const {
            message: { language, pcmInt16Base64 },
        } = command as VideoToExtensionCommand<AsrTranscribeUtteranceMessage>;

        if (isFirefoxBuild) {
            getMoonshineAsrService()
                .transcribeUtterance(language, pcmInt16Base64)
                .then((text) => {
                    const response: AsrTranscribeUtteranceResponse = { text };
                    sendResponse(response);
                })
                .catch((error) => {
                    asbError('subtitle/asr', 'Moonshine ASR transcription failed:', error);
                    sendResponse(errorReply(error));
                });
        } else {
            ensureOffscreenAudioServiceDocument()
                .then(() => {
                    const offscreenCommand: ExtensionToOffscreenDocumentCommand<AsrTranscribeUtteranceMessage> = {
                        sender: 'asbplayer-extension-to-offscreen-document',
                        message: {
                            command: 'asr-transcribe-utterance',
                            language,
                            pcmInt16Base64,
                        },
                    };
                    return request<AsrTranscribeUtteranceResponse>(offscreenCommand, { timeoutMs: 45_000 });
                })
                .then(sendResponse)
                .catch((error) => {
                    asbError('subtitle/asr', 'Offscreen Moonshine ASR transcription failed:', error);
                    sendResponse(errorReply(error));
                });
        }

        return true;
    }
}
