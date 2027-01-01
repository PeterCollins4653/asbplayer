import { asbError } from '@project/common/log';
import { getSileroVadService } from '@/services/silero-vad-service';
import type {
    Command,
    Message,
    VadDisposeSessionMessage,
    VadInferPcmMessage,
    VadInferPcmResponse,
    VideoToExtensionCommand,
} from '@project/common';
import { errorReply } from '@project/extension/src/services/messaging';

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

        getSileroVadService()
            .inferPcm(sessionId, pcmInt16Base64, reset)
            .then((probabilities) => {
                const response: VadInferPcmResponse = { probabilities };
                sendResponse(response);
            })
            .catch((error) => {
                asbError('subtitle/audio-sync', 'Silero VAD v6.3 inference failed:', error);
                sendResponse(errorReply(error));
            });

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

        getSileroVadService().disposeSession(sessionId);
        return false;
    }
}
