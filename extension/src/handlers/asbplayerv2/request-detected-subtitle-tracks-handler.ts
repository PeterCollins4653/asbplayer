import { asbError } from '@project/common/log';
import type {
    AsbPlayerToVideoCommandV2,
    Command,
    ExtensionToVideoCommand,
    Message,
    RequestDetectedSubtitleTracksMessage,
} from '@project/common';
import { requestFromTab, errorReply } from '@project/extension/src/services/messaging';

export default class RequestDetectedSubtitleTracksHandler {
    get sender() {
        return 'asbplayerv2';
    }

    get command() {
        return 'request-detected-subtitle-tracks';
    }

    handle(command: Command<Message>, _sender: Browser.runtime.MessageSender, sendResponse: (response?: any) => void) {
        const { tabId, src } = command as AsbPlayerToVideoCommandV2<RequestDetectedSubtitleTracksMessage>;
        const forwarded: ExtensionToVideoCommand<RequestDetectedSubtitleTracksMessage> = {
            sender: 'asbplayer-extension-to-video',
            src,
            message: {
                command: 'request-detected-subtitle-tracks',
            },
        };
        requestFromTab(tabId, forwarded).then(sendResponse, (error) => {
            asbError('video/request', 'Failed to request detected subtitle tracks from the video tab:', error);
            sendResponse(errorReply(error));
        });
        return true;
    }
}
