import { asbError } from '@project/common/log';
import type {
    AsbPlayerToVideoCommandV2,
    Command,
    ExtensionToVideoCommand,
    FetchDetectedSubtitleTrackCuesMessage,
    Message,
} from '@project/common';
import { requestFromTab, errorReply } from '@project/extension/src/services/messaging';

export default class FetchDetectedSubtitleTrackCuesHandler {
    get sender() {
        return 'asbplayerv2';
    }

    get command() {
        return 'fetch-detected-subtitle-track-cues';
    }

    handle(command: Command<Message>, _sender: Browser.runtime.MessageSender, sendResponse: (response?: any) => void) {
        const { tabId, src, message } = command as AsbPlayerToVideoCommandV2<FetchDetectedSubtitleTrackCuesMessage>;
        const forwarded: ExtensionToVideoCommand<FetchDetectedSubtitleTrackCuesMessage> = {
            sender: 'asbplayer-extension-to-video',
            src,
            message,
        };
        requestFromTab(tabId, forwarded).then(sendResponse, (error) => {
            asbError('video/request', 'Failed to fetch detected subtitle track cues from the video tab:', error);
            sendResponse(errorReply(error));
        });
        return true;
    }
}
