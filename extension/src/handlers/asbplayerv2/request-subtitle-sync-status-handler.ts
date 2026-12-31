import { asbError } from '@project/common/log';
import type {
    AsbPlayerToVideoCommandV2,
    Command,
    ExtensionToVideoCommand,
    Message,
    RequestSubtitleSyncStatusMessage,
} from '@project/common';
import { requestFromTab, errorReply } from '@project/extension/src/services/messaging';

export default class RequestSubtitleSyncStatusHandler {
    get sender() {
        return 'asbplayerv2';
    }

    get command() {
        return 'request-subtitle-sync-status';
    }

    handle(command: Command<Message>, _sender: Browser.runtime.MessageSender, sendResponse: (response?: any) => void) {
        const { tabId, src } = command as AsbPlayerToVideoCommandV2<RequestSubtitleSyncStatusMessage>;
        const forwarded: ExtensionToVideoCommand<RequestSubtitleSyncStatusMessage> = {
            sender: 'asbplayer-extension-to-video',
            src,
            message: {
                command: 'request-subtitle-sync-status',
            },
        };
        requestFromTab(tabId, forwarded).then(sendResponse, (error) => {
            asbError('video/request', 'Failed to request subtitle sync status from the video tab:', error);
            sendResponse(errorReply(error));
        });
        return true;
    }
}
