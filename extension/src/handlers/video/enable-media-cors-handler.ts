import { isFirefoxBuild } from '@/services/build-flags';
import type {
    Command,
    EnableMediaCorsMessage,
    EnableMediaCorsResponse,
    Message,
    VideoToExtensionCommand,
} from '@project/common';

const activeCorsTabs = new Map<number, string>();
let listenerAttached = false;
let cleanupAttached = false;

const onHeadersReceived = (
    details: Browser.webRequest.OnHeadersReceivedDetails
): Browser.webRequest.BlockingResponse | undefined => {
    if (details.tabId < 0) return undefined;
    const pageOrigin = activeCorsTabs.get(details.tabId);
    if (!pageOrigin) return undefined;

    const responseHeaders = (details.responseHeaders ?? []).filter((h) => {
        const lower = h.name.toLowerCase();
        return (
            lower !== 'access-control-allow-origin' &&
            lower !== 'access-control-allow-credentials' &&
            lower !== 'access-control-expose-headers'
        );
    });

    responseHeaders.push(
        { name: 'Access-Control-Allow-Origin', value: '*' },
        { name: 'Access-Control-Expose-Headers', value: 'Content-Range, Content-Length, Accept-Ranges' }
    );

    return { responseHeaders };
};

function ensureWebRequestListener(): boolean {
    if (!isFirefoxBuild || !browser.webRequest?.onHeadersReceived) {
        return false;
    }

    if (!listenerAttached) {
        browser.webRequest.onHeadersReceived.addListener(
            onHeadersReceived,
            { urls: ['<all_urls>'], types: ['media'] },
            ['blocking', 'responseHeaders']
        );
        listenerAttached = true;
    }

    if (!cleanupAttached) {
        browser.tabs.onRemoved.addListener((tabId) => {
            if (activeCorsTabs.delete(tabId) && activeCorsTabs.size === 0 && listenerAttached) {
                browser.webRequest.onHeadersReceived.removeListener(onHeadersReceived);
                listenerAttached = false;
            }
        });
        cleanupAttached = true;
    }

    return true;
}

export default class EnableMediaCorsHandler {
    get sender() {
        return ['asbplayer-video', 'asbplayer-video-tab'];
    }

    get command() {
        return 'enable-media-cors';
    }

    handle(command: Command<Message>, sender: Browser.runtime.MessageSender, sendResponse: (response?: any) => void) {
        const tabId = sender.tab?.id;
        const {
            message: { pageOrigin },
        } = command as VideoToExtensionCommand<EnableMediaCorsMessage>;

        if (tabId === undefined || !isFirefoxBuild) {
            const response: EnableMediaCorsResponse = { enabled: false };
            sendResponse(response);
            return false;
        }

        const attached = ensureWebRequestListener();
        if (attached) {
            activeCorsTabs.set(tabId, pageOrigin || '*');
        }

        const response: EnableMediaCorsResponse = { enabled: attached };
        sendResponse(response);
        return false;
    }
}
