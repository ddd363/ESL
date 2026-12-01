(() => {
    'use strict';

    const chatPath = /^\/c\/([\da-f]{8}-(?:[\da-f]{4}-){3}[\da-f]{12})\/?$/i;
    const bucketHeading = /^\[Lesson transcript (\d+:\d{2}\.\d{3})–(\d+:\d{2}\.\d{3})\]$/;
    const turnHeading = /^\[(\d+:\d{2}\.\d{3})–(\d+:\d{2}\.\d{3})\] (Teacher|Student):\s*(.*)$/s;
    const namespace = Uint8Array.of(0x6b, 0xa7, 0xb8, 0x11, 0x9d, 0xad, 0x11, 0xd1,
        0x80, 0xb4, 0x00, 0xc0, 0x4f, 0xd4, 0x30, 0xc8);
    const encoder = new TextEncoder();
    const displayTime = (stamp) => stamp.split('.')[0];
    let view;
    let scheduled = false;

    function milliseconds(stamp) {
        const [minute, second, fraction] = stamp.split(/[:.]/).map(Number);
        return minute * 60000 + second * 1000 + fraction;
    }

    // Use the bridge's UUIDv5 rule to distinguish injected buckets from lookalike questions.
    async function transcriptId(chatId, bucket) {
        const name = encoder.encode(`esl-option3:${chatId}:transcript:${bucket}`);
        const input = new Uint8Array(namespace.length + name.length);
        input.set(namespace);
        input.set(name, namespace.length);
        const uuid = new Uint8Array(await crypto.subtle.digest('SHA-1', input)).slice(0, 16);
        uuid[6] = (uuid[6] & 0x0f) | 0x50;
        uuid[8] = (uuid[8] & 0x3f) | 0x80;
        const hex = Array.from(uuid, (byte) => byte.toString(16).padStart(2, '0')).join('');
        return `message-${hex.replace(/^(........)(....)(....)(....)/, '$1-$2-$3-$4-')}`;
    }

    async function readBucket(message, row, activeView) {
        const content = message.querySelector('.markdown-prose');
        const paragraphs = content
            ? [...content.querySelectorAll('p')].map((paragraph) => paragraph.textContent.trim())
            : message.querySelector('.whitespace-pre-wrap')?.textContent.trim().split(/\n\s*\n/) ?? [];
        const heading = bucketHeading.exec(paragraphs[0] ?? '');
        if (!heading) return null;

        const [, start, end] = heading;
        const from = milliseconds(start);
        const width = milliseconds(end) - from;
        if (width <= 0 || from % width !== 0) return null;
        const bucket = from / width;
        if (!activeView.ids.has(bucket)) activeView.ids.set(bucket, transcriptId(activeView.chatId, bucket));
        if (message.id !== await activeView.ids.get(bucket)) return null;

        return { id: message.id, row, start, end, paragraphs: paragraphs.slice(1) };
    }

    function renderBucket(segment, bucket) {
        const text = bucket.paragraphs.join('\n\n');
        if (segment.transcriptText === text) return false;
        segment.transcriptText = text;
        const lines = bucket.paragraphs.map((paragraph) => {
            const line = document.createElement('p');
            const turn = turnHeading.exec(paragraph);
            if (!turn) {
                line.className = 'esl-transcript-note';
                line.textContent = paragraph;
                return line;
            }
            const [, start, end, speaker, words] = turn;
            line.className = 'esl-transcript-turn';
            line.dataset.speaker = speaker.toLowerCase();
            const time = document.createElement('time');
            time.textContent = displayTime(start);
            time.title = `${start}–${end}`;
            const speech = document.createElement('span');
            const label = document.createElement('span');
            label.className = 'esl-transcript-speaker';
            label.textContent = `${speaker} `;
            speech.append(label, document.createTextNode(words));
            line.append(time, speech);
            return line;
        });
        segment.replaceChildren(...lines);
        return true;
    }

    function createBlock() {
        const element = document.createElement('details');
        element.className = 'esl-transcript-block';
        element.setAttribute('aria-label', 'Lesson transcript');
        const summary = document.createElement('summary');
        const content = document.createElement('div');
        element.append(summary, content);
        return { element, summary, content, segments: new Map() };
    }

    function updateBlock(block, buckets, current) {
        const { element, summary, content, segments } = block;
        const title = `Transcript ${displayTime(buckets[0].start)}–${displayTime(buckets.at(-1).end)}`;
        if (summary.textContent !== title) summary.textContent = title;
        const wasCurrent = element.hasAttribute('data-current');
        let changed = wasCurrent !== current;
        if (current || wasCurrent) element.open = current;
        element.toggleAttribute('data-current', current);

        const remaining = new Set(segments.keys());
        let next = content.firstElementChild;
        for (const bucket of buckets) {
            let segment = segments.get(bucket.id);
            if (!segment) {
                segment = document.createElement('div');
                segments.set(bucket.id, segment);
            }
            changed = renderBucket(segment, bucket) || changed;
            if (segment !== next) {
                content.insertBefore(segment, next);
                changed = true;
            }
            next = segment.nextElementSibling;
            remaining.delete(bucket.id);
        }
        for (const id of remaining) {
            segments.get(id).remove();
            segments.delete(id);
            changed = true;
        }
        if (element.parentElement !== buckets[0].row) {
            buckets[0].row.append(element);
            changed = true;
        }
        return changed;
    }

    function keepAtBottom(activeView) {
        requestAnimationFrame(() => {
            if (activeView === view && activeView.following) {
                activeView.container.scrollTop = activeView.container.scrollHeight;
            }
        });
    }

    function openView(chatId, container) {
        const activeView = {
            chatId, container, ids: new Map(), blocks: new Map(), rows: new Set(),
            following: true, top: container.scrollTop, listener: new AbortController(), render: 0,
        };
        const nearBottom = () => container.scrollHeight - container.clientHeight - container.scrollTop <= 32;
        activeView.following = nearBottom();
        container.addEventListener('scroll', () => {
            const top = container.scrollTop;
            if (nearBottom()) activeView.following = true;
            else if (top < activeView.top) activeView.following = false;
            activeView.top = top;
        }, { signal: activeView.listener.signal, passive: true });
        container.addEventListener('wheel', (event) => {
            if (event.deltaY < 0 && container.scrollTop > 0) activeView.following = false;
        }, { signal: activeView.listener.signal, passive: true });
        return activeView;
    }

    function clearView(activeView) {
        if (!activeView) return;
        activeView.listener.abort();
        for (const row of activeView.rows) row.classList.remove('esl-transcript-anchor', 'esl-transcript-hidden');
        for (const block of activeView.blocks.values()) block.element.remove();
    }

    async function refresh() {
        const chatId = chatPath.exec(location.pathname)?.[1];
        const container = document.getElementById('messages-container');
        if (view && (view.chatId !== chatId || view.container !== container)) {
            clearView(view);
            view = undefined;
        }
        if (!chatId || !container || !crypto.subtle) return;
        view ??= openView(chatId, container);
        const activeView = view;
        const render = ++activeView.render;
        const items = [...container.querySelectorAll('[role="log"] > ul > .message-listitem')];
        const buckets = await Promise.all(items.map((row) => {
            const message = row.querySelector('.user-message[id^="message-"]');
            return message ? readBucket(message, row, activeView) : null;
        }));
        if (activeView !== view || render !== activeView.render || !container.isConnected ||
            chatId !== chatPath.exec(location.pathname)?.[1]) return;

        const runs = [];
        buckets.forEach((bucket, index) => {
            if (!bucket) return;
            if (!buckets[index - 1]) runs.push([]);
            runs.at(-1).push(bucket);
        });
        const tail = buckets.at(-1);
        const previousBlocks = activeView.blocks;
        const previousBySegment = new Map();
        for (const block of previousBlocks.values()) {
            for (const id of block.segments.keys()) previousBySegment.set(id, block);
        }
        const nextBlocks = new Map();
        const nextRows = new Set();
        const retained = new Set();
        let changed = false;
        for (const run of runs) {
            const first = run[0];
            const existing = run.map((bucket) => previousBySegment.get(bucket.id))
                .find((block) => block && !retained.has(block));
            const block = existing ?? createBlock();
            changed = updateBlock(block, run, run.at(-1) === tail) || changed;
            retained.add(block);
            nextBlocks.set(first.id, block);
            for (const bucket of run) {
                bucket.row.classList.toggle('esl-transcript-anchor', bucket === first);
                bucket.row.classList.toggle('esl-transcript-hidden', bucket !== first);
                nextRows.add(bucket.row);
            }
        }
        for (const row of activeView.rows) {
            if (!nextRows.has(row)) row.classList.remove('esl-transcript-anchor', 'esl-transcript-hidden');
        }
        for (const block of previousBlocks.values()) {
            if (!retained.has(block)) block.element.remove();
        }
        activeView.blocks = nextBlocks;
        activeView.rows = nextRows;
        if (changed && activeView.following) keepAtBottom(activeView);
    }

    function schedule() {
        if (scheduled) return;
        scheduled = true;
        requestAnimationFrame(async () => {
            scheduled = false;
            try {
                await refresh();
            } catch (error) {
                clearView(view);
                view = undefined;
                console.warn('ESL transcript view could not format this chat.', error);
            }
        });
    }

    new MutationObserver((changes) => {
        if (!view?.container.isConnected || view.chatId !== chatPath.exec(location.pathname)?.[1]) {
            if (view || chatPath.test(location.pathname)) schedule();
            return;
        }
        const nativeChange = changes.some(({ target, addedNodes, removedNodes }) => {
            const element = target instanceof Element ? target : target.parentElement;
            if (!view.container.contains(element) || element.closest('.esl-transcript-block')) return false;
            const nodes = [...addedNodes, ...removedNodes];
            return !nodes.length || nodes.some((node) => !(node instanceof Element && node.matches('.esl-transcript-block')));
        });
        if (nativeChange) schedule();
    }).observe(document.body, { subtree: true, childList: true, characterData: true });
    window.addEventListener('popstate', schedule);
    schedule();
})();
