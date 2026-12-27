/* The "Learned" tab: what reviews taught, how often it helped, and a person's say over it. */
(function () {
    'use strict';

    const FILTERS = [['active', 'In use'], ['proposed', 'Waiting'], ['retired', 'Retired']];
    const HINTS = {
        active: 'Nothing is in use yet. Curator adds to this list as jobs are reviewed.',
        proposed: 'Nothing is waiting. A mistake seen only once by an AI review waits here until it turns up again or you put it to use.',
        retired: 'Nothing is retired. What no review and no job needed for 90 days moves here.',
    };
    const view = { filter: 'active', lessons: [], editing: '', message: '', failed: false };

    function el(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined) node.textContent = text;
        return node;
    }

    function button(label, className, onClick) {
        const node = el('button', `btn ${className} lessons-btn`, label);
        node.type = 'button';
        node.addEventListener('click', onClick);
        return node;
    }

    const times = (count, one, many) => `${count} ${count === 1 ? one : many}`;

    function record(lesson) {
        if (!lesson.times_shown) return 'Not told to a job yet';
        const again = lesson.times_came_back ? `made again in ${lesson.times_came_back}` : 'not made again';
        return `Told to ${times(lesson.times_shown, 'job', 'jobs')}, ${again}`;
    }

    async function send(path, body) {
        const res = await fetch(`/api/curator/${path}`, {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
        });
        const answer = await res.json().catch(() => ({}));
        if (!res.ok) {
            const detail = answer.detail || answer.error;
            throw new Error(typeof detail === 'string' ? detail : 'Please check the text: 10 to 300 characters in each field.');
        }
        return answer;
    }

    async function save(container, path, body, done) {
        try {
            const saved = await send(path, body);
            view.lessons = view.lessons.filter((row) => row.id !== saved.id).concat(saved);
            Object.assign(view, { editing: '', message: done, failed: false });
        } catch (err) {
            // Not drawn anew: what was typed stays in the form.
            Object.assign(view, { message: err.message, failed: true });
            const status = container.querySelector('.lessons-status');
            status.textContent = err.message;
            status.classList.add('lessons-failed');
            status.scrollIntoView({ block: 'center' });
            return;
        }
        draw(container);
    }

    function form(container, lesson) {
        const node = el('form', 'curator-card lessons-form');
        const field = (name, label, value, area) => {
            const wrap = el('label', 'lessons-field');
            wrap.append(el('span', '', label));
            const input = el(area ? 'textarea' : 'input', 'lessons-input');
            Object.assign(input, { name, value: value || '', maxLength: area ? 300 : 60, required: area });
            if (area) input.rows = 3;
            wrap.append(input);
            node.append(wrap);
        };
        field('problem', 'The mistake', lesson.problem, true);
        field('advice', 'What to do instead', lesson.advice, true);
        field('project', 'Project (empty means all)', lesson.project, false);
        const row = el('div', 'lessons-actions');
        const ok = el('button', 'btn btn-primary lessons-btn', 'Save');
        ok.type = 'submit';
        row.append(ok, button('Cancel', 'btn-secondary', () => {
            Object.assign(view, { editing: '', message: '', failed: false });
            draw(container);
        }));
        node.append(row);
        node.addEventListener('submit', (event) => {
            event.preventDefault();
            const body = Object.fromEntries(new FormData(node));
            save(container, lesson.id ? `lessons/${lesson.id}` : 'lessons', body, lesson.id ? 'Saved.' : 'Added. The next jobs will be told.');
        });
        return node;
    }

    function card(container, lesson) {
        if (view.editing === lesson.id) return form(container, lesson);
        const node = el('article', 'curator-card lessons-card');
        node.append(el('h3', 'lessons-problem', lesson.problem), el('p', 'lessons-advice', lesson.advice));
        const facts = el('ul', 'lessons-facts');
        facts.append(
            el('li', 'lessons-project', lesson.project || 'All projects'),
            el('li', '', lesson.source === 'person' && lesson.times_seen === 1 ? 'Added by hand' : `Found in ${times(lesson.times_seen, 'review', 'reviews')}`),
            el('li', lesson.times_came_back ? 'lessons-again' : '', record(lesson)),
        );
        if (lesson.rewritten_at) facts.append(el('li', '', 'Reworded, because it was not clear enough'));
        node.append(facts);
        const row = el('div', 'lessons-actions');
        const move = (state, label, done) => button(label, 'btn-secondary', () => save(container, `lessons/${lesson.id}`, { state }, done));
        row.append(lesson.state === 'active' ? move('retired', 'Retire', 'Retired. Jobs are no longer told.') : move('active', 'Put to use', 'In use. The next jobs will be told.'));
        if (lesson.state === 'proposed') row.append(move('retired', 'Retire', 'Retired.'));
        row.append(button('Edit', 'btn-secondary', () => {
            Object.assign(view, { editing: lesson.id, message: '', failed: false });
            draw(container);
        }));
        node.append(row);
        return node;
    }

    function draw(container) {
        const page = el('section', 'lessons');
        const head = el('div', 'lessons-head');
        const words = el('div');
        words.append(el('h2', 'lessons-title', 'What Curator has learned'),
            el('p', 'lessons-intro', 'Mistakes found in reviews. Each job is told the ones that fit it, and its reviewer checks them.'));
        head.append(words, button('Add one', 'btn-primary', () => {
            Object.assign(view, { editing: 'new', message: '', failed: false });
            draw(container);
            container.querySelector('textarea').focus();
        }));
        const tabs = el('div', 'curator-subtabs');
        tabs.setAttribute('role', 'group');
        tabs.setAttribute('aria-label', 'Which to show');
        FILTERS.forEach(([id, label]) => {
            const tab = el('button', `curator-subtab${view.filter === id ? ' active' : ''}`, `${label} (${view.lessons.filter((row) => row.state === id).length})`);
            tab.type = 'button';
            tab.setAttribute('aria-pressed', String(view.filter === id));
            tab.addEventListener('click', () => {
                Object.assign(view, { filter: id, editing: '', message: '', failed: false });
                draw(container);
            });
            tabs.append(tab);
        });
        const status = el('p', `lessons-status${view.failed ? ' lessons-failed' : ''}`, view.message);
        status.setAttribute('role', 'status');
        page.append(head, tabs, status);
        if (view.editing === 'new') page.append(form(container, {}));
        const shown = view.lessons.filter((row) => row.state === view.filter);
        const list = el('div', 'lessons-list');
        shown.forEach((lesson) => list.append(card(container, lesson)));
        page.append(shown.length ? list : el('div', 'curator-card lessons-empty', HINTS[view.filter]));
        container.replaceChildren(page);
    }

    async function load(container) {
        if (!container || view.editing) return;
        if (!container.childElementCount) container.replaceChildren(el('div', 'curator-card lessons-empty', 'Loading'));
        try {
            const res = await fetch('/api/curator/lessons');
            const body = await res.json();
            if (!res.ok) throw new Error(body.error || 'Curator did not answer');
            view.lessons = body.lessons || [];
            draw(container);
        } catch (err) {
            const box = el('div', 'curator-card lessons-empty', `This list could not be loaded: ${err.message}`);
            box.append(button('Try again', 'btn-primary', () => load(container)));
            container.replaceChildren(box);
        }
    }

    window.CuratorLessons = { load };
}());
