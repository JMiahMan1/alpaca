/* Add-ons (LoRAs) in the Image Studio: one choice, shown in every picture panel.
   The list, and whether an add-on fits the chosen model, come from the proxy. */
(() => {
    const boxes = () => document.querySelectorAll('.sd-lora-box');
    const model = () => document.getElementById('sd-model-select')?.value || '';
    const chosen = new Map();
    let all = [];
    let most = 0;
    let trouble = '';

    const el = (tag, className, text) => {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text) node.textContent = text;
        return node;
    };
    const usable = () => all.filter(lora => lora.fits !== false);
    const isOn = lora => (chosen.has(lora.name) ? chosen.get(lora.name) !== 0 : lora.always_on);
    const strengthOf = lora => chosen.get(lora.name) || lora.strength;

    function row(lora) {
        const line = el('div', 'sd-lora-row');
        const pick = el('label', 'sd-lora-pick');
        const tick = el('input');
        tick.type = 'checkbox';
        tick.checked = isOn(lora);
        tick.addEventListener('change', () => {
            if (tick.checked && usable().filter(isOn).length >= most) {
                tick.checked = false;
                say(`At most ${most} add-ons work together.`);
                return;
            }
            if (tick.checked) chosen.set(lora.name, lora.strength);
            else if (lora.always_on) chosen.set(lora.name, 0);
            else chosen.delete(lora.name);
            draw();
        });
        const words = el('span');
        words.append(el('strong', '', lora.label));
        if (lora.about) words.append(el('span', 'sd-lora-about', lora.about));
        pick.append(tick, words);
        line.append(pick);
        if (isOn(lora)) {
            const power = el('label', 'sd-lora-power');
            const slide = el('input');
            const shown = el('output', '', Number(strengthOf(lora)).toFixed(2));
            Object.assign(slide, { type: 'range', min: '0.05', max: '1.5', step: '0.05', value: strengthOf(lora) });
            slide.setAttribute('aria-label', `How strong: ${lora.label}`);
            slide.addEventListener('input', () => {
                chosen.set(lora.name, parseFloat(slide.value));
                shown.textContent = Number(slide.value).toFixed(2);
            });
            slide.addEventListener('change', draw);
            power.append(el('span', '', 'How strong'), slide, shown);
            line.append(power);
        }
        return line;
    }

    function say(text) {
        document.querySelectorAll('.sd-lora-note').forEach(note => { note.textContent = text; });
    }

    function adder() {
        const box = el('details', 'sd-lora-add');
        box.append(el('summary', '', 'Add one from Hugging Face'));
        const form = el('form');
        const fields = [
            ['link', 'Link to the .safetensors file', 'https://huggingface.co/...', true],
            ['label', 'Name people see', 'Film look', false],
            ['about', 'What it is for', 'Soft colours like old film', false],
            ['models', 'Made for (part of the model name)', 'qwen-image-edit', false],
            ['words', 'Words the prompt must begin with', '', false],
            ['steps', 'Steps it needs', '', false],
        ];
        for (const [name, label, hint, needed] of fields) {
            const line = el('label', '', label);
            const input = el('input', 'form-control');
            Object.assign(input, { name, placeholder: hint, required: needed, type: name === 'steps' ? 'number' : 'text' });
            line.append(input);
            form.append(line);
        }
        const send = el('button', 'btn btn-secondary btn-auto', 'Download');
        const status = el('div', 'sd-lora-status');
        status.setAttribute('role', 'status');
        form.append(send, status);
        form.addEventListener('submit', async event => {
            event.preventDefault();
            const body = Object.fromEntries([...new FormData(form)].filter(([, value]) => String(value).trim()));
            send.disabled = true;
            status.textContent = 'Downloading. Large files take some minutes.';
            try {
                const res = await fetch('/api/sd/loras', {
                    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
                });
                const data = await res.json();
                if (!res.ok) throw new Error(data.detail || data.error || 'The download did not work.');
                await refresh();
                say(`${body.label || data.name} is ready to use.`);
            } catch (e) {
                status.textContent = e.message;
            } finally {
                send.disabled = false;
            }
        });
        box.append(form);
        return box;
    }

    function draw() {
        const fit = usable();
        const on = fit.filter(isOn);
        boxes().forEach(box => {
            const wasOpen = box.querySelector('details')?.open || false;
            const adding = box.querySelector('.sd-lora-add');
            const outer = el('details', 'sd-lora');
            outer.open = wasOpen;
            const head = el('summary');
            head.append(el('strong', '', 'Add-ons (LoRA)'), el('span', 'sd-lora-count', on.length ? on.map(l => l.label).join(', ') : 'None chosen'));
            outer.append(head);
            if (trouble) outer.append(el('p', 'sd-lora-about', trouble));
            else if (!fit.length) outer.append(el('p', 'sd-lora-about', 'No installed add-on was made for this model.'));
            fit.forEach(lora => outer.append(row(lora)));
            const note = el('div', 'sd-lora-note');
            note.setAttribute('role', 'status');
            outer.append(note, adding || adder());
            box.replaceChildren(outer);
        });
    }

    async function refresh() {
        const asked = model();
        try {
            const res = await fetch(`/api/sd/loras?model=${encodeURIComponent(asked)}`);
            const data = await res.json();
            if (!res.ok) throw new Error(data.error || data.detail || 'no answer');
            if (asked !== model()) return;
            all = data.loras || [];
            most = data.most_at_once || 1;
            trouble = '';
        } catch (e) {
            all = [];
            trouble = `The add-ons could not be read (${e.message}).`;
        }
        draw();
    }

    // What a request needs: only add-ons that fit the model that is chosen now.
    function fields() {
        const list = usable().filter(lora => chosen.has(lora.name))
            .map(lora => ({ name: lora.name, strength: chosen.get(lora.name) }));
        return list.length ? { lora: JSON.stringify(list) } : {};
    }

    window.sdLoras = { refresh, fields };
    document.getElementById('sd-model-select')?.addEventListener('change', refresh);
})();
