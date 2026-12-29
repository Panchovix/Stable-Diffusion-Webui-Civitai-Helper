const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const test = require('node:test');

test('duplicate removal sends only live sibling paths and preserves fallback', async () => {
    const code = fs.readFileSync(require.resolve('../javascript/civitai_helper.js'), 'utf8');
    const sent = [];
    const ctx = {
        stopEvent() {},
        confirm: () => true,
        gradioApp: () => ({ getElementById: () => ({ click() {} }) }),
        send_ch_py_msg(msg) { sent.push(JSON.parse(JSON.stringify(msg))); return "req-" + sent.length; },
        get_new_ch_py_msg: async () => 'Done',
        extract_ch_py_status: reply => reply,
        refresh_cards_list() {},
    };
    ctx.window = ctx;
    vm.runInNewContext(code.slice(code.indexOf('window.remove_dup_card ='),
        code.indexOf('window.rename_card =')), ctx);

    const paths = ['/root/a.pt', '/root/b.pt', String.raw`C:\other\O'Brien & "x".pt`];
    let removed = false;
    const cards = {
        children: paths.map(path => ({ dataset: { path } })),
        querySelectorAll(selector) {
            assert.equal(selector, '.card[data-path]');
            return this.children;
        },
        removeChild(column) { this.children.splice(this.children.indexOf(column), 1); },
        parentElement: { remove() { removed = true; } },
    };
    const click = path => {
        const column = cards.children.find(c => c.dataset.path === path);
        if (column) {
            column.parentElement = cards;
            column.closest = selector => selector === '.duplicate_model' ? cards : null;
        }
        const event = { currentTarget: { parentElement: column }, stopPropagation() {}, preventDefault() {} };
        return ctx.remove_dup_card(event, 'lora', 'term', path, '/root');
    };
    await click(paths[0]);
    assert.deepEqual(sent[0].duplicate_peer_paths, paths.slice(1));
    assert.equal(removed, false);
    await click(paths[1]);
    assert.deepEqual(sent[1].duplicate_peer_paths, [paths[2]]);
    assert.equal(removed, true);
    await click('/missing.pt');
    assert.equal(sent[2].duplicate_delete, true);
    assert.ok(!('duplicate_peer_paths' in sent[2]));
    await ctx.remove_card({}, 'lora', 'term', '/normal.pt', { duplicate_peer_paths: paths });
    assert.ok(!('duplicate_peer_paths' in sent[3]));
});
