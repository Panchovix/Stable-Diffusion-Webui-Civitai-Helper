/* eslint-env node */
"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

class Element {
    constructor() {
        this.dataset = {};
        this.style = {};
        this.children = [];
        this.classList = {add() {}};
    }
    get childElementCount() { return this.children.length; }
    appendChild(child) { this.children.push(child); child.parent = this; }
    remove() { this.parent.children = this.parent.children.filter(child => child !== this); }
    cloneNode(deep) {
        const clone = new Element();
        clone.dataset = {...this.dataset};
        clone.className = this.className;
        if (deep) for (const child of this.children) clone.appendChild(child.cloneNode(true));
        return clone;
    }
    addEventListener(name, fn) { this[name] = fn; }
    querySelector(selector) { return this.children.find(child => "." + child.className === selector); }
    closest() { return this; }
}

const cards = [];
const messages = [];
const input = new Element();
const root = {
    querySelectorAll: () => cards,
    querySelector: selector => selector.includes("#ch_js_msg_txtbox input") ? input : null,
    getElementById: id => id === "ch_js_add_trigger_words_btn"
        ? {click() { messages.push(JSON.parse(input.value)); }} : null,
};
const ctx = {
    console: {log() {}}, document: {createElement: () => new Element()},
    opts: {ch_hide_buttons: [], ch_always_display: false},
    onElementMounted(selector, fn) { if (selector.includes(".card")) ctx.mount = fn; },
    onUiLoaded(fn) { ctx.load = fn; },
    onOptionsChanged(fn) { ctx.change = fn; },
    gradioApp: () => root,
    get_uiCurrentTabContent: () => ({id: "tab_video", querySelector: () => ({value: "hello"})}),
    updateInput(el) { assert.equal(el, input); },
};
ctx.window = ctx;
vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../javascript/civitai_helper.js"), "utf8"), ctx);
ctx.load();

function mount(id) {
    const host = new Element();
    const card = {
        closest: () => ({id}),
        querySelector: selector => selector === ".actions .additional" ? host : null,
        querySelectorAll: () => [{textContent: "Lora/Mary's model.safetensors"}, {textContent: "Krea2"}],
        dataset: {name: "Mary's model"},
    };
    cards.push(card);
    ctx.mount(card);
    ctx.mount(card);
    return host;
}

const first = mount("video_lora_cards");
assert.equal(first.childElementCount, 1);
const row = first.children[0];
assert.equal(row.childElementCount, 6);
row.click({target: row.children.find(c => c.dataset.action === "add_trigger_words"),
    preventDefault() {}, stopPropagation() {}});
assert.equal(messages.length, 1);
assert.equal(messages[0].active_tab, "video");
assert.equal(messages[0].search_term, "Lora/Mary's model.safetensors");
assert.equal(messages[0].prompt, "hello");
assert.equal(mount("txt2img_checkpoints_cards_html").childElementCount, 1);
assert.equal(mount("unrelated_lora_cards").childElementCount, 0);
ctx.mount({closest: () => ({id: "audio_lora_cards"}), querySelector: () => null});
ctx.opts.ch_always_display = true;
ctx.change();
assert.equal(first.style.display, "block");
ctx.opts.ch_always_display = false;
ctx.opts.ch_hide_buttons = ["remove_model_button"];
ctx.change();
assert.equal(first.style.display, "");
assert.equal(first.childElementCount, 1);
assert.equal(first.children[0].childElementCount, 5);
assert.equal(mount("img2img_lora_cards").children[0].childElementCount, 5);
