(function() {
"use strict";

const icons = {
    replace_preview: '🖼️',
    open_url: '🌐',
    add_trigger_words: '💡',
    use_preview_prompt: '🏷️',
    rename_model: '✏️',
    remove_model: '❌',
};

function stopEvent(e) {
    // stop parent event
    e.stopPropagation();
    e.preventDefault();
}

/*
 * Functions for scan for duplicates elements.
 */

let ch_path_el = null;
window.display_ch_path = function(_, path) {
    if (!ch_path_el) {
        ch_path_el = document.createElement("div");
        ch_path_el.id = "ch_path_el";
        document.body.appendChild(ch_path_el);
    }

    ch_path_el.textContent = path;
    ch_path_el.style.display = "block";
};

window.move_ch_path = function(e) {
    ch_path_el.style.top = `calc(${e.clientY}px - 2em)`;
    ch_path_el.style.left = `calc(${e.clientX}px + 2em)`;
};

window.hide_ch_path = function(_) {
    ch_path_el.style.display = "none";
};


// send msg to python side by filling a hidden text box
// then will click a button to trigger an action
// msg is an object, not a string, will be stringify in this function
function send_ch_py_msg(msg, id = "ch_js_msg_txtbox") {
    console.log("run send_ch_py_msg");
    const js_msg_txtbox = gradioApp().querySelector(`#${id} textarea, #${id} input`);
    if (!msg || !js_msg_txtbox) {
        return null;
    }
    if (!msg.request_id) {
        msg.request_id = create_ch_request_id();
    }
    set_ch_input_value(js_msg_txtbox, JSON.stringify(msg));
    return msg.request_id;
}

function set_ch_input_value(element, value) {
    element.value = value;
    if (typeof updateInput === "function") {
        updateInput(element);
    } else {
        element.dispatchEvent(new Event("input", {bubbles: true}));
    }
}

let ch_request_serial = 0;
const ch_active_requests = new Map();
const ch_observed_boxes = new WeakSet();

function create_ch_request_id() {
    ch_request_serial += 1;
    return `ch_${Date.now()}_${ch_request_serial}`;
}

function parse_ch_py_msg(raw_msg) {
    if (typeof raw_msg !== "string" || !raw_msg) {
        return null;
    }
    try {
        const parsed = JSON.parse(raw_msg);
        if (parsed && typeof parsed === "object") {
            return parsed;
        }
    } catch (_err) {
        return null;
    }
    return null;
}

function extract_ch_py_status(raw_msg, expected_request_id = null, expected_action = null) {
    if (!raw_msg) {
        return "";
    }
    const parsed = parse_ch_py_msg(raw_msg);
    if (parsed) {
        if (expected_request_id && parsed.request_id !== expected_request_id) {
            return "";
        }
        if (expected_action && parsed.action && parsed.action !== expected_action) {
            return "";
        }
        if (parsed.content && typeof parsed.content.status === "string") {
            return parsed.content.status;
        }
        if (typeof parsed.status === "string") {
            return parsed.status;
        }
        return "";
    }
    if (expected_request_id) {
        return "";
    }
    return String(raw_msg);
}


// Gradio assigns textarea.value without firing an input event. Capture each
// write before the next reply overwrites it, keeping only one per live request.
function capture_ch_reply(raw) {
    const reply = parse_ch_py_msg(raw);
    const pending = ch_active_requests.get(reply?.request_id);
    if (pending && !pending.reply && reply.action === pending.action) {
        pending.reply = raw;
    }
}

const ch_reply_selector = "#ch_py_msg_txtbox textarea, #ch_py_msg_txtbox input";
function observe_ch_reply_box(box = gradioApp().querySelector(ch_reply_selector)) {
    if (!box || ch_observed_boxes.has(box)) {
        return box;
    }

    // Wrap this instance only, preserving Gradio's own accessor if present.
    const own = Object.getOwnPropertyDescriptor(box, "value");
    const prop = own || Object.getOwnPropertyDescriptor(Object.getPrototypeOf(box), "value");
    if (!prop || (own && !own.configurable) || (!own && !Object.isExtensible(box))
        || (!prop.writable && !(prop.get && prop.set))) {
        return box;
    }
    let value = prop.value;
    Object.defineProperty(box, "value", {
        configurable: true,
        enumerable: prop.enumerable,
        get: prop.get || (() => value),
        set(next) {
            if (prop.set) {
                prop.set.call(this, next);
            } else {
                value = next;
            }
            capture_ch_reply(this.value);
        },
    });
    ch_observed_boxes.add(box);
    return box;
}

// A remounted field can already contain a reply by the time it appears.
if (typeof onElementMounted === "function") {
    onElementMounted(ch_reply_selector, box => {
        observe_ch_reply_box(box);
        capture_ch_reply(box.value);
    });
}

const get_new_ch_py_msg = (max_count, msg, button) => new Promise((resolve) => {
    observe_ch_reply_box();
    const pending = {action: msg.action, reply: ""};
    ch_active_requests.set(msg.request_id, pending);
    try {
        button.click();
    } catch (error) {
        ch_active_requests.delete(msg.request_id);
        throw error;
    }

    // Retain the original polling window and a fallback for replaced or
    // non-configurable textareas. Any waiter can drain the shared textbox.
    let count = 0;
    const interval = setInterval(() => {
        const box = observe_ch_reply_box();
        if (box?.value) {
            capture_ch_reply(box.value);
            set_ch_input_value(box, "");
        }
        if (pending.reply || ++count > max_count) {
            clearInterval(interval);
            ch_active_requests.delete(msg.request_id);
            resolve(pending.reply);
        }
    }, 1000);
});


function getActiveTabType() {
    const currentTab = get_uiCurrentTabContent();
    if (!currentTab) {
        return null;
    }
    switch (currentTab.id) {
        case "tab_txt2img":
            return "txt2img";
        case "tab_img2img":
            return "img2img";
        case "tab_video":
            return "video";
        case "tab_audio":
            return "audio";
    }
    return null;
}


function getActivePrompt() {
    const tabType = getActiveTabType();
    if (!tabType) {
        return null;
    }
    const currentTab = get_uiCurrentTabContent();
    return currentTab?.querySelector(`#${tabType}_prompt textarea`) || null;
}


function getActiveNegativePrompt() {
    const tabType = getActiveTabType();
    if (!tabType) {
        return null;
    }
    const currentTab = get_uiCurrentTabContent();
    return currentTab?.querySelector(`#${tabType}_neg_prompt textarea`) || null;
}


window.ch_apply_prompt_payload = function(payload) {
    if (!payload) {
        return;
    }
    let data;
    try {
        data = typeof payload === "string" ? JSON.parse(payload) : payload;
    } catch (err) {
        return;
    }
    if (!data || !data.tab) {
        return;
    }
    const app = gradioApp();
    const applyField = (selector, value) => {
        if (value === undefined || value === null) {
            return;
        }
        const el = app.querySelector(selector);
        if (!el) {
            return;
        }
        set_ch_input_value(el, value);
    };
    applyField(`#${data.tab}_prompt textarea`, data.prompt);
    applyField(`#${data.tab}_neg_prompt textarea`, data.neg_prompt);
};


//button's click function
window.open_model_url = async function(e, model_type, search_term, model_path = "") {
    console.log("start open_model_url");

    // stop parent event
    stopEvent(e);

    //get hidden components of extension
    let js_open_url_btn = gradioApp().getElementById("ch_js_open_url_btn");
    if (!js_open_url_btn) {
        console.log("Failed to find js_open_url_btn");
        return;
    }

    //msg to python side
    const msg = {
        action: "open_url",
        model_type: model_type,
        search_term: search_term,
        prompt: "",
        neg_prompt: "",
    };
    if (model_path) {
        msg.model_path = model_path;
    }

    // fill to msg box
    const request_id = send_ch_py_msg(msg);
    if (!request_id) {
        return false;
    }

    // Register the waiter before clicking the hidden button.
    let new_py_msg = "";
    try {
        new_py_msg = await get_new_ch_py_msg(5, msg, js_open_url_btn);
    } catch (error) {
        console.log(error);
        new_py_msg = "";
    }
    console.log("new_py_msg: ", new_py_msg);

    //check msg
    if (new_py_msg) {
        let py_msg_json = parse_ch_py_msg(new_py_msg);
        //check for url on matching correlated response
        if (
            py_msg_json
            && (!request_id || py_msg_json.request_id === request_id)
            && py_msg_json.content
            && py_msg_json.content.url
        ) {
            window.open(py_msg_json.content.url, "_blank");
        }
    }

    console.log("end open_model_url");
};


window.add_trigger_words = function(e, model_type, search_term, model_path = "") {
    console.log("start add_trigger_words");

    // stop parent event
    stopEvent(e);

    //get hidden components of extension
    let js_add_trigger_words_btn = gradioApp().getElementById("ch_js_add_trigger_words_btn");
    if (!js_add_trigger_words_btn) {
        return;
    }

    // get active prompt
    const act_prompt = getActivePrompt();
    if (!act_prompt) {
        return;
    }

    //msg to python side
    const msg = {
        action: "add_trigger_words",
        model_type: model_type,
        search_term: search_term,
        prompt: act_prompt.value,
        neg_prompt: "",
        active_tab: getActiveTabType(),
    };
    if (model_path) {
        msg.model_path = model_path;
    }

    if (send_ch_py_msg(msg)) {
        js_add_trigger_words_btn.click();
    }

    console.log("end add_trigger_words");
};


window.use_preview_prompt = function(e, model_type, search_term, model_path = "") {
    console.log("start use_preview_prompt");

    // stop parent event
    stopEvent(e);

    //get hidden components of extension
    const js_use_preview_prompt_btn = gradioApp().getElementById("ch_js_use_preview_prompt_btn");
    if (!js_use_preview_prompt_btn) {
        return;
    }

    // get active prompts
    const act_prompt = getActivePrompt();
    const neg_prompt = getActiveNegativePrompt();
    if (!act_prompt) {
        return;
    }

    //msg to python side
    const msg = {
        action: "use_preview_prompt",
        model_type: model_type,
        search_term: search_term,
        prompt: act_prompt.value,
        neg_prompt: neg_prompt ? neg_prompt.value : "",
        active_tab: getActiveTabType(),
    };
    if (model_path) {
        msg.model_path = model_path;
    }

    if (send_ch_py_msg(msg)) {
        js_use_preview_prompt_btn.click();
    }

    console.log("end use_preview_prompt");
};


window.remove_dup_card = async function(e, model_type, search_term, model_path = "", root_path = "") {
    e.stopPropagation();
    e.preventDefault();

    const column = e.currentTarget?.parentElement;
    const cards = column?.closest(".duplicate_model");
    // Read the live row on each click. The backend verifies each candidate independently.
    const peers = Array.from(cards?.querySelectorAll(".card[data-path]") || [], card => card.dataset.path)
        .filter(path => path && path !== model_path);

    const success = await remove_card(e, model_type, search_term, model_path, {
        duplicate_delete: true,
        duplicate_peer_paths: peers,
        root_path: root_path,
    });

    if (success === true && cards && column.parentElement === cards) {
        cards.removeChild(column);
        if (cards.children.length < 2) {
            cards.parentElement?.remove();
        }
    }
};


window.remove_card = async function(e, model_type, search_term, model_path = "", options = null) {
    console.log("start remove_card");

    // stop parent event
    stopEvent(e);

    let status = false;

    //get hidden components of extension
    let js_remove_card_btn = gradioApp().getElementById("ch_js_remove_card_btn");
    if (!js_remove_card_btn) {
        return status;
    }

    // must confirm before removing
    const is_dup = Boolean(options && options.duplicate_delete);
    const root_path = (options && options.root_path) ? options.root_path : "";
    let rm_confirm;
    if (is_dup) {
        const root_line = root_path ? `Root: ${root_path}\n` : "";
        const path_line = model_path ? `Path: ${model_path}\n` : `Target: ${search_term}\n`;
        rm_confirm = `\nConfirm to remove this duplicate model and its unshared related files. This process is irreversible.\n\n${root_line}${path_line}`;
    } else {
        const target_label = model_path || search_term;
        rm_confirm = `\nConfirm to remove this model and all related files. This process is irreversible.\n\n${target_label}`;
    }
    if (!confirm(rm_confirm)) {
        return status;
    }

    //msg to python side
    const msg = {
        action: "remove_card",
        model_type: model_type,
        search_term: search_term,
    };
    if (model_path) {
        msg.model_path = model_path;
    }
    if (is_dup) {
        msg.duplicate_delete = true;
        if (options.duplicate_peer_paths?.length) {
            msg.duplicate_peer_paths = options.duplicate_peer_paths;
        }
        if (root_path) {
            msg.root_path = root_path;
        }
    }

    // fill to msg box
    const request_id = send_ch_py_msg(msg);
    if (!request_id) {
        return false;
    }

    // Register the waiter before clicking the hidden button.
    let new_py_msg = "";
    try {
        new_py_msg = await get_new_ch_py_msg(5, msg, js_remove_card_btn);
    } catch (error) {
        console.log(error);
        new_py_msg = error;
    }

    console.log("new_py_msg:");
    console.log(new_py_msg);

    const reply_status = extract_ch_py_status(new_py_msg, request_id, "remove_card");
    if (reply_status === "Done") {
        status = true;
        refresh_cards_list(model_type);
    } else if (reply_status.startsWith("Cancelled") && typeof window.alert === "function") {
        window.alert(reply_status);
    }

    console.log("end remove_card");

    return status;
};


window.rename_card = async function(e, model_type, search_term, model_name, model_path = "") {
    console.log("start rename_card");

    // stop parent event
    stopEvent(e);

    //get hidden components of extension
    let js_rename_card_btn = gradioApp().getElementById("ch_js_rename_card_btn");
    if (!js_rename_card_btn) {
        return;
    }

    // must confirm before renaming
    const target_label = model_path || search_term;
    let rename_prompt = `\nRename this model to:\n(${target_label})`;
    let new_name = prompt(rename_prompt, model_name);
    if (!new_name) {
        return;
    }

    //msg to python side
    const msg = {
        action: "rename_card",
        model_type: model_type,
        search_term: search_term,
        new_name: new_name,
    };
    if (model_path) {
        msg.model_path = model_path;
    }

    // fill to msg box
    const request_id = send_ch_py_msg(msg);
    if (!request_id) {
        return false;
    }

    // Register the waiter before clicking the hidden button.
    let new_py_msg = "";
    try {
        new_py_msg = await get_new_ch_py_msg(5, msg, js_rename_card_btn);
    } catch (error) {
        console.log(error);
        new_py_msg = error;
    }

    console.log("new_py_msg:");
    console.log(new_py_msg);

    const reply_status = extract_ch_py_status(new_py_msg, request_id, "rename_card");
    if (reply_status === "Done") {
        refresh_cards_list(model_type);
    } else if (reply_status.startsWith("Cancelled") && typeof window.alert === "function") {
        window.alert(reply_status);
    }

    console.log("end rename_card");
};


window.replace_preview = function(e, page, type, name) {
    // stop parent event
    stopEvent(e);

    // we have to create a whole hidden editor window to access preview replace functionality
    extraNetworksEditUserMetadata(e, page, type, name);

    // the editor window takes quite some time to populate
    waitForEditor(page, type, name).then(editor => {
        const buttons = editor?.querySelectorAll(".edit-user-metadata-buttons button");
        if (buttons?.length >= 2) {
            buttons[1].click();
            buttons[0].click();
        }
    });
};


// download model's new version into SD at python side
window.ch_dl_model_new_version = function(e, model_path, version_id, download_url, model_type) {
    console.log("start ch_dl_model_new_version");

    // stop parent event
    stopEvent(e);

    // must confirm before downloading
    const dl_confirm = "\nConfirm to download.\n\nCheck Download Model Section's log and console log for detail.";
    if (!confirm(dl_confirm)) {
        return;
    }

    //get hidden components of extension
    const js_dl_model_new_version_btn = gradioApp().getElementById("ch_js_dl_model_new_version_btn");
    if (!js_dl_model_new_version_btn) {
        return;
    }

    //msg to python side
    const msg = {
        action: "dl_model_new_version",
        model_path: model_path,
        version_id: version_id,
        download_url: download_url,
        model_type: model_type
    };

    if (send_ch_py_msg(msg, "ch_js_version_msg_txtbox")) {
        js_dl_model_new_version_btn.click();
    }

    console.log("end dl_model_new_version");
};


// download model from browser
window.ch_downloader = function(e, model_id) {
    // This isn't the best way to handle this.
    // Shifting the user's window to another tab
    // and then scrolling to an interface is
    // awful design, but hopefully this will
    // just be temporary until I write a new
    // interface.

    console.log("start ch_downloader");

    // stop parent event
    stopEvent(e);

    let tabs;

    tabs = document.querySelectorAll("#tabs button");
    for (let tab of tabs) {
        let text = tab.textContent.trim();
        if (text == "Civitai Helper") { // localization nightmare
            tab.click();
            break;
        }
    }

    let single_dl_tab = document.getElementById("ch_dl_single_tab");
    let ch_url = document.querySelector("#ch_dl_url input");
    let ch_get_info_btn = document.getElementById("ch_dl_get_info");
    let ch_download_btn = document.getElementById("ch_download_model_button");
    let old_active = document.querySelector(".ch_active_card");
    let new_active = document.getElementById(`ch_${model_id}_card`);

    single_dl_tab.click();
    ch_url.value = model_id;
    // gradio will not update input value without an input event
    ch_url.dispatchEvent(new Event("input", { bubbles: true }));
    ch_get_info_btn.click();

    ch_download_btn.scrollIntoView();

    if (old_active) {
        old_active.classList.remove("ch_active_card");
    }

    new_active.classList.add("ch_active_card");

    console.log("end ch_downloader");
};


function refresh_cards_list(model_type) {
    console.log("refresh card list");
    //refresh card list
    let active_tab = getActiveTabType();
    console.log(`get active tab id: ${active_tab}`);
    if (active_tab) {
        let refresh_btn_id = `${active_tab}_extra_refresh`;
        let refresh_btn = gradioApp().getElementById(refresh_btn_id);
        if (!refresh_btn) {
            // webui 1.8
            refresh_btn_id = `${active_tab}_${getLongModelTypeFromShort(model_type)}_extra_refresh`;
            refresh_btn = gradioApp().getElementById(refresh_btn_id);
        }
        if (refresh_btn) {
            console.log(`click button: ${refresh_btn_id}`);
            refresh_btn.click();
        }
    }
}

function waitForEditor(page, type, name) {
    const id = `${page}_${type}_edit_user_metadata`;
    const app = gradioApp();
    const popup = app.querySelector(".global-popup");
    if (popup?.querySelector("#" + id)) popup.style.display = "none";

    return new Promise(resolve => {
        const observer = new MutationObserver(checkEditor);
        const timeout = setTimeout(() => finish(null), 10000);
        function finish(editor) {
            observer.disconnect();
            clearTimeout(timeout);
            resolve(editor);
        }
        function checkEditor() {
            const editor = popup?.querySelector("#" + id) || app.getElementById(id);
            if (editor?.querySelector(".extra-network-name")?.textContent.trim() === name) {
                finish(editor);
            }
        }
        observer.observe(popup || app, {subtree: true, childList: true, characterData: true});
        checkEditor();
    });
}


function getShortModelTypeFromFull(model_type_full) {
    switch (model_type_full) {
        case "textual_inversion":
            return "ti";
        case "hypernetworks":
            return "hyper";
        case "checkpoints":
            return "ckp";
        case "lora":
        case "lycoris":
            return model_type_full;
    }
}


function getLongModelTypeFromShort(model_type_short) {
    switch (model_type_short) {
        case "ti":
            return "textual_inversion";
        case "hyper":
            return "hypernetworks";
        case "ckp":
            return "checkpoints";
        case "lora":
        case "lycoris":
            return model_type_short;
    }
}


const ch_buttons = {
    replace_preview_button: {
        title: "Replace model preview with currently selected generated image",
        icon: icons.replace_preview,
        className: "replacepreview",
        func: "replace_preview"
    },
    open_url_button: {
        title: "Open this model's civitai url",
        icon: icons.open_url,
        className: "openurl",
        func: "open_model_url"
    },
    add_trigger_words_button: {
        title: "Add trigger words to prompt",
        icon: icons.add_trigger_words,
        className: "addtriggerwords",
        func: "add_trigger_words"
    },
    add_preview_prompt_button: {
        title: "Use prompt from preview image",
        icon: icons.use_preview_prompt,
        className: "usepreviewprompt",
        func: "use_preview_prompt"
    },
    rename_model_button: {
        title: "Rename this model and related files",
        icon: icons.rename_model,
        className: "renamecard",
        func: "rename_card"
    },
    remove_model_button: {
        title: "Remove this model and related files",
        icon: icons.remove_model,
        className: "removecard",
        func: "remove_card"
    }
};


// Keep the relative path and optional hash. A separate family tag is not part of either.
function cardSearchTerm(card) {
    const search_term_nodes = card.querySelectorAll(".actions .additional .search_term, .actions .additional .search_terms");
    if (!search_term_nodes || !search_term_nodes.length) {
        return "";
    }

    const hexHashRe = /^[0-9a-fA-F]{8,64}$/;
    const extPathRe = /\.(?:bin|pt|safetensors|sft|ckpt|gguf|zip)(?:\s+[0-9a-fA-F]{8,64})?$/i;
    let raw_terms = [];
    for (let search_term_node of search_term_nodes) {
        let txt = (search_term_node.textContent || "").trim();
        if (txt) {
            raw_terms.push(txt);
        }
    }

    let path_term = "";
    let hash_term = "";
    for (let term of raw_terms) {
        if (!hash_term && hexHashRe.test(term)) {
            hash_term = term;
            continue;
        }
        if (!path_term && (term.includes("/") || term.includes("\\") || extPathRe.test(term))) {
            path_term = term;
            continue;
        }
    }
    if (!path_term && raw_terms.length > 0) {
        path_term = raw_terms.find(t => !hexHashRe.test(t)) || raw_terms[0];
    }
    if (path_term) {
        return hash_term ? `${path_term} ${hash_term}` : path_term;
    }
    return "";
}

const cardSelector = ".extra-network-cards .card";
let hiddenButtons = new Set();
let buttonTemplate;

function getButtonTemplate() {
    if (!buttonTemplate) {
        buttonTemplate = document.createElement("ul");
        buttonTemplate.className = "ch-card-actions";
        for (const [key, button] of Object.entries(ch_buttons)) {
            if (hiddenButtons.has(key)) continue;
            const el = document.createElement("a");
            el.href = "#";
            el.title = button.title;
            el.textContent = button.icon;
            el.classList.add("card-button", button.className);
            el.dataset.action = button.func;
            buttonTemplate.appendChild(el);
        }
    }
    return buttonTemplate;
}

function installCardActions(card, rebuild = false) {
    const group = card.closest(".extra-network-cards");
    const match = group?.id.match(/^(txt2img|img2img|video|audio)_(.+)_cards(?:_html)?$/);
    if (!match) return;
    const [, tab, page] = match;
    const type = getShortModelTypeFromFull(page);
    const host = card.querySelector(".actions .additional");
    if (!type || !host) return;
    const previous = host.querySelector(".ch-card-actions");
    host.style.display = opts.ch_always_display ? "block" : "";
    if (previous && !rebuild) return;
    previous?.remove();
    const template = getButtonTemplate();
    if (!template.childElementCount) return;
    const tools = template.cloneNode(true);
    tools.addEventListener("click", event => {
        const action = event.target.closest("a")?.dataset.action;
        if (!action) return;
        stopEvent(event);
        const name = card.dataset.name || "";
        if (action === "replace_preview") {
            window.replace_preview(event, tab, page, name);
            return;
        }
        const term = cardSearchTerm(card);
        if (!term) return;
        const path = card.querySelector(".copy-path-button")?.getAttribute("data-clipboard-text")?.trim() || "";
        if (action === "rename_card") {
            window.rename_card(event, type, term, name, path);
        } else {
            const button = Object.values(ch_buttons).find(item => item.func === action);
            if (button) window[button.func](event, type, term, path);
        }
    });
    host.appendChild(tools);
}

onUiLoaded(() => {
    const app = gradioApp();
    let previousHidden;
    let previousDisplay;
    function applyCardSettings() {
        const hidden = JSON.stringify(opts.ch_hide_buttons || []);
        const display = Boolean(opts.ch_always_display);
        if (hidden === previousHidden && display === previousDisplay) return;
        const rebuild = hidden !== previousHidden;
        if (rebuild) {
            hiddenButtons = new Set(opts.ch_hide_buttons || []);
            buttonTemplate = null;
        }
        previousHidden = hidden;
        previousDisplay = display;
        app.querySelectorAll(cardSelector).forEach(card => installCardActions(card, rebuild));
    }

    applyCardSettings();
    if (typeof onOptionsChanged === "function") onOptionsChanged(applyCardSettings);
    if (typeof onElementMounted === "function") {
        // Gradio can mount a tab late or replace its cards after any refresh.
        onElementMounted(cardSelector, card => installCardActions(card));
    } else {
        // Older hosts have no mount callback. Observe added cards once per app.
        const observer = new MutationObserver(records => {
            for (const record of records) {
                for (const node of record.addedNodes) {
                    if (node.nodeType !== 1) continue;
                    if (node.matches(cardSelector)) installCardActions(node);
                    node.querySelectorAll(cardSelector).forEach(card => installCardActions(card));
                }
            }
        });
        observer.observe(app, {subtree: true, childList: true});
    }
});
})();
