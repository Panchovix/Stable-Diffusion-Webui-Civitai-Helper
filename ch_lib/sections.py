""" -*- coding: UTF-8 -*-
Sections for civitai_helper tab.
"""

import gradio as gr
from . import model
from . import download_paths
from . import js_action_civitai
from . import model_action_civitai
from . import civitai
from . import duplicate_check
from . import util

model_types = list(model.folders.keys())
BRIDGE_VISIBILITY = "hidden" if util.newer_version(getattr(gr, "__version__", "0"), "6.0.0", allow_equal=True) else False

def scan_models_section():
    """ Scan Models Section """
    with gr.Row():
        gr.Markdown("### Scan Models for Civitai")
    with gr.Row():
        with gr.Column():
            scan_model_types_drop = gr.CheckboxGroup(
                choices=model_types,
                label="Model Types",
                value=model_types
            )
    with gr.Row():
        with gr.Column():
            organize_models = gr.Checkbox(
                label="Move models into category folders",
                value=False,
                elem_id="organize_models"
            )
            retry_not_found = gr.Checkbox(
                label="Retry models previously not found on Civitai",
                value=False,
                elem_id="ch_retry_not_found"
            )
            refetch_old_ckb = gr.Checkbox(
                label="Replace Old Metadata Formats*",
                value=False,
                elem_id="ch_refetch_old_ckb"
            )
            gr.HTML("""
                * [<a href=https://github.com/zixaphir/Stable-Diffusion-Webui-Civitai-Helper/wiki/Metadata-Format-Changes>wiki</a>] Do not use this option if you have made changes with the metadata editor without backing up your data!!<br><br>
                """)

        with gr.Column():
            scan_model_civitai_btn = gr.Button(
                value="Scan",
                variant="primary",
                elem_id="ch_scan_model_civitai_btn"
            )

            # scan_civitai_info_image_meta_btn = gr.Button(
            #     value="Update image generation information (Experimental)",
            #     variant="primary",
            #     elem_id="ch_Scan_civitai_info_image_meta_btn"
            # )

    with gr.Row():
        scan_model_log_md = gr.Markdown(
            value="Scanning takes time, just wait. Check console log for details",
            elem_id="ch_scan_model_log_md"
        )

    # ====events====
    try:
        from modules.ui_extra_networks import refresh_card_metadata
    except ImportError:
        refresh_card_metadata = None

    def scan_and_refresh(types, refetch, organize, retry, progress=gr.Progress()):
        changed = yield from model_action_civitai.scan_model(
            types, refetch, organize, progress=progress, retry_not_found=retry
        )
        if changed and refresh_card_metadata:
            pages = {"ckp": "checkpoints", "lora": "lora", "lycoris": "lora", "ti": "textual_inversion"}
            affected = {pages[k] for k in changed if k in pages}
            if affected:
                refresh_card_metadata(affected, moved_loras="moved_loras" in changed)

    scan = scan_model_civitai_btn.click(
        scan_and_refresh,
        inputs=[
            scan_model_types_drop,
            refetch_old_ckb,
            organize_models,
            retry_not_found,
        ],
        outputs=scan_model_log_md
    )
    if refresh_card_metadata:
        scan.then(
            fn=None, js="() => { window.extraNetworksSyncCards?.(); }",
            inputs=[], outputs=[], queue=False, show_progress=False
        )

    # scan_civitai_info_image_meta_btn.click(
    #     model.scan_civitai_info_image_meta,
    #     outputs=scan_model_log_md
    # )

def get_model_info_by_url_section():
    """ Get Civitai Model Info by Model Page URL Section """

    def get_model_names_by_input(model_type, empty_info_only):
        choices = civitai.get_model_selector_choices(model_type, empty_info_only)
        if util.GRADIO_FALLBACK:
            return model_name_drop.update(choices=choices, value=None)
        return gr.Dropdown(choices=choices, value=None)

    def lazy_load_model_names(model_type, empty_info_only, current_value, loaded):
        if loaded:
            return [gr.update(), True]
        choices = civitai.get_model_selector_choices(model_type, empty_info_only)
        valid_values = {val for _, val in choices}
        kept_value = current_value if current_value in valid_values else None
        if util.GRADIO_FALLBACK:
            return [model_name_drop.update(choices=choices, value=kept_value), True]
        return [gr.Dropdown(choices=choices, value=kept_value), True]

    # Populate initially ONLY from already-loaded in-memory core catalog (zero disk I/O during UI build).
    # Keep model_list_loaded=False until a full catalog scan completes so first focus discovers all models
    # across every configured root (including .sft and newly added extra dirs) without requiring Refresh.
    no_info_model_names = civitai.get_initial_model_selector_choices("ckp")
    model_list_loaded = gr.State(False)

    with gr.Column():
        gr.Markdown("### Get Model Info from Civitai by URL")
        gr.Markdown("Use this when scanning can not find a local model on civitai")
        with gr.Row():
            with gr.Column(scale=2):
                model_type_drop = gr.Dropdown(
                    choices=model_types,
                    label="Model Type",
                    value="ckp",
                    multiselect=False,
                    elem_classes="ch_vpadding"
                )
            with gr.Column(scale=1):
                empty_info_only_ckb = gr.Checkbox(
                    label="Only Show Models have no Info",
                    value=False,
                    elem_id="ch_empty_info_only_ckb",
                    elem_classes="ch_vpadding"
                )
        with gr.Row():
            with gr.Column(scale=2):
                model_name_drop = gr.Dropdown(
                    choices=no_info_model_names,
                    label="Model",
                    value=None,
                    multiselect=False
                )
            with gr.Column(scale=0, min_width=100, elem_classes="justify-bottom"):
                refresh_model_names_btn = gr.Button(
                    value="Refresh",
                    elem_id="ch_refresh_model_names_btn"
                )
        with gr.Row():
            with gr.Column(scale=2, elem_classes="justify-bottom"):
                model_url_or_id_txtbox = gr.Textbox(
                    label="Civitai URL",
                    lines=1,
                    value=""
                )
            with gr.Column(scale=1, elem_classes="justify-bottom"):
                get_civitai_model_info_by_id_btn = gr.Button(
                    value="Get Model Info from Civitai",
                    variant="primary"
                )

    get_model_by_id_log_md = gr.Markdown("")

    # ====events====
    model_type_drop.change(
        get_model_names_by_input,
        inputs=[
            model_type_drop, empty_info_only_ckb
        ],
        outputs=model_name_drop
    )
    empty_info_only_ckb.change(
        get_model_names_by_input,
        inputs=[
            model_type_drop, empty_info_only_ckb
        ],
        outputs=model_name_drop
    )
    refresh_model_names_btn.click(
        get_model_names_by_input,
        inputs=[
            model_type_drop, empty_info_only_ckb
        ],
        outputs=model_name_drop
    )
    if hasattr(model_name_drop, "focus"):
        model_name_drop.focus(
            lazy_load_model_names,
            inputs=[
                model_type_drop, empty_info_only_ckb,
                model_name_drop, model_list_loaded
            ],
            outputs=[model_name_drop, model_list_loaded]
        )

    get_civitai_model_info_by_id_btn.click(
        model_action_civitai.get_model_info_by_input,
        inputs=[
            model_type_drop, model_name_drop,
            model_url_or_id_txtbox
        ],
        outputs=get_model_by_id_log_md
    )

def filter_previews(previews):
    images = []
    nsfw_preview_threshold = util.get_opts("ch_nsfw_threshold")
    for preview in previews:
        try:
            nsfw_level = preview["nsfwLevel"]
        except KeyError:
            util.printD("NSFW status of preview image could not be determined. :(")
            if nsfw_preview_threshold != civitai.NSFW_LEVELS["XXX"]:
                continue
            nsfw_level = 0

        if civitai.NSFW_LEVELS[nsfw_preview_threshold] < nsfw_level:
            continue
        if preview["type"] == "image":
            # Civitai added videos as previews, and webui does not like it
            images.append(preview["url"])

    return images


def _download_choices(model_type, directory_id, subfolder):
    choices = download_paths.directory_choices(model_type)
    if directory_id not in {key for _, key in choices}:
        directory_id = choices[0][1]
        subfolder = "/"
    folders = download_paths.subfolders(model_type, directory_id)
    return (
        gr.update(choices=choices, value=directory_id),
        gr.update(choices=folders, value=subfolder if subfolder in folders else "/"),
    )


def _change_download_directory(state, directory_id):
    folders = download_paths.subfolders(state["model_type"], directory_id) if state.get("model_type") else ["/"]
    return gr.update(choices=folders, value="/")


def _download_fields(prefix):
    with gr.Row():
        directory = gr.Dropdown(
            choices=[], value=None, label="Download directory", interactive=True,
            scale=2, min_width=320, elem_id=f"{prefix}_directory",
        )
        subfolder = gr.Dropdown(
            choices=["/"], value="/", label="Subfolder", interactive=True,
            min_width=180, allow_custom_value=True, elem_id=f"{prefix}_subfolder",
        )
    return directory, subfolder


def _download_version(model_info, version_id):
    versions = model_info.get("modelVersions") or []
    if version_id is None:
        return versions[0] if versions else None
    return next((v for v in versions if str(v.get("id")) == version_id), None)


def download_section():
    """ Download Models Section """

    model_filetypes = civitai.FILE_TYPES
    file_elems = {}

    dl_state = gr.State({
        "model_info": {},
        "filenames": {
            # dl_version_str: filename,
        },
        "base_models": {
            # dl_version_str: base_model,
        },
        "previews": {
            # dl_version_str: [{url: url, nsfw: nsfw}],
        },
        "files": {
            # dl_version_str: {
            #   Model: bool,
            #   Config: bool,
            #   ...
            # }
        },
        "files_count": {
            # dl_version_str: int
        },
        "filtered_previews": []
    })

    def get_model_info_by_url(url, directory_id, subfolder):
        model_id, requested = civitai.get_model_id_from_url(url, include_model_ver=True) or (None, None)
        data = model_action_civitai.get_model_info_by_id(model_id) if model_id else None
        selected = _download_version(data["model_info"], requested) if data else None
        if not selected:
            gr.Warning("The requested version is unavailable. Check the Civitai URL." if requested is not None
                       else "No supported model versions found. Check the Civitai URL.")
            return [{}, "", "", gr.update(choices=[], value=None), gr.update(choices=["/"], value="/"),
                    gr.update(choices=[], value=None), gr.update(visible=False)]

        state = {
            "model_type": data["model_type"],
            "model_info": data["model_info"],
            "filenames": {},
            "base_models": {},
            "previews": data["previews"],
            "files": {},
            "files_count": {},
            "filtered_previews": [],
        }

        directory, folder = _download_choices(data["model_type"], directory_id, subfolder)
        version_strs = data["version_strs"]
        base_models = data["base_models"]
        filenames = data["filenames"]

        for filename, base_model, version in zip(filenames, base_models, version_strs):
            state["filenames"][version] = filename
            state["base_models"][version] = base_model

        for version_files, version in zip(data["files"], version_strs):
            filetypes = state["files"][version] = {}
            files_count = 0
            unhandled_files = []
            for filedata in version_files:
                files_count += 1
                ch_filedata = {
                    "id": filedata["id"],
                    "name": filedata["name"],
                }

                if filedata["type"] in model_filetypes:
                    filetypes[filedata["type"]] = (True, ch_filedata)
                    continue

                unhandled_files.append(f"{ch_filedata['id']}: {ch_filedata['name']}")

            if len(unhandled_files) > 0:
                filetypes["unhandled_files"] = "\n".join(unhandled_files)
            else:
                filetypes["unhandled_files"] = None

            state["files_count"][version] = files_count

        return [
            state, data["model_name"], data["model_info"]["type"], directory, folder,
            gr.update(choices=version_strs, value=f"{selected['name']}_{selected['id']}"), gr.update(visible=True),
        ]

    def download_selected(state, directory_id, *args):
        if not state.get("model_type") or not directory_id:
            yield "Get model info and select a download directory first."
            return
        yield from model_action_civitai.dl_model_by_input(
            state, state["model_type"], *args, directory_id=directory_id
        )

    def update_dl_inputs(state, dl_version, dl_preview_index):
        if not dl_version:
            # A failed lookup must not leave the previous name or previews on screen.
            return [gr.update(), "", "", [], "", gr.update(visible=False), "",
                    *(gr.update() for _ in ch_output_add)]
        if dl_version not in state.get("filenames", {}):
            return [gr.update()] * len(ver_outputs)
        filename = state["filenames"][dl_version]

        if not filename:
            filename = dl_filename_txtbox.value

        base_model = state["base_models"][dl_version]

        file_parts = filename.split(".")
        ext = file_parts.pop()
        base = ".".join(file_parts)

        previews = filter_previews(state["previews"][dl_version])
        state["filtered_previews"] = previews

        preview = None
        if len(previews) > dl_preview_index:
            preview = previews[dl_preview_index]
        elif len(previews) > 0:
            preview = previews[0]

        output_add = []

        for key, elems in file_elems.items():
            filedata = state["files"][dl_version].get(key, False)

            visible = False
            filename = ""
            if filedata:
                visible = True
                if isinstance(filedata, str):
                    filename = ", ".join([
                        filedata_str.split(":")[1].strip()
                        for filedata_str in filedata.split("\n")
                    ])
                elif isinstance(filedata, tuple):
                    _, data = filedata
                    filename = data["name"]
                else:
                    raise ValueError(f"Invalid filedata: {filedata}")
            if util.GRADIO_FALLBACK:
                output_add.append(elems["txtbx"].update(value=filename))
                output_add.append(elems["row"].update(visible=visible))
            else:
                output_add.append(gr.Textbox(value=filename))
                output_add.append(gr.Row(visible=visible))

        if util.GRADIO_FALLBACK:
            return [
                state,
                dl_filename_txtbox.update(
                    value=base
                ),
                dl_extension_txtbox.update(
                    value=ext
                ),
                dl_preview_img.update(
                    value=previews
                ),
                dl_preview_url.update(
                    value=preview
                ),
                download_all_row.update(
                    visible=(state["files_count"][dl_version] > 1)
                ),
                dl_base_model_txtbox.update(
                    value=base_model
                )
            ] + output_add

        return [
            state,
            gr.Textbox(
                value=base
            ),
            gr.Textbox(
                value=ext
            ),
            gr.Gallery(
                value=previews
            ),
            gr.Textbox(
                value=preview
            ),
            gr.Row(
                visible=(state["files_count"][dl_version] > 1)
            ),
            gr.Textbox(
                value=base_model
            )
        ] + output_add

    def update_dl_files_visibility(dl_all):
        return [gr.update(visible=not dl_all) for _ in ch_dl_model_types_visibility]

    def update_dl_preview_url(state, dl_preview_index):
        preview_url = state["filtered_previews"][dl_preview_index]

        if util.GRADIO_FALLBACK:
            return dl_preview_url.update(
                value=preview_url
            )

        return gr.Textbox(
            value=preview_url
        )

    def update_dl_preview_index(evt: gr.SelectData):
        # For some reason, you can't pass gr.SelectData and
        # inputs at the same time. :/

        if util.GRADIO_FALLBACK:
            return dl_preview_index.update(
                value=evt.index
            )

        return gr.Number(
            value=evt.index
        )

    with gr.Row():
        with gr.Column(scale=2, elem_id="ch_dl_model_inputs"):

            gr.Markdown(value="**1. Add URL and retrieve Model Info**")

            with gr.Row():
                with gr.Column(scale=2, elem_classes="justify-bottom"):
                    dl_model_url_or_id_txtbox = gr.Textbox(
                        label="Civitai URL",
                        lines=1,
                        max_lines=1,
                        value="",
                        placeholder="Model URL or Model ID",
                        elem_id="ch_dl_url"
                    )
                with gr.Column(elem_classes="justify-bottom"):
                    dl_model_info_btn = gr.Button(
                        value="Get Model Info by Civitai Url",
                        variant="primary",
                        elem_id="ch_dl_get_info"
                    )

            gr.Markdown(value="**2. Select model version and destination**")

            with gr.Row(elem_classes="ch_grid"):
                dl_model_name_txtbox = gr.Textbox(
                    label="Model Name",
                    interactive=False,
                    lines=1,
                    max_lines=1,
                    min_width=320,
                    value=""
                )
                dl_model_type_txtbox = gr.Textbox(
                    label="Model Type",
                    interactive=False,
                    lines=1,
                    max_lines=1,
                    min_width=320,
                    value=""
                )
                dl_base_model_txtbox = gr.Textbox(
                    label="Base Model",
                    interactive=False,
                    lines=1,
                    max_lines=1,
                    min_width=320,
                    value=""
                )
                dl_version_drop = gr.Dropdown(
                    choices=[],
                    label="Model Version",
                    value=None,
                    min_width=320,
                    multiselect=False
                )
                dl_duplicate_drop = gr.Dropdown(
                    choices=["Skip", "Overwrite", "Rename New"],
                    label="Duplicate File Behavior",
                    value="Skip",
                    min_width=320,
                    multiselect=False
                )

            dl_directory, dl_subfolder_drop = _download_fields("ch_dl")

            with gr.Column(
                visible=False,
                variant="panel"
            ) as files_row:

                with gr.Row(variant="compact"):
                    gr.Markdown("**Files**")

                ch_output_add = []
                ch_dl_model_types = []
                ch_dl_model_types_visibility = []

                for filetype in model_filetypes:
                    with gr.Row(
                        visible=False,
                        equal_height=True,
                    ) as row:
                        file_elems[filetype] = elems = {}
                        elems["row"] = row

                        with gr.Column(scale=0, min_width=24, elem_classes="flex-center") as ckb_column:
                            elems["ckb"] = filetype_ckb = gr.Checkbox(
                                label=f"Include {filetype}",
                                elem_classes="ch-file-toggle",
                                value=True,
                                min_width=0,
                                interactive=(not filetype == "Model")
                            )
                        with gr.Column(scale=1, min_width=0):
                            elems["txtbx"] = gr.Textbox(
                                value="",
                                interactive=False,
                                label=filetype,
                                max_lines=1,
                                min_width=0
                            )

                        ch_dl_model_types_visibility.append(ckb_column)
                        ch_dl_model_types.append(filetype_ckb)

                        ch_output_add.append(elems["txtbx"])
                        ch_output_add.append(row)

                with gr.Row(visible=False) as unhandled_files_row:
                    file_elems["unhandled_files"] = elems = {}
                    elems["row"] = row

                    elems["txtbx"] = gr.Textbox(
                        value="",
                        interactive=False,
                        label="Other files (Download All Files keeps their original names in this directory)",
                    )

                    ch_output_add.append(elems["txtbx"])
                    ch_output_add.append(unhandled_files_row)

                with gr.Row(visible=False) as download_all_row:
                    dl_all_ckb = gr.Checkbox(
                        label="Download All Files",
                        value=False,
                        elem_id="ch_dl_all_ckb",
                        elem_classes="ch_vpadding"
                    )

        with gr.Column(scale=1, elem_id="ch_preview_col", min_width=512):
            with gr.Row(elem_classes="flex-center"):
                dl_preview_img = gr.Gallery(
                    show_label=True,
                    label="Preview Image",
                    value=None,
                    elem_id="ch_dl_preview_img",
                    allow_preview=True,
                    preview=False,
                    object_fit="scale-down"
                )
                dl_preview_url = gr.Textbox(
                    value="",
                    visible=False,
                    elem_id="ch_dl_preview_url"
                )
                dl_preview_index = gr.Number(
                    value=0,
                    visible=False,
                    elem_id="ch_dl_preview_index",
                    precision=0
                )

    with gr.Row():
        with gr.Column(scale=2, elem_classes="justify-bottom"):
            dl_filename_txtbox = gr.Textbox(
                label="Rename Model",
                value="",
                lines=1,
                max_lines=1,
                elem_id="ch_dl_filename_txtbox",
                elem_classes="ch_vpadding"
            )
            dl_extension_txtbox = gr.Textbox(
                label="Model extension",
                value="",
                elem_id="ch_dl_extension_txtbox",
                visible=False
            )

        with gr.Column(elem_classes="justify-bottom"):
            dl_civitai_model_by_id_btn = gr.Button(
                value="3. Download Model",
                elem_classes="ch_vmargin",
                variant="primary",
                elem_id="ch_download_model_button"
            )

    with gr.Row():
        dl_log_md = gr.Markdown(
            value="Check Console log for Downloading Status"
        )

    # ====events====
    dl_model_info_btn.click(
        get_model_info_by_url,
        inputs=[dl_model_url_or_id_txtbox, dl_directory, dl_subfolder_drop],
        outputs=[
            dl_state, dl_model_name_txtbox,
            dl_model_type_txtbox, dl_directory, dl_subfolder_drop,
            dl_version_drop, files_row
        ]
    )

    dl_directory.select(_change_download_directory, [dl_state, dl_directory], dl_subfolder_drop)

    dl_inputs = [
        dl_state, dl_directory, dl_subfolder_drop, dl_version_drop,
        dl_filename_txtbox, dl_extension_txtbox, dl_all_ckb, dl_duplicate_drop,
        dl_preview_url,
    ] + ch_dl_model_types

    dl_civitai_model_by_id_btn.click(
        download_selected,
        inputs=dl_inputs,
        outputs=dl_log_md
    )

    ver_outputs = [
        dl_state, dl_filename_txtbox, dl_extension_txtbox,
        dl_preview_img, dl_preview_url, download_all_row, dl_base_model_txtbox,
    ] + ch_output_add

    dl_version_drop.change(
        update_dl_inputs,
        inputs=[dl_state, dl_version_drop, dl_preview_index],
        outputs=ver_outputs
    )
    dl_all_ckb.change(
        update_dl_files_visibility,
        inputs=dl_all_ckb,
        outputs=ch_dl_model_types_visibility
    )
    # Gradio has so many issues with Gradio.Gallery...
    dl_preview_img.select(
        update_dl_preview_index,
        None,
        dl_preview_index
    )
    dl_preview_index.change(
        update_dl_preview_url,
        [dl_state, dl_preview_index],
        dl_preview_url
    )

def download_multiple_section():
    """ Batch Model Download:
        Allows pasting multiple model links to download
    """

    download_options = {
        # Download all files, including unsupported files.
        # Supported files are controlled via `civitai.FILE_TYPES`
        "all_files": {
            "param": "AllFiles"
        },
        # Download every version of a model.
        "all_versions": {
            "param": "AllVersions"
        },
        "subdirectory": {"param": "Subfolder"},
        "directory": {"param": "Directory"},
    }

    def add_to_batch(url, directory_id, subfolder, all_files, all_versions, urls):
        url_with_params = f"{url}"
        if all_files:
            url_with_params += "::AllFiles"
        if all_versions:
            url_with_params += "::AllVersions"
        if directory_id:
            url_with_params += f"::Directory={directory_id}"
        if subfolder and subfolder != "/":
            if "::" in subfolder or "\n" in subfolder:
                raise gr.Error("Invalid batch subfolder.")
            url_with_params += "::Subfolder=" + subfolder.lstrip("/\\")

        if not urls or urls == "":
            appended_urls = url_with_params
        else:
            urls = f"{urls}".split("\n")
            urls.append(url_with_params)
            appended_urls = "\n".join(urls)

        if util.GRADIO_FALLBACK:
            return urls_txtbox.update(
                value=appended_urls
            )

        return gr.Textbox(
            lines=5,
            max_lines=100,
            placeholder="Supports Model page URLs and Model Version page URLs.",
            label="Models to download",
            show_label=True,
            value=appended_urls
        )


    def detect_model_type(url, directory_id, subfolder):
        model_id = civitai.get_model_id_from_url(url)
        data = model_action_civitai.get_model_info_by_id(model_id)
        if not data:
            gr.Warning("Could not detect the model type. Check the Civitai URL.")
            return {}, gr.update(choices=[], value=None), gr.update(choices=["/"], value="/")
        model_type = data["model_type"]
        return {"model_type": model_type}, *_download_choices(model_type, directory_id, subfolder)

    def append_model_version_info(dl, model_version):
        """
        Adds the required information to download a particular model version
        givent the model and version's information.
        """
        dl["version_str"] = f"{model_version['name']}_{model_version['id']}"

        filetypes = set()
        for file in model_version["files"]:
            if file["type"] == "Model":
                filename = file["name"]
                filename_frags = filename.split(".")
                dl["file_ext"] = filename_frags.pop()
                dl["filename"] = ".".join(filename_frags)

            filetypes.add(file["type"])

        dl["filetypes"] = [kind in filetypes for kind in civitai.FILE_TYPES]

        return dl

    def parse_params(params):
        """
        Parses a user-provided string to change file downloading options.
        """

        options = {}

        for key, option in download_options.items():
            options[key] = False
            for param in params:
                val = None
                param = param.strip()
                if "=" in param:
                    param, val = param.split("=", 1)

                param = param.lower()
                if param == option["param"].lower():
                    if val:
                        options[key] = val
                        continue

                    options[key] = True

        return options

    def download_all_action(entries_txt:str):
        entries_txt = entries_txt.strip()
        entries = entries_txt.split("\n")
        dls = []
        download_results = []

        nsfw_preview_threshold = util.get_opts("ch_nsfw_threshold")

        for entry in entries:
            url = None
            params = None
            options = None

            if "::" in entry:
                params = entry.split("::")
                url = params.pop(0)
            else:
                params = []
                url = entry

            options = parse_params(params)

            result = civitai.get_model_id_from_url(url, include_model_ver=True)

            if not result:
                continue

            model_id, model_version_id = result
            model_info = civitai.get_model_info_by_id(model_id)

            if not model_info or not model_info.get("modelVersions"):
                continue
            if model_info.get("type") not in civitai.MODEL_TYPES:
                continue

            dl = {
                "model_name": model_info["name"],
                "model_info": model_info,
                "model_type": civitai.MODEL_TYPES[model_info["type"]],
                "directory_id": options["directory"] or None,
                "subfolder": options["subdirectory"] or "/",
                "version_str": None,
                "filename": None,
                "file_ext": None,
                "dl_all": options["all_files"],
                "nsfw_preview_threshold": nsfw_preview_threshold,
                "duplicate": "skip",
                "preview": None,
                "filetypes": None
            }

            if options["all_versions"]:
                for model_version in model_info["modelVersions"]:
                    dl_version = append_model_version_info(dl.copy(), model_version)
                    dls.append(dl_version)

                continue

            model_version = _download_version(model_info, model_version_id)
            if not model_version:
                download_results.append(f"{dl['model_name']}: requested version unavailable. Skipped.")
                continue

            dl = append_model_version_info(dl, model_version)
            if not dl:
                continue

            dls.append(dl)

        i = 0
        count = len(dls)
        for dl in dls:
            i = i + 1
            progress = None
            try:
                dl_status = "\n".join(download_results)
                status_msg = f"```\nCompleted:\n{dl_status}\n```"
                for progress in model_action_civitai.dl_model_by_input(
                    {"model_info": dl["model_info"]},
                    dl["model_type"],
                    dl["subfolder"],
                    dl["version_str"],
                    dl["filename"],
                    dl["file_ext"],
                    dl["dl_all"],
                    dl["duplicate"],
                    dl["preview"],
                    *dl["filetypes"],
                    directory_id=dl["directory_id"],
                ):
                    yield f"{dl['model_name']} {i}/{count} {progress} \n {status_msg}"

                download_results.append(f"{dl['model_name']}: {progress}")
            except Exception as e:
                msg = None
                if hasattr(e, 'message'):
                    msg = e.message
                else:
                    msg = e

                output = f"An error has occurred while downloading: {msg}\n{e.args}"
                util.printD(output)
                download_results.append(f" * {dl['model_name']}: {output}")

        download_results = "\n".join(download_results)
        yield f"```\nCompleted:\n{download_results}\n```"
        return

    with gr.Row():
        gr.Markdown("""
            Add URLs to the textbox, one per line, or enter them individually to the helper form to download multiple models. You can also add additional parameters by adding "::" after the URL, followed by a parameter.
            Currently supported parameters:
            * `AllFiles`: Downloads all model files, including unsupported files, from a model.
            * `AllVersions`: Downloads every version of a model.
            * **Directory** identifies the destination chosen in Add to Batch. Use Detect Model Type to see configured directories. Entries without this option use the default directory.
            * **Subfolder** is relative to the selected directory. Append ::Subfolder=Anima to save under Anima.
            Parameter names are case insensitive.
        """)
    batch_state = gr.State({})
    with gr.Accordion("Add to Batch Form"):
        with gr.Row():
            gr.Markdown("### Add to Batch")
        with gr.Row():
            with gr.Column(scale=2, elem_classes="justify-bottom"):
                dl_model_url_or_id_txtbox = gr.Textbox(
                    label="Civitai URL",
                    lines=1,
                    max_lines=1,
                    value="",
                    placeholder="Model URL or Model ID",
                    elem_id="ch_batch_url"
                )
            with gr.Column(elem_classes="justify-bottom"):
                detect_model_type_btn = gr.Button(
                    value="Detect Model Type",
                    variant="primary",
                    elem_id="ch_detect_model_type"
                )
        with gr.Row():
            with gr.Column():
                all_files = gr.Checkbox(label="All Files", value=False)
            with gr.Column():
                all_versions = gr.Checkbox(label="All Versions", value=False)
        dl_directory, dl_subfolder_drop = _download_fields("ch_batch")
        with gr.Row():
            add_to_batch_btn = gr.Button(value="Add to Batch", variant="primary")
    with gr.Row():
        urls_txtbox = gr.Textbox(
            lines=5,
            max_lines=100,
            placeholder="Supports Model page URLs and Model Version page URLs.",
            label="Models to download",
            show_label=True
        )

    with gr.Row():
        submit_btn = gr.Button(value="Download Models", variant="primary")

    with gr.Row():
        dl_all_log_md = gr.Markdown(
            value="Additional info will be printed to the webui console output."
        )

    detect_model_type_btn.click(
        detect_model_type,
        inputs=[dl_model_url_or_id_txtbox, dl_directory, dl_subfolder_drop],
        outputs=[batch_state, dl_directory, dl_subfolder_drop],
    )
    dl_directory.select(_change_download_directory, [batch_state, dl_directory], dl_subfolder_drop)

    add_to_batch_btn.click(
        add_to_batch,
        inputs=[
            dl_model_url_or_id_txtbox, dl_directory, dl_subfolder_drop, all_files, all_versions, urls_txtbox
        ],
        outputs=urls_txtbox
    )

    submit_btn.click(
        download_all_action,
        inputs=urls_txtbox,
        outputs=dl_all_log_md
    )


def scan_for_duplicates_section():
    """ Scan Duplicate Models Section """
    with gr.Column():
        gr.Markdown("### Scan for duplicate models")
        with gr.Row():
            with gr.Column():
                scan_dup_model_types_drop = gr.CheckboxGroup(
                    choices=model_types,
                    label="Model Types",
                    value=model_types
                )
        with gr.Row():
            with gr.Column(scale=2):
                cached_hash_ckb = gr.Checkbox(
                    label="Use Hash from Metadata (May have false-positives but can be useful if you've pruned models)",
                    value=False,
                    elem_id="ch_cached_hash_ckb"
                )
            with gr.Column():
                scan_dup_model_btn = gr.Button(
                    value="Scan",
                    variant="primary",
                    elem_id="ch_scan_dup_model_civitai_btn"
                )

        # with gr.Row():
        scan_dup_model_log_md = gr.HTML(
            value="Scanning takes time, just wait. Check console log for details",
            elem_id="ch_scan_dup_model_log_md"
        )

    # ====events====
    scan_dup_model_btn.click(
        duplicate_check.scan_for_dups,
        inputs=[
            scan_dup_model_types_drop,
            cached_hash_ckb
        ],
        outputs=scan_dup_model_log_md
    )

def check_new_versions_section():
    """ Check models' new version section """

    with gr.Column():
        gr.Markdown("### Check models' new version")
        with gr.Row():
            with gr.Column(scale=2):
                model_types_ckbg = gr.CheckboxGroup(
                    choices=model_types,
                    label="Model Types",
                    value=[
                        "ti", "hyper", "ckp", "lora", "lycoris"
                    ]
                )
        with gr.Row():
            with gr.Column(scale=2):
                check_models_new_version_btn = gr.Button(
                    value="Check New Version from Civitai",
                    variant="primary"
                )

        with gr.Row():
            with gr.Column():
                dl_new_version_log_md = gr.Markdown()
                check_models_new_version_log_md = gr.HTML(
                    "It takes time, just wait. Check console log for details"
                )

    # ====events====
    check_models_new_version_btn.click(
        model_action_civitai.check_models_new_version_to_md,
        inputs=model_types_ckbg,
        outputs=check_models_new_version_log_md
    )

    # Version downloads originate in this tab. Keep their requests separate
    # from the shared card actions on the generation tabs.
    js_msg_txtbox = gr.Textbox(
        value="", visible=BRIDGE_VISIBILITY, elem_id="ch_js_version_msg_txtbox"
    )
    js_dl_model_new_version_btn = gr.Button(
        value="Download Model's new version",
        visible=BRIDGE_VISIBILITY,
        elem_id="ch_js_dl_model_new_version_btn"
    )

    js_dl_model_new_version_btn.click(
        js_action_civitai.dl_model_new_version,
        inputs=[
            js_msg_txtbox
        ],
        outputs=dl_new_version_log_md
    )
