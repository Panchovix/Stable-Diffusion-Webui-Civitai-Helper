""" -*- coding: UTF-8 -*-
Used for downloading files
"""
from __future__ import annotations
from collections.abc import Generator
import contextlib
import contextvars
import os
import platform
import time
import tempfile
import shutil
from typing import cast, Literal
from PIL import Image
from tqdm import tqdm
import requests
from urllib.parse import urljoin, urlsplit
from . import util


DL_EXT = ".downloading"
MAX_RETRIES = 30
BROWSER_MAX_RETRIES = 2
BROWSER_MAX_BACKOFF_SECONDS = 10.0
BROWSER_REQUEST_TIMEOUT = 15

_REQUEST_POLICY: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "ch_request_policy", default=None
)


@contextlib.contextmanager
def request_policy(
    *,
    max_retries: int | None = None,
    max_total_backoff: float | None = None,
    timeout: float | None = None,
):
    """Temporarily override retry, total backoff, and timeout limits for `request_get`."""
    prev = _REQUEST_POLICY.get()
    merged = dict(prev) if prev else {}
    if max_retries is not None:
        merged["max_retries"] = max(0, int(max_retries))
    if max_total_backoff is not None:
        merged["max_total_backoff"] = max(0.0, float(max_total_backoff))
    if timeout is not None:
        merged["timeout"] = float(timeout)
    token = _REQUEST_POLICY.set(merged)
    try:
        yield
    finally:
        _REQUEST_POLICY.reset(token)


def calculate_stepback_delay_seconds(
    retries: int
) -> int:
    """
        calculate a delay to be used when Civitai
        is having network issues

        TODO: maybe allow some degree of customization.
    """

    delay = 3 + ((retries >> 1)**2) # at 30 retries, ~4 minutes
    return delay


class RequestError(Exception):
    """A safe message and stable category for the scan report."""

    def __init__(self, kind: str, status: int | None = None):
        self.kind = kind
        self.status = status
        super().__init__(f"{kind} (HTTP {status})" if status else kind)


def _api_url(url: str) -> bool:
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return (
        parts.scheme == "https"
        and parts.netloc.lower() in ("civitai.com", "civitai.com:443")
        and parts.path.startswith(("/api/v1/", "/api/download/"))
    )


def _get(url, headers, timeout, *, api):
    # Only the official API receives the user's token. Follow download
    # redirects explicitly, including redirects to non-API paths on this host.
    outgoing = {k: v for k, v in headers.items() if k.lower() != "authorization"}
    if _api_url(url):
        key = (util.get_opts("ch_civiai_api_key") or "").strip() if api else ""
        auth = f"Bearer {key}" if key else headers.get("Authorization")
        if auth:
            outgoing["Authorization"] = auth
    for _ in range(10):
        response = requests.get(
            url, stream=True, verify=True, headers=dict(outgoing), proxies=util.PROXIES,
            timeout=timeout, allow_redirects=False,
        )
        if response.status_code not in (301, 302, 303, 307, 308):
            return response
        location = response.headers.get("Location")
        response.close()
        if not location:
            break
        url = urljoin(url, location)
        if not _api_url(url):
            outgoing.pop("Authorization", None)
    raise requests.TooManyRedirects("Invalid or excessive redirects")


def _http_error(status):
    kind = {
        401: "Authentication failed", 403: "Access denied", 404: "Not found",
        408: "Timeout", 429: "Rate limited",
    }.get(status, "Civitai service error" if status >= 500 else "HTTP error")
    return RequestError(kind, status)


def request_get(
    url:str,
    headers:dict | None=None,
    retries:int=0,
    *,
    max_retries:int | None=None,
    max_total_backoff:float | None=None,
    timeout:float | None=None,
    api:bool=False,
    raise_on_error:bool=False,
) -> tuple[Literal[True], requests.Response] | tuple[Literal[False], str]:
    """
    Performs a GET request with bounded retries and clean network exception handling.

    returns: tuple(success:bool, response:Response or failure message:str)
    """
    policy = _REQUEST_POLICY.get() or {}
    effective_max_retries = (
        max(0, int(max_retries))
        if max_retries is not None
        else int(policy.get("max_retries", MAX_RETRIES))
    )
    effective_max_backoff = (
        max(0.0, float(max_total_backoff))
        if max_total_backoff is not None
        else policy.get("max_total_backoff", None)
    )
    effective_timeout = (
        float(timeout)
        if timeout is not None
        else float(policy.get("timeout", util.REQUEST_TIMEOUT))
    )

    headers = util.append_default_headers(dict(headers) if headers else {})
    attempt = max(0, int(retries))
    total_backoff = 0.0

    def fail(error):
        util.printD(f"GET request failed: {error}")
        if raise_on_error:
            raise error
        return False, str(error)

    while True:
        try:
            response = _get(url, headers, effective_timeout, api=api)
        except (TimeoutError, requests.exceptions.Timeout):
            return fail(RequestError("Timeout"))
        except (requests.exceptions.RequestException, ValueError):
            # A requests error may include signed URLs or header values.
            return fail(RequestError("Network error"))

        if response.ok:
            return True, response
        status = response.status_code
        if status == 416 and not api:
            response.raise_for_status()

        error = _http_error(status)
        retry_after = getattr(response, "headers", {}).get("Retry-After", "")
        if hasattr(response, "close"):
            response.close()
        if not (status in (408, 429) or status >= 500) or attempt >= effective_max_retries:
            return fail(error)

        retry_delay = calculate_stepback_delay_seconds(attempt)
        if retry_after:
            try:
                retry_delay = max(retry_delay, int(retry_after))
            except ValueError:
                # Do not retry earlier than a server-specified HTTP date.
                return fail(error)
        if effective_max_backoff is not None and total_backoff + retry_delay > effective_max_backoff:
            return fail(error)
        if retry_delay > util.REQUEST_TIMEOUT:
            return fail(error)
        util.printD(f"Retrying after {retry_delay} seconds")
        time.sleep(retry_delay)
        attempt += 1
        total_backoff += retry_delay


def download_preview(url, path):
    """Validate the complete image before publishing. CDNs may omit Content-Length."""
    _, response = request_get(url, raise_on_error=True)
    with response, tempfile.SpooledTemporaryFile(max_size=4 * 1024 * 1024) as image:
        try:
            for chunk in response.iter_content(chunk_size=256 * 1024):
                image.write(chunk)
        except requests.exceptions.Timeout:
            raise RequestError("Timeout") from None
        except requests.exceptions.RequestException:
            raise RequestError("Network error") from None
        size = response.headers.get("Content-Length")
        if size and not response.headers.get("Content-Encoding") and image.tell() != int(size):
            raise RequestError("Incomplete image")
        image.seek(0)
        try:
            with Image.open(image) as picture:
                picture.verify()
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
            raise RequestError("Invalid image") from None
        image.seek(0)
        # Never overwrite an image created by the user while downloading.
        with open(path, "xb") as out:
            shutil.copyfileobj(image, out)


def visualize_progress(percent:int, downloaded:int, total:int, speed:int | float, show_bar=True) -> str:
    """ Used to display progress in webui """

    s_total = f"{human_readable_filesize(total)}"
    s_downloaded = f"{human_readable_filesize(downloaded):>{len(s_total)}}"
    s_percent = f"{percent:>3}"
    s_speed = f'{human_readable_filesize(speed)}Bps'

    snippet = f"`{s_percent}%: {s_downloaded}B / {s_total}B @ {s_speed}`"

    if not show_bar:
        # Unfortunately showing a progress bar in webui
        # is very weird on mobile with limited horizontal
        # space
        return snippet.replace(" ", "\u00a0")

    progress = "\u2588" * percent

    return f"`[{progress:<100}] {snippet}`".replace(" ", "\u00a0")


def download_progress(
    url:str,
    file_path:str,
    total_size:int,
    headers:dict | None=None,
    response_without_range:requests.Response | None=None
) -> Generator[tuple[bool, str] | str, None, None]:
    """
    Performs a file download.

    yields: tuple(success:bool, filepath or failure message:str) or progress:str
    """
    # use a temp file for downloading

    if not headers:
        headers = {}

    dl_path = f"{file_path}{DL_EXT}"

    util.printD(f"Downloading to temp file: {dl_path}")

    # check if downloading file exists
    downloaded_size = 0
    if os.path.exists(dl_path):
        downloaded_size = os.path.getsize(dl_path)
        util.printD(f"Resuming partially downloaded file from progress: {downloaded_size}")

    # use response without range or create request with range
    if response_without_range and downloaded_size == 0:
        response = response_without_range
    else:
        if response_without_range:
            response_without_range.close()

        # create header range
        headers_with_range = util.append_default_headers({
            **headers,
            "Range": f"bytes={downloaded_size:d}-",
        })

        # download with header
        try:
            success, response_or_error = request_get(
                url,
                headers=headers_with_range,
            )

        except requests.exceptions.HTTPError as dl_error:
            # 416 - Range Not Satisfiable

            if dl_error.response.status_code != 416:
                util.printD(f"An unhandled error has occurred while requesting data: {dl_error.response.status_code}.")
                raise

            util.printD("Could not resume download from existing temporary file. Restarting download.")

            os.remove(dl_path)

            yield from download_progress(url, file_path, total_size, headers)
            return

        if not success:
            yield (False, cast(str, response_or_error))
            return

        response = cast(requests.Response, response_or_error)

    last_tick = 0
    start = time.time()

    downloaded_this_session = 0

    # write to file
    with open(dl_path, 'ab') as target, tqdm(
        initial=target.tell(),
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024
    ) as progress_bar:
        for chunk in response.iter_content(chunk_size=256*1024):
            if chunk:
                downloaded_this_session += len(chunk)
                downloaded_size += len(chunk)
                written = target.write(chunk)

                # write to disk
                target.flush()

                progress_bar.update(written)

                percent = int(100 * (downloaded_size / total_size))
                timer = time.time()

                # Gradio output is a *slooowwwwwwww* asynchronous FIFO queue
                if timer - last_tick > 0.2 or percent == 100:

                    last_tick = timer
                    elapsed = timer - start
                    speed = downloaded_this_session // elapsed if elapsed >= 1 \
                        else downloaded_this_session

                    text_progress = visualize_progress(
                        percent,
                        downloaded_size,
                        total_size,
                        speed,
                        False
                    )

                    yield text_progress

    # check file size
    downloaded_size = os.path.getsize(dl_path)
    if downloaded_size != total_size:
        warning = util.indented_msg(
            f"""
            File is not the correct size: {file_path}.
            Expected {total_size:d}, got {downloaded_size:d}.
            The file may be corrupt. If you encounter issues,
            you can try again later or download the file manually: {url}
            """
        )
        util.warning(warning)
        util.printD(warning)

    # rename file
    os.rename(dl_path, file_path)
    output = f"File Downloaded to: {file_path}"
    util.printD(output)

    yield (True, file_path)


def get_file_path_from_service_headers(response:requests.Response, folder:str) -> str | None:
    """
    Parses a response header to get a filename
    then builds a file_path.

    return: file_path:str
    """

    content_disposition = response.headers.get("Content-Disposition", None)

    if content_disposition is None:
        util.printD("Can not get file name from download url's header")
        return None

    # Extract the filename from the header
    # content of a CD: "attachment;filename=FileName.txt"
    # in case "" is in CD filename's start and end, need to strip them out
    filename = content_disposition.split("=")[1].strip('"')
    filename = filename.encode('iso8859-1').decode('utf-8')
    if not filename:
        util.printD(f"Fail to get file name from Content-Disposition: {content_disposition}")
        return None

    # with folder and filename, now we have the full file path
    return os.path.join(folder, filename)


# output is downloaded file path
def dl_file(
    url:str,
    folder:str | None=None,
    filename:str | None=None,
    file_path:str | None=None,
    headers:dict | None=None,
    duplicate:str | None=None
) -> Generator[tuple[bool, str] | str, None, None]:
    """
    Perform a download.

    yields: tuple(success:bool, filepath or failure message:str) or progress:str
    """

    if not headers:
        headers = {}

    success, response_or_error = request_get(url, headers=headers)

    if not success:
        yield (False, cast(str, response_or_error))
        return

    response = cast(requests.Response, response_or_error)

    util.printD(f"Start downloading from: {url}")

    # close the response when the function ends
    with response:

        # get file_path
        if not file_path:
            if not (folder and os.path.isdir(folder)):
                yield (
                    False,
                    "No directory to save model to."
                )
                return

            if filename:
                file_path = os.path.join(folder, filename)
            else:
                file_path = get_file_path_from_service_headers(response, folder)

            if not file_path:
                yield (
                    False,
                    "Could not get a file_path to place saved file."
                )
                return

        util.printD(f"Target file path: {file_path}")
        base, ext = os.path.splitext(file_path)

        # duplicate handling
        if os.path.isfile(file_path):
            if duplicate == "Rename New":
                # check if file is already exist
                count = 2
                new_base = base
                while os.path.isfile(file_path):
                    util.printD("Target file already exist.")
                    # rename duplicate
                    new_base = f"{base}_{count}"
                    file_path = f"{new_base}{ext}"
                    count += 1

            elif duplicate != "Overwrite":
                yield (
                    False,
                    f"File {file_path} already exists! Download will not proceed."
                )
                return

        # get file size
        total_size = 0
        try:
            total_size = int(response.headers['Content-Length'])
        except(KeyError):
            yield (
                False,
                f"Could not get file size from Civitai. If Civitai is not having network issues, this can happen if you do not provide an API key in Civitai Helper's settings. Please see https://github.com/zixaphir/Stable-Diffusion-Webui-Civitai-Helper/wiki/Civitai-API-Key for more information."
            )
            return

        util.printD(f"File size: {total_size} ({human_readable_filesize(total_size)})")

        yield from download_progress(url, file_path, total_size, headers, response)


def human_readable_filesize(size:int | float) -> str:
    """ Convert file size to human readable text """
    prefixes = ["", "K", "M", "G"]

    # Mac reports filesizes in multiples of 1000
    # We should respect platform differences
    unit = 1000 if platform.system() == "Darwin" else 1024

    i = 0
    while size > unit and i < len(prefixes) - 1:
        i += 1
        size = size / unit

    return f"{round(size, 2)}{prefixes[i]}"


def error(download_url:str, msg:str) -> str:
    """ Display a download error """
    output = util.indented_msg(
        f"""
        Download failed.
        {msg}
        Download url: {download_url}
        """
    )
    util.printD(output)
    return output
