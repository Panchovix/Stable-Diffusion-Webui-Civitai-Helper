"""Offline checks for the Scan SHA256 and SafeTensors AutoV3 pair."""
import hashlib
import os
from unittest.mock import Mock, patch

if __package__:
    from .test_civitai_helper import CivitaiHelperBaseTest
else:
    from test_civitai_helper import CivitaiHelperBaseTest


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _pack(header, payload):
    return len(header).to_bytes(8, "little") + header + payload


class ScanHashTests(CivitaiHelperBaseTest):
    def setUp(self):
        super().setUp()
        self.path = self.tmp / "example.SFT"
        self.payload = b"weights" * 300000
        header = b'{"w":{"dtype":"U8","shape":[2100000],"data_offsets":[0,2100000]}}'
        self.data = _pack(header.ljust(2 << 20), self.payload)
        self.path.write_bytes(self.data)
        self.expected = {"SHA256": _sha(self.data), "AutoV3": _sha(self.payload)[:12]}

    def scan_once(self, **kwargs):
        from ch_lib import util

        sizes = []

        def tracked_open(filename, mode):
            stream = open(filename, mode)

            def read(size):
                block = stream.read(size)
                sizes.append(len(block))
                return block

            wrapper = Mock(wraps=stream)
            wrapper.read.side_effect = read
            wrapper.seek.side_effect = AssertionError("Scan must read sequentially")
            wrapper.__enter__ = Mock(return_value=wrapper)
            wrapper.__exit__ = stream.__exit__
            return wrapper

        with patch.object(util, "open", side_effect=tracked_open, create=True) as opened:
            *progress, result = util.gen_scan_hashes(str(self.path), **kwargs)
        opened.assert_called_once_with(str(self.path), "rb")
        self.assertEqual(sum(sizes), self.path.stat().st_size)
        self.assertEqual(progress[-1][0], 1.0)
        self.assertEqual(result, self.expected)

    def test_one_pass_and_full_digests_in_separate_caches(self):
        from ch_lib import util

        self.scan_once(model_type="ckp")
        self.assertEqual(util.sha256_from_cache(str(self.path), "ckp"), _sha(self.data))
        self.assertEqual(util.sha256_from_cache(str(self.path), "ckp", True), _sha(self.payload))
        self.assertIsNone(util.sha256_from_cache(str(self.path), "lora"))
        with patch.object(util, "open", side_effect=AssertionError("cache miss"), create=True):
            self.assertEqual(list(util.gen_scan_hashes(str(self.path), "ckp")), [self.expected])
        self.scan_once(model_type="ckp", use_cache=False)

    def test_partial_or_mismatched_pair_is_recomputed_together(self):
        from ch_lib import util
        from modules import cache

        self.scan_once()
        for section in ("hashes", "hashes-addnet"):
            cache.cache(section).clear()
            self.scan_once()
        key = util.get_name(str(self.path), "lora")
        cache.cache("hashes")[key] = {**cache.cache("hashes")[key], "sha256": "f" * 64}
        self.scan_once()
        st = self.path.stat()
        os.utime(self.path, ns=(st.st_atime_ns, st.st_mtime_ns - 1))
        self.scan_once()

    def test_invalid_headers_and_legacy_addnet_fallback_never_generate_autov3(self):
        from ch_lib import util

        self.path = self.tmp / "bad.safetensors"
        for data in (b"", b"short", b"\xff" * 8 + b"{bad}", _pack(b"[]", b"x"),
                     _pack(b"{bad}", b"x"), _pack(b'{"k":"\xff"}', b"x"), _pack(b"{}", b"")):
            with self.subTest(data=data):
                self.path.write_bytes(data)
                for addnet in (True, False):
                    list(util.gen_file_sha256(str(self.path), use_addnet_hash=addnet, use_cache=False))
                self.assertEqual(list(util.gen_scan_hashes(str(self.path)))[-1], {"SHA256": _sha(data)})

    def test_change_during_read_discards_both_digests(self):
        from ch_lib import util
        from modules import cache

        for replace in (True, False):
            with self.subTest(replace=replace):
                scan = util.gen_scan_hashes(str(self.path))
                self.assertIsInstance(next(scan), tuple)
                if replace:
                    st = self.path.stat()
                    other = self.tmp / "replacement"
                    other.write_bytes(self.data[:-1] + b"!")
                    os.utime(other, ns=(st.st_atime_ns, st.st_mtime_ns))
                    other.replace(self.path)
                else:
                    self.path.write_bytes(b"changed")
                self.assertIsNone(list(scan)[-1])
                self.assertNotIn(util.get_name(str(self.path), "lora"), cache.cache("hashes"))
                self.assertNotIn(util.get_name(str(self.path), "lora", True), cache.cache("hashes-addnet"))

    def test_only_a_fresh_stable_read_returns_tag_frequency(self):
        from ch_lib import util

        header = b'{"__metadata__":{"ss_tag_frequency":"{}","other":"ignored"}}'
        self.path.write_bytes(_pack(header, self.payload))
        metadata = {}
        list(util.gen_scan_hashes(str(self.path), metadata_out=metadata))
        self.assertEqual(metadata, {"ss_tag_frequency": "{}"})
        metadata.clear()
        list(util.gen_scan_hashes(str(self.path), metadata_out=metadata))
        self.assertEqual(metadata, {})
        self.path.write_bytes(b"invalid")
        list(util.gen_scan_hashes(str(self.path), metadata_out=metadata))
        self.assertEqual(metadata, {"ss_tag_frequency": None})

    def test_no_hashing_does_not_open_model(self):
        from ch_lib import util
        from modules import shared

        with patch.object(shared.cmd_opts, "no_hashing", True), patch.object(
            util, "open", side_effect=AssertionError("hashing disabled"), create=True
        ):
            self.assertEqual(list(util.gen_scan_hashes(str(self.path))), [None])
        list(util.gen_file_sha256(str(self.path)))
        with patch.object(shared.cmd_opts, "no_hashing", True), patch.object(
            util, "open", side_effect=AssertionError("hashing disabled"), create=True
        ):
            self.assertEqual(list(util.gen_scan_hashes(str(self.path))), [{"SHA256": _sha(self.data)}])

    def test_non_safetensors_delegates_and_emits_only_one_final_result(self):
        from ch_lib import util

        path = self.tmp / "example.pt"
        path.write_bytes(self.data)
        with patch.object(util, "gen_file_sha256", wraps=util.gen_file_sha256) as hashed:
            *progress, result = util.gen_scan_hashes(str(path), model_type="ckp", use_cache=False)
        hashed.assert_called_once_with(str(path), model_type="ckp", use_cache=False)
        self.assertTrue(all(isinstance(item, tuple) for item in progress))
        self.assertEqual(result, {"SHA256": _sha(self.data)})
