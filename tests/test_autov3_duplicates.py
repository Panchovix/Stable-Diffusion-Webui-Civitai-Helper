"""AutoV3 metadata identifies weights, not a byte-for-byte duplicate."""
import json
from unittest.mock import patch

if __package__:
    from .test_civitai_helper import CivitaiHelperBaseTest, _make_safetensors_bytes, _sha256_bytes, _sha256_file
else:
    from test_civitai_helper import CivitaiHelperBaseTest, _make_safetensors_bytes, _sha256_bytes, _sha256_file


class AutoV3DuplicateTests(CivitaiHelperBaseTest):
    payload = b"1234567890abcdef"
    remote = _sha256_bytes(_make_safetensors_bytes({"tag": "remote"}, payload))

    def write_model(self, name, header, method="AutoV3"):
        path = self.models_dir / "Lora" / name
        path.write_bytes(_make_safetensors_bytes({"tag": header}, self.payload))
        info = {
            "model": {"name": "Example"},
            "files": [{"name": name, "hashes": {"SHA256": self.remote}}],
            "extensions": {"sd_civitai_helper": {"lookup_method": method, "local_sha256": self.remote}},
        }
        path.with_suffix(".civitai.info").write_text(json.dumps(info))
        return path

    def test_same_weights_different_headers_and_true_copy(self):
        from ch_lib import duplicate_check, util

        a = self.write_model("first.safetensors", "original")
        b = self.write_model("second.safetensors", "changed metadata")
        c = self.write_model("copy.sft", "original")
        digest = _sha256_file(a)
        with patch.object(util, "calculate_sha256", wraps=util.calculate_sha256) as hashed:
            for expected_reads in (3, 0):
                gathered = list(duplicate_check.gather_model_data(["lora"], cached_hash=True))[-1]
                groups = duplicate_check.check_for_dups(gathered)["lora"]
                self.assertEqual(list(groups), [digest.upper()])
                pair = groups[digest.upper()]
                self.assertEqual({item["model_path"] for item in pair}, {str(a), str(c)})
                self.assertTrue(all(item["search_term"].endswith(" chdup " + digest) for item in pair))
                self.assertEqual(hashed.call_count, expected_reads)
                hashed.reset_mock()

        # Old sidecar and disk cache must not hide a changed local file.
        b.write_bytes(a.read_bytes())
        gathered = list(duplicate_check.gather_model_data(["lora"], cached_hash=True))[-1]
        self.assertEqual(len(duplicate_check.check_for_dups(gathered)["lora"][digest.upper()]), 3)

    def test_unavailable_local_hash_never_falls_back_to_remote(self):
        from ch_lib import duplicate_check
        from modules import shared

        self.write_model("first.safetensors", "local")
        self.write_model("second.safetensors", "remote", method="SHA256")
        with patch.object(shared.cmd_opts, "no_hashing", True):
            gathered = list(duplicate_check.gather_model_data(["lora"], cached_hash=True))[-1]
        self.assertEqual(duplicate_check.check_for_dups(gathered)["lora"], {})
        self.assertEqual({r["model_name"]: r["hash"] for r in gathered["lora"]},
                         {"first": None, "second": self.remote.upper()})

    def test_duplicate_reference_requires_full_file_hash(self):
        from ch_lib import catalog

        path = self.write_model("first.safetensors", "local")
        addnet = _sha256_bytes(self.payload)

        def resolve(tail):
            return catalog.resolve_model("lora", f"/{path.name} {tail}", strict_hash=True, revalidate_disk=True)

        self.assertEqual(resolve("").status, "unverified_identity")
        self.assertEqual(resolve(addnet[:12]).status, "ok")
        for token in (self.remote, addnet, addnet[:12], _sha256_file(path)[:10]):
            with self.subTest(token=token):
                self.assertEqual(resolve("chdup " + token).status, "hash_mismatch")
        self.assertEqual(resolve("chdup " + _sha256_file(path)).status, "ok")
