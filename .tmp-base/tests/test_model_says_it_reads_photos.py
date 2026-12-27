"""A model's own profile says whether it reads photos; its name only decides when the profile is silent."""

import pytest

from tests.test_proxy_edit_recipes import proxy


@pytest.mark.parametrize(("profile", "name", "reads", "most"), [
    ({"reads_photos": 10}, "some-new-model:q8_0", True, 10),
    ({"reads_photos": 0}, "qwen-image-edit-2511:q3_k_s", False, 0),
    ({}, "qwen-image-edit-2511:q3_k_s", True, 4),
    ({}, "some-new-model:q8_0", False, 0),
])
def test_the_profile_decides_before_the_name(monkeypatch, profile, name, reads, most):
    monkeypatch.setattr(proxy, "find_local_model_file", lambda _name: "/models/blobs/x")
    monkeypatch.setattr(proxy, "get_model_profile", lambda _path: profile)
    monkeypatch.setattr(proxy, "_model_family", lambda n: "qwen-image" if "qwen" in n else "flux")
    told = proxy.model_capabilities(name)
    assert (told["reference_images"], told["max_reference_images"]) == (reads, most)
