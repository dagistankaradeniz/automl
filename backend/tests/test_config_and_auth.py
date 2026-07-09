from app.config import Settings
from app.auth import hash_key


def test_cors_origin_list_parsing():
    s = Settings(cors_origins="http://a.com, http://b.com ,http://c.com")
    assert s.cors_origin_list == ["http://a.com", "http://b.com", "http://c.com"]


def test_cors_origin_list_wildcard():
    s = Settings(cors_origins="*")
    assert s.cors_origin_list == ["*"]


def test_hash_key_is_deterministic_and_sha256():
    a = hash_key("aml_secret")
    b = hash_key("aml_secret")
    assert a == b
    assert len(a) == 64  # hex sha256
    assert hash_key("other") != a
