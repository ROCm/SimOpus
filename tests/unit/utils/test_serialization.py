"""The wire format uses ASCII escapes and content identities use UTF-8."""

import math

import pytest

from simopus.schema import SchemaValidationError
from simopus.utils.serialization import canonical_ascii_json, canonical_json_bytes


def test_canonical_encodings_sort_keys_and_preserve_unicode():
    value = {"z": "中文", "a": [1, True, None]}
    assert canonical_ascii_json(value) == r'{"a":[1,true,null],"z":"\u4e2d\u6587"}'
    assert canonical_json_bytes(value) == '{"a":[1,true,null],"z":"中文"}'.encode()


@pytest.mark.parametrize(
    "value, error", [(math.nan, ValueError), (object(), TypeError)]
)
def test_wire_encoding_reports_native_json_errors(value, error):
    with pytest.raises(error):
        canonical_ascii_json(value)


@pytest.mark.parametrize("value", [math.nan, object()])
def test_invalid_content_identity_raises_schema_error(value):
    with pytest.raises(SchemaValidationError):
        canonical_json_bytes(value)
