from app.pii import redact_text, redact_values


def test_redacts_email_phone_and_ssn() -> None:
    text = "Contact alex@example.com or 415-555-0134. SSN: 123-45-6789."

    redacted = redact_text(text)

    assert "alex@example.com" not in redacted
    assert "415-555-0134" not in redacted
    assert "123-45-6789" not in redacted
    assert "[EMAIL]" in redacted
    assert "[PHONE]" in redacted
    assert "[SSN]" in redacted


def test_redacts_nested_request_values_without_changing_non_strings() -> None:
    result = redact_values({"question": "Email alex@example.com", "top_k": 3})

    assert result == {"question": "Email [EMAIL]", "top_k": 3}
